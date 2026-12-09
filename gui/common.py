"""
Shared logic for CellVoyager GUI — constants, session state, helper functions.
Imported by gui/app.py (home) and gui/pages/analysis.py (analysis view).
"""
import base64
import html
import json
import os
import re
import shutil
import signal
import uuid
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import markdown as _markdown
import nh3
import psutil
import streamlit as st


def _launch_resume(output_dir: str, analysis_idx: int, run_to_completion: bool = False) -> None:
    """Launch run_cellvoyager.py in resume mode for the given analysis. Sets session state.
    If run_to_completion=True (e.g. when resuming from Stop), pass --resume-intervene-every 999
    so the agent runs to completion without pausing for feedback."""
    out_dir = Path(output_dir)
    # Clear stale control/status files so we don't show wrong UI from the previous run
    for f in (
        _PAUSE_REQUEST_FILE, _PAUSE_RESPONSE_FILE, _STEP_COUNT_FILE, _STOP_REQUEST_FILE,
        _KILL_CELL_FILE, _RUNNING_CELL_FILE, _EXECUTE_REQUEST_FILE, _EXECUTE_DONE_FILE,
        _GUI_SUMMARY_FILE, _RUN_STATUS_FILE, _RUN_ERROR_FILE,
    ):
        (out_dir / f).unlink(missing_ok=True)
    st.session_state.pop("run_error", None)
    try:
        cfg = json.loads((out_dir / _RUN_CONFIG_FILE).read_text(encoding="utf-8"))
    except Exception:
        cfg = {}
    cmd = [
        sys.executable, str(ROOT / "run_cellvoyager.py"),
        "--resume",
        "--resume-output-dir", output_dir,
        "--resume-analysis-idx", str(analysis_idx),
    ]
    if run_to_completion:
        cmd.extend(["--resume-intervene-every", "999"])
    env = _run_env(bool(cfg.get("interactive_mode", True)))
    proc = subprocess.Popen(
        cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, env=env, start_new_session=True,
    )
    (out_dir / _RUN_PID_FILE).write_text(str(proc.pid), encoding="utf-8")
    log_path = out_dir / _RUN_LOG_FILE
    log_path.write_text("", encoding="utf-8")  # Clear stale output from previous run
    st.session_state.run_proc = proc
    st.session_state.run_pid = proc.pid
    st.session_state.run_output = []
    st.session_state.run_output_dir = output_dir
    st.session_state.run_started = True
    st.session_state.run_interactive_mode = True
    st.session_state.run_thread_started = True
    st.session_state._is_resuming = True  # cleared once the first pause arrives
    # Show the resumed analysis' tab (and mark it as the running one) in the running view
    st.session_state["_active_run_tab"] = analysis_idx - 1
    st.session_state["_resume_analysis_idx"] = analysis_idx
    t = threading.Thread(target=_read_output, args=(proc, st.session_state.run_output, log_path))
    t.daemon = True
    t.start()


def _run_env(pause_between_analyses: bool) -> dict:
    """Environment for a GUI-launched run_cellvoyager.py process."""
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["CELLVOYAGER_GUI_INTERACTIVE"] = "1"
    # The GUI always passes --interactive (for Stop/pause plumbing); this decides whether
    # the agent also pauses between analyses (Interactive mode checkbox).
    env["CELLVOYAGER_PAUSE_BETWEEN_ANALYSES"] = "1" if pause_between_analyses else "0"
    # The GUI passes its model choices as flags; the .env defaults already seeded those choices,
    # and must not override them (e.g. "Same as hypothesis model" for the execution model).
    env.pop("CELLVOYAGER_MODEL", None)
    env.pop("CELLVOYAGER_EXECUTION_MODEL", None)
    return env


# Paths
ROOT = Path(__file__).resolve().parent.parent
UPLOADS_DIR = ROOT / "gui_uploads"
OUTPUTS_BASE = ROOT / "outputs"
_LAST_RUN_FILE = OUTPUTS_BASE / ".last_run"

_SESSION_DEFAULTS = [
    ("run_proc", None),
    ("run_output", []),
    ("run_cmd", None),
    ("run_started", False),
    ("run_thread_started", False),
    ("run_output_dir", None),
    ("run_interactive_mode", False),
    ("run_pid", None),
    ("run_num_analyses", 1),
    ("run_show_interactive", False),
    ("home_paper_text", ""),
    ("home_context_source", "Structured fields"),
    ("home_dataset_summary", ""),
    ("home_past_analyses", ""),
    ("home_focus_directions", ""),
    ("home_bio_background", ""),
    ("home_analysis_name", "covid19"),
    ("home_num_analyses", 1),
    ("home_max_iterations", 5),

    ("home_interactive_mode", True),
    ("home_intervene_every", 1),
    ("home_ding_on_pause", False),
    ("home_use_deepresearch", False),
    ("home_model_name", None),  # filled from CELLVOYAGER_MODEL / the built-in default
    ("home_execution_model", None),  # filled from CELLVOYAGER_EXECUTION_MODEL, else "same as hypothesis"
    ("home_base_url", ""),
    ("home_execution_base_url", ""),
    ("home_research_model", ""),
    ("session_runs", []),
]


def init_session_state() -> None:
    """Fill in missing session-state defaults. Call at the top of every page: module-level code
    runs only once per server process, but every browser session/reload has its own state."""
    for key, default in _SESSION_DEFAULTS:
        if key not in st.session_state:
            # Copy mutable defaults so sessions never share a list
            st.session_state[key] = list(default) if isinstance(default, list) else default


_PAUSE_REQUEST_FILE = ".cellvoyager_pause_request"
_PAUSE_RESPONSE_FILE = ".cellvoyager_pause_response"
_EXECUTE_REQUEST_FILE = ".cellvoyager_execute_request"
_EXECUTE_DONE_FILE = ".cellvoyager_execute_done"
_STEP_COUNT_FILE = ".cellvoyager_step_count"
_STOP_REQUEST_FILE = ".cellvoyager_stop_request"
_KILL_CELL_FILE = ".cellvoyager_kill_cell"
_RUNNING_CELL_FILE = ".cellvoyager_running_cell"
_AGENT_SUMMARY_FILE = ".cellvoyager_agent_summary"  # written only by the agent
_GUI_SUMMARY_FILE = ".cellvoyager_gui_summary"  # written by the GUI's Stop summary thread
_CHAT_HISTORY_PREFIX = ".chat_history"
_RUN_PID_FILE = ".run_pid"
_RUN_LOG_FILE = ".run_log"
_RUN_CONFIG_FILE = ".run_config.json"
_RUN_ERROR_FILE = ".run_error"
_RUN_STATUS_FILE = ".run_status.json"  # written by run_cellvoyager.py when it exits
_LAST_DISPLAYED_DIR = ".last_displayed"

_PAUSE_KINDS = ("step", "forced", "between")
_ANALYSIS_NAME_RE = re.compile(r"[A-Za-z0-9._-]+")


def _write_json_atomic(path: Path, data: Any) -> None:
    """Write JSON to path via a temp file + os.replace so readers never see a partial file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path) -> Any:
    """Parsed JSON content of path, or None if it is missing or not valid JSON."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def _same_path(a, b) -> bool:
    try:
        return Path(a).resolve() == Path(b).resolve()
    except Exception:
        return False


def _valid_analysis_name(name: str | None) -> bool:
    """Analysis names become file/folder names: letters, digits, '.', '_' and '-' only."""
    return bool(name) and _ANALYSIS_NAME_RE.fullmatch(name) is not None


def _upload_dest(name: str) -> Path:
    """A new, unique path under UPLOADS_DIR for an uploaded file. Only the file's base name is
    kept (never directories from the client), inside a fresh per-upload folder so uploads with
    the same name don't overwrite each other."""
    base = Path(str(name or "").replace("\\", "/")).name.replace("\x00", "")
    if base in ("", ".", ".."):
        base = "upload"
    dest_dir = UPLOADS_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    return dest_dir / base


def _save_upload(uploaded_file) -> Path:
    """Stream an st.file_uploader file to a unique path under UPLOADS_DIR (no full in-memory copy)."""
    dest = _upload_dest(uploaded_file.name)
    uploaded_file.seek(0)
    with open(dest, "wb") as f:
        shutil.copyfileobj(uploaded_file, f, length=16 * 1024 * 1024)
    return dest


def _read_pause_request(path) -> tuple[str, str] | None:
    """(nb_path, kind) from a pause-request file, or None if it is missing/unreadable.
    Accepts the JSON format {"nb_path", "kind"} and the legacy plain-text notebook path (kind "step")."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except Exception:
        return None
    try:
        data = json.loads(text)
    except ValueError:
        if text.lstrip().startswith("{"):
            return None  # partially written JSON
        return text.strip(), "step"
    if not isinstance(data, dict):
        return text.strip(), "step"
    kind = data.get("kind")
    return str(data.get("nb_path") or "").strip(), (kind if kind in _PAUSE_KINDS else "step")


def _read_pause_summary(output_dir) -> str:
    """The agent's pause summary if present, else the GUI's own (Stop) summary."""
    if not output_dir:
        return ""
    for name in (_AGENT_SUMMARY_FILE, _GUI_SUMMARY_FILE):
        try:
            text = (Path(output_dir) / name).read_text(encoding="utf-8").strip()
        except Exception:
            continue
        if text:
            return text
    return ""


def _clear_pause_leftovers(output_dir) -> None:
    """Drop per-pause GUI requests (pending cell runs, GUI summary) when leaving a pause."""
    st.session_state.pop("_cell_run_monitor", None)
    if not output_dir:
        return
    for name in (_EXECUTE_REQUEST_FILE, _EXECUTE_DONE_FILE, _GUI_SUMMARY_FILE):
        (Path(output_dir) / name).unlink(missing_ok=True)


def _read_running_cell(nb_path) -> dict | None:
    """The agent's running-cell info if it refers to nb_path, else None.
    Legacy files without nb_path are ignored."""
    info = _read_json(Path(nb_path).parent / _RUNNING_CELL_FILE)
    if not isinstance(info, dict) or not info.get("nb_path"):
        return None
    if not _same_path(info["nb_path"], nb_path):
        return None
    try:
        info["cell_index"] = int(info.get("cell_index"))
    except (TypeError, ValueError):
        return None
    try:
        info["started_at"] = float(info.get("started_at") or time.time())
    except (TypeError, ValueError):
        info["started_at"] = time.time()
    return info


def _request_execute_cell(output_dir, nb_path: str, cell_index: int) -> str:
    """Ask the paused agent to run a cell. Returns the request_id to wait for in the done file."""
    out = Path(output_dir)
    request_id = uuid.uuid4().hex
    (out / _EXECUTE_DONE_FILE).unlink(missing_ok=True)
    _write_json_atomic(out / _EXECUTE_REQUEST_FILE, {
        "cell_index": int(cell_index), "nb_path": nb_path, "request_id": request_id,
    })
    return request_id


def _take_execute_done(output_dir, request_id: str) -> dict | None:
    """The agent's completion record for request_id (consumed), or None if not finished yet."""
    path = Path(output_dir) / _EXECUTE_DONE_FILE
    done = _read_json(path)
    if not isinstance(done, dict) or done.get("request_id") != request_id:
        return None
    path.unlink(missing_ok=True)
    return done


def _read_run_status(output_dir) -> dict | None:
    data = _read_json(Path(output_dir) / _RUN_STATUS_FILE) if output_dir else None
    return data if isinstance(data, dict) else None


def _status_exit_code(status: dict | None) -> int | None:
    try:
        return int(status["exit_code"]) if status and status.get("exit_code") is not None else None
    except (TypeError, ValueError):
        return None


def _finished_run_error(output_dir, proc=None) -> str | None:
    """Error message if a run that has just ended crashed, None if it completed normally.
    Uses the Popen exit code when we have it, else run_cellvoyager.py's .run_status.json."""
    status = _read_run_status(output_dir)
    code = proc.returncode if proc is not None and proc.poll() is not None else None
    if code is None:
        code = _status_exit_code(status)
    if code is None:
        return "The analysis process ended without reporting an exit status (it may have been killed)."
    if code == 0:
        return None
    return (status or {}).get("error") or f"Process exited with code {code}"


def _record_run_exit(output_dir, proc=None) -> None:
    """Store the outcome of a run that has just ended (session state + .run_error)."""
    error = _finished_run_error(output_dir, proc)
    if error:
        st.session_state["run_error"] = error
        if output_dir:
            try:
                (Path(output_dir) / _RUN_ERROR_FILE).write_text(error, encoding="utf-8")
            except Exception:
                pass
    else:
        st.session_state.pop("run_error", None)


def _saved_run_error(output_dir) -> str | None:
    """Crash message persisted for a finished run (.run_error, or a non-zero .run_status.json)."""
    if not output_dir:
        return None
    try:
        text = (Path(output_dir) / _RUN_ERROR_FILE).read_text(encoding="utf-8").strip()
        if text:
            return text
    except Exception:
        pass
    status = _read_run_status(output_dir)
    code = _status_exit_code(status)
    if code not in (None, 0):
        return status.get("error") or f"Process exited with code {code}"
    return None


def _chat_history_file(output_dir: str, analysis_idx: int | None) -> Path | None:
    if not output_dir:
        return None
    suffix = f"_analysis_{analysis_idx}" if analysis_idx is not None else ""
    return Path(output_dir) / f"{_CHAT_HISTORY_PREFIX}{suffix}.json"


def _load_chat_history(output_dir: str, analysis_idx: int | None) -> list:
    path = _chat_history_file(output_dir, analysis_idx)
    if path and path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return []


def _save_chat_history(output_dir: str, analysis_idx: int | None, messages: list) -> None:
    path = _chat_history_file(output_dir, analysis_idx)
    if path:
        try:
            path.write_text(json.dumps(messages), encoding="utf-8")
        except Exception:
            pass


def _process_alive(pid: int) -> bool:
    """True only if pid is a live (non-zombie) run_cellvoyager.py process. A stale .run_pid can
    point to an exited run (zombie) or to an unrelated process that reused the PID."""
    try:
        proc = psutil.Process(int(pid))
        if proc.status() == psutil.STATUS_ZOMBIE:
            return False
        cmdline = proc.cmdline()
    except (psutil.Error, OSError, TypeError, ValueError):
        return False
    return any(Path(arg).name == "run_cellvoyager.py" for arg in cmdline)


def _signal_run(pid: int, sig: int) -> None:
    """Send sig to a verified run process: to its whole process group when it leads one
    (GUI runs start with start_new_session=True), otherwise only to the process itself."""
    try:
        if os.getpgid(pid) == pid:
            os.killpg(pid, sig)
        else:
            os.kill(pid, sig)
    except (OSError, ProcessLookupError):
        pass


def _parse_run_progress(log_text: str) -> tuple[int, int]:
    """Parse run log for analysis progress. Returns (completed_count, current_analysis).
    completed_count = number of '✅ Completed Analysis N' seen.
    current_analysis = 1 + completed_count, or the one from '🚀 Generated Initial Analysis Plan for Analysis N' if we haven't completed that yet.
    """
    import re
    completed = 0
    current = 1
    for m in re.finditer(r"Completed Analysis (\d+)", log_text):
        completed = max(completed, int(m.group(1)))
    for m in re.finditer(r"Generated Initial Analysis Plan for Analysis (\d+)", log_text):
        current = max(current, int(m.group(1)))
    if completed > 0 and current <= completed:
        current = completed + 1
    return completed, current


_PHASE_MARKERS = (
    # (log text, phase key) in the order a run prints them
    ("Loading h5ad metadata", "metadata"),
    ("Loading anndata for summarization", "metadata"),
    ("Running DeepResearch", "research"),
    ("Generating new analysis idea", "plan"),
    ("Using seeded hypothesis", "plan"),
    ("Generated Initial Analysis Plan for Analysis", "notebook"),
)


def _format_elapsed(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60}m {seconds % 60:02d}s" if seconds >= 60 else f"{seconds}s"


def _run_phase(log_text: str, started_at: float | None = None) -> str | None:
    """What the run is doing before its current notebook exists, from the run log; None when
    there's nothing to report. The planning phase prints little, so without this the page
    looks idle for minutes."""
    if not log_text:
        return "Starting the run…"
    last_key, last_pos = None, -1
    for marker, key in _PHASE_MARKERS:
        pos = log_text.rfind(marker)
        if pos > last_pos:
            last_key, last_pos = key, pos
    _, current = _parse_run_progress(log_text)
    if last_key == "metadata":
        text = "Reading the dataset's metadata…"
    elif last_key == "research":
        text = "Researching background with web search (DeepResearch). This can take several minutes…"
    elif last_key == "plan":
        critique = "Self-critique: ❌" not in log_text
        steps = "a draft, a self-critique and a revision" if critique else "a draft"
        text = (
            f"Generating the analysis plan for Analysis {current} ({steps}). This takes a few "
            "minutes; the notebook appears here when it's done."
        )
    elif last_key == "notebook":
        text = f"Plan ready. Starting the notebook for Analysis {current} and loading the dataset…"
    else:
        text = "Starting the run…"
    if started_at:
        text += f" ({_format_elapsed(time.time() - started_at)} since the run started)"
    return text


def _run_started_at(output_dir: str | None) -> float | None:
    """When the run started: the GUI writes .run_config.json at launch."""
    if not output_dir:
        return None
    try:
        return (Path(output_dir) / _RUN_CONFIG_FILE).stat().st_mtime
    except OSError:
        return None


def _get_run_log() -> str:
    out_dir = st.session_state.get("run_output_dir")
    if not out_dir:
        return ""
    # Prefer in-memory output when we have it (live capture)
    if st.session_state.get("run_proc") is not None and st.session_state.get("run_output"):
        return "".join(st.session_state.get("run_output", []))
    # Fallback to log file (e.g. when run_output not yet populated, or after process exit)
    log_path = Path(out_dir) / _RUN_LOG_FILE
    if log_path.exists():
        try:
            return log_path.read_text(encoding="utf-8")
        except Exception:
            pass
    return ""


def _has_live_run() -> bool:
    proc = st.session_state.get("run_proc")
    if proc is not None:
        # We own this process; once it has exited its PID may be reused by something else.
        return proc.poll() is None
    pid = st.session_state.get("run_pid")
    if pid is None:
        out_dir = st.session_state.get("run_output_dir")
        if out_dir:
            pid_file = Path(out_dir) / _RUN_PID_FILE
            if pid_file.exists():
                try:
                    pid = int(pid_file.read_text(encoding="utf-8").strip())
                    st.session_state.run_pid = pid
                except (ValueError, OSError):
                    pid = None
    if pid is not None and _process_alive(pid):
        return True
    return False


def _extract_agent_summary_from_notebook(nb_path: Path) -> str:
    """Use an LLM to produce a 2-bullet summary of what the agent has done so far."""
    try:
        import nbformat as nbf
        nb = nbf.read(str(nb_path), as_version=4)
    except Exception:
        return "Paused by user."
    # Collect markdown cells as context (skip feedback cells)
    md_parts = []
    for cell in nb.cells:
        if cell.cell_type != "markdown":
            continue
        src = getattr(cell, "source", "") or ""
        text = "\n".join(src) if isinstance(src, list) else str(src)
        text = text.strip()
        if text and not text.startswith("## 📝 Your feedback"):
            md_parts.append(text)
    if not md_parts:
        return "Paused by user."
    context = "\n\n".join(md_parts[-6:])[:4000]  # Last few cells, capped
    prompt = (
        "Below are markdown cells from a single-cell transcriptomics analysis notebook. "
        "Summarize what the analysis has done so far in exactly 2 short bullet points. "
        "Just return the 2 bullet points, nothing else.\n\n" + context
    )
    llm = _utility_llm(nb_path.parent)
    if llm is not None:
        try:
            summary = llm.complete(prompt)
            if summary:
                return summary
        except Exception as e:
            print(f"[cellvoyager gui] summary failed ({llm.spec.id}): {e}", file=sys.stderr)
    return "Paused by user."


def _utility_llm(output_dir):
    """LLM client for GUI summaries and chat: the run's utility model, else its hypothesis model."""
    spec, base_url = None, None
    try:
        cfg = json.loads((Path(output_dir) / _RUN_CONFIG_FILE).read_text(encoding="utf-8"))
        if cfg.get("utility_model"):
            spec, base_url = cfg["utility_model"], cfg.get("utility_base_url")
        else:
            spec, base_url = cfg.get("model_name"), cfg.get("base_url")
    except Exception:
        pass
    spec = spec or os.environ.get("CELLVOYAGER_UTILITY_MODEL") or st.session_state.get("home_model_name")
    if not spec:
        return None
    try:
        from cellvoyager.llm import get_client

        return get_client(spec, base_url=base_url or None)
    except Exception as e:
        print(f"[cellvoyager gui] can't create model client for {spec}: {e}", file=sys.stderr)
        return None


def _request_pause() -> bool:
    """Request the agent to pause (Stop button).

    This is a *pause request only*. It writes STOP so the backend pauses at the next
    safe boundary. The backend then writes the pause-request file when it is actually
    blocked and ready for user feedback.
    """
    out_dir_str = st.session_state.get("run_output_dir")
    if not out_dir_str:
        return False
    out_dir = Path(out_dir_str).resolve()
    if not out_dir.exists():
        return False
    # Agent sees this and pauses at next tool boundary.
    (out_dir / _STOP_REQUEST_FILE).write_text("1", encoding="utf-8")
    # Clear stale response from prior pause so backend waits for a fresh Continue/Finish.
    (out_dir / _PAUSE_RESPONSE_FILE).unlink(missing_ok=True)
    (out_dir / _GUI_SUMMARY_FILE).unlink(missing_ok=True)
    # Generate summary in background so the Stop button responds instantly. It goes to the
    # GUI's own summary file; the agent's summary file is written only by the agent.
    def _bg_summary():
        try:
            notebooks = sorted(out_dir.glob("*.ipynb"), key=lambda p: p.stat().st_mtime, reverse=True)
            if notebooks:
                summary = _extract_agent_summary_from_notebook(notebooks[0])
                (out_dir / _GUI_SUMMARY_FILE).write_text(summary, encoding="utf-8")
        except Exception:
            pass
    threading.Thread(target=_bg_summary, daemon=True).start()
    return True


def _request_kill_cell(nb_path: str, cell_index: int) -> bool:
    """Ask the agent to interrupt cell_index of nb_path. The kill file is written only while the
    agent reports that exact cell as running, so a stale request can't interrupt a later cell."""
    info = _read_running_cell(nb_path)
    if info is None or info["cell_index"] != int(cell_index):
        return False
    _write_json_atomic(Path(nb_path).parent / _KILL_CELL_FILE, {
        "cell_index": int(cell_index),
        "nb_path": info["nb_path"],  # the agent's own spelling of the path
        "requested_at": time.time(),
    })
    return True


def _kill_analysis(show_interactive_edit=True):
    """Kill the analysis process immediately (process group). Only used when pause is not possible."""
    proc = st.session_state.get("run_proc")
    pid = st.session_state.get("run_pid")
    out_dir = Path(st.session_state.get("run_output_dir", "")) if st.session_state.get("run_output_dir") else None
    # Only signal a process we know is our run: our live Popen, or a PID that still is run_cellvoyager.py.
    if proc is not None:
        pid_to_kill = proc.pid if proc.poll() is None else None
    else:
        pid_to_kill = pid if pid is not None and _process_alive(pid) else None
    if pid_to_kill is not None:
        _signal_run(pid_to_kill, signal.SIGTERM)
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            if proc is not None:
                if proc.poll() is not None:
                    break
            elif not _process_alive(pid_to_kill):
                break
            time.sleep(0.1)
        if (proc.poll() is None) if proc is not None else _process_alive(pid_to_kill):
            _signal_run(pid_to_kill, signal.SIGKILL)
            if proc is not None:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
    out_dir_str = st.session_state.get("run_output_dir")
    keys_to_drop = [k for k in st.session_state.keys() if isinstance(k, str) and out_dir_str and k.startswith("agent_chat_") and out_dir_str in k]
    for k in keys_to_drop:
        st.session_state.pop(k, None)
    st.session_state.run_proc = None
    st.session_state.run_output = []
    st.session_state.run_pid = None
    st.session_state.run_started = False
    st.session_state.run_thread_started = False
    st.session_state.run_cmd = None
    if out_dir and out_dir.exists():
        (out_dir / _RUN_PID_FILE).unlink(missing_ok=True)
        if pid_to_kill is not None:
            # Stopped by the user, not crashed: drop any exit status the dying process wrote
            (out_dir / _RUN_STATUS_FILE).unlink(missing_ok=True)
    if show_interactive_edit and out_dir and out_dir.exists():
        st.session_state.run_show_interactive = True
        _restore_last_displayed(out_dir)
        notebooks = sorted(out_dir.glob("*.ipynb"), key=lambda p: p.stat().st_mtime, reverse=True)
        if notebooks:
            # GUI-only marker for the "Analysis stopped" edit screen (the agent is gone).
            _write_json_atomic(out_dir / _PAUSE_REQUEST_FILE, {"nb_path": str(notebooks[0]), "kind": "forced"})
    else:
        st.session_state.run_output_dir = None
        st.session_state.run_show_interactive = False


def _read_output(proc, output_list, log_path=None):
    for line in proc.stdout:
        output_list.append(line)
        if log_path:
            try:
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(line)
            except Exception:
                pass
    proc.stdout.close()


def _collect_notebooks(output_dir_filter=None):
    if output_dir_filter:
        d = Path(output_dir_filter)
        if d.exists() and d.is_dir():
            return [(d.name, str(nb)) for nb in d.glob("*.ipynb")]
    return []


def _collect_notebooks_by_analysis(output_dir_filter=None, num_analyses=None):
    """Return list of (analysis_idx_1based, nb_path or None) for each analysis.
    Notebooks are matched by *_analysis_N.ipynb. If num_analyses given, returns slots 1..N.
    """
    import re
    result = {}  # idx -> path
    if output_dir_filter:
        d = Path(output_dir_filter)
        if d.exists() and d.is_dir():
            for nb in d.glob("*.ipynb"):
                m = re.search(r"_analysis_(\d+)\.ipynb$", nb.name, re.I)
                if m:
                    result[int(m.group(1))] = str(nb)
    n = num_analyses or (max(result.keys()) if result else 1)
    return [(i, result.get(i)) for i in range(1, n + 1)]


def _cell_source_str(cell):
    src = cell.source
    return "\n".join(src) if isinstance(src, list) else (src or "")


def _is_step_summary(cell):
    if cell.cell_type != "markdown":
        return False
    src = _cell_source_str(cell).strip()
    first_line = src.split("\n")[0].strip() if src else ""
    return "summary" in first_line.lower()


def _step_separator(step_label):
    color = "#14a3a8"
    st.markdown(
        f'''
        <div style="display: flex; align-items: center; gap: 1rem; margin: 1.25rem 0;">
            <div style="flex: 1; height: 4px; background: linear-gradient(90deg, {color}, #14a3a8); border-radius: 2px;"></div>
            <span style="font-weight: 700; color: {color}; font-size: 3rem; white-space: nowrap;">STEP {step_label}</span>
            <div style="flex: 1; height: 4px; background: linear-gradient(90deg, #14a3a8, {color}); border-radius: 2px;"></div>
        </div>
        ''',
        unsafe_allow_html=True,
    )


# Keep plain-text outputs (including printed tables) in monospace for alignment.
_TEXT_OUTPUT_STYLE = (
    "margin: 0; white-space: pre-wrap; word-break: break-word; color: #0f172a; "
    "font-family: ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Monaco, Consolas, "
    "'Liberation Mono', 'Courier New', monospace; font-size: 1.25rem; line-height: 1.5;"
)


def _normalize_output_text(text: Any) -> str:
    import re
    if isinstance(text, list):
        text = "".join(str(t) for t in text)
    else:
        text = str(text)
    # Strip ANSI escape codes to prevent black highlight artifacts
    text = re.sub(r'\x1b\[[0-9;]*m', '', text)
    text = re.sub(r'\x1b\[[\d;]*[A-Za-z]', '', text)
    return text.replace("\r\n", "\n").replace("\r", "\n")


# Notebook HTML outputs and chat replies are untrusted (they can echo dataset contents, or an
# LLM's text): they are rendered inside the app page, so only an allowlist of formatting
# markup survives. No scripts, event handlers, iframes, objects, forms or <style> blocks.
_SAFE_HTML_TAGS = {
    "a", "abbr", "b", "blockquote", "br", "caption", "code", "col", "colgroup", "dd", "del", "div",
    "dl", "dt", "em", "font", "h1", "h2", "h3", "h4", "h5", "h6", "hr", "i", "img", "ins", "kbd",
    "li", "mark", "ol", "p", "pre", "q", "s", "samp", "small", "span", "strong", "sub", "sup",
    "table", "tbody", "td", "tfoot", "th", "thead", "tr", "u", "ul",
}
_SAFE_HTML_ATTRIBUTES = {
    "*": {"style", "title", "align", "valign"},
    "a": {"href"},
    "img": {"src", "alt", "width", "height"},
    "td": {"colspan", "rowspan"},
    "th": {"colspan", "rowspan"},
    "col": {"span"},
    "colgroup": {"span"},
    "font": {"color"},
    "table": {"border", "cellpadding", "cellspacing"},
    "ol": {"start"},
}
# Inline styles: formatting only (no positioning/overlays, no url() fetches)
_SAFE_STYLE_PROPERTIES = {
    "color", "background-color", "text-align", "vertical-align", "font-weight", "font-style",
    "font-size", "font-family", "text-decoration", "white-space", "border", "border-collapse",
    "border-color", "border-style", "border-width", "border-top", "border-bottom", "border-left",
    "border-right", "padding", "padding-top", "padding-bottom", "padding-left", "padding-right",
    "margin", "margin-top", "margin-bottom", "margin-left", "margin-right", "width", "max-width",
    "min-width", "height",
}
_BASE64_RE = re.compile(r"[A-Za-z0-9+/=\s]*")


def _safe_html_attribute(tag: str, attr: str, value: str) -> str | None:
    # data: URLs only as <img> sources with an image type (no data:text/html links)
    if attr in ("href", "src") and value.strip().lower().startswith("data:"):
        if not (tag == "img" and attr == "src" and value.strip().lower().startswith("data:image/")):
            return None
    return value


def _sanitize_html(fragment: str) -> str:
    """Allowlist-sanitize an untrusted HTML fragment before it is inserted into the page."""
    return nh3.clean(
        str(fragment),
        tags=_SAFE_HTML_TAGS,
        attributes=_SAFE_HTML_ATTRIBUTES,
        attribute_filter=_safe_html_attribute,
        url_schemes={"http", "https", "mailto", "data"},
        filter_style_properties=_SAFE_STYLE_PROPERTIES,
        link_rel="noopener noreferrer",
    )


def _joined(value: Any) -> str:
    return "".join(str(v) for v in value) if isinstance(value, list) else str(value)


def _image_output_html(data: dict) -> list[str]:
    """SVG / PNG outputs as <img> tags (SVG as a data URL, so its scripts never run)."""
    parts = []
    if "image/svg+xml" in data:
        svg_b64 = base64.b64encode(_joined(data["image/svg+xml"]).encode("utf-8")).decode("ascii")
        parts.append(
            f'<div style="margin-top:0.5em;"><img src="data:image/svg+xml;base64,{svg_b64}" '
            'style="max-width:100%;height:auto;" /></div>'
        )
    if "image/png" in data:
        b64 = _joined(data["image/png"])
        if _BASE64_RE.fullmatch(b64):
            b64 = "".join(b64.split())
            parts.append(f'<div style="margin-top:0.5em;"><img src="data:image/png;base64,{b64}" style="max-width:100%;height:auto;" /></div>')
        else:
            parts.append('<span style="color:#6b7280;font-size:1.25rem;">[Image output]</span>')
    return parts


def _render_cell_outputs(cell, show_success_toast: bool = False):
    if cell.cell_type != "code":
        return
    outputs = getattr(cell, "outputs", []) or []
    if not outputs:
        return
    parts = []
    for out in outputs:
        ot = out.get("output_type", "")
        if ot == "stream":
            text = _normalize_output_text(out.get("text", ""))
            if text.strip():
                name = out.get("name", "stdout")
                color = "#0f172a" if name == "stdout" else "#c53030"
                parts.append(
                    f'<div style="{_TEXT_OUTPUT_STYLE} color:{color};">{html.escape(text)}</div>'
                )
        elif ot in ("execute_result", "display_data"):
            data = out.get("data", {})
            exec_count = out.get("execution_count") if ot == "execute_result" else None
            prefix = (
                f'<span style="font-style:italic;color:#6b7280;">Out[{html.escape(str(exec_count))}]:</span> '
                if exec_count is not None else ""
            )
            if "text/html" in data:
                html_val = _sanitize_html(_joined(data["text/html"]))
                parts.append(f'<div class="output_html">{prefix}<div style="margin-top:0.25em;">{html_val}</div></div>')
            elif "text/plain" in data:
                plain = _normalize_output_text(data["text/plain"])
                parts.append(f'<div style="{_TEXT_OUTPUT_STYLE}">{prefix}{html.escape(plain)}</div>')
            parts.extend(_image_output_html(data))
        elif ot == "error":
            tb = out.get("traceback", [])
            if isinstance(tb, list):
                tb = "\n".join(str(t) for t in tb)
            tb = _normalize_output_text(tb)
            parts.append(
                f'<div style="{_TEXT_OUTPUT_STYLE} color:#c53030; background:rgba(254,226,226,0.4); padding:0.5rem; border-radius:4px;">{html.escape(tb)}</div>'
            )
    if not parts:
        return
    inner = "\n".join(parts)
    toast_html = (
        '<div class="cellvoyager-success-toast cellvoyager-success-toast-overlay">Code cell successfully executed</div>'
        if show_success_toast
        else ""
    )
    container_html = (
        '<div class="cv-cell-output" style="position:relative; margin-top:0.35rem; border:1px solid rgba(151,166,175,0.35); '
        'border-radius:6px; background:#ffffff; color:#0f172a; padding:0.6rem 0.75rem; cursor:pointer;" '
        'title="Click to toggle scrollable view">'
        f"{toast_html}{inner}"
        "</div>"
    )
    st.markdown(
        container_html,
        unsafe_allow_html=True,
    )


def _render_cell_display(cell):
    src = _cell_source_str(cell)
    if cell.cell_type == "markdown":
        st.markdown(src)
    else:
        st.code(src, language="python")
        _render_cell_outputs(cell)


def _render_editable_cell(cell, cell_idx, pause_id, nb_path, use_button=False):
    src = _cell_source_str(cell)
    height = min(300, max(80, 60 + len(src.splitlines()) * 18))
    editor_key = f"pause_cell_{pause_id}_{cell_idx}"
    ace_key = f"ace_{editor_key}"
    editing_key = f"pause_cell_editing_{pause_id}_{cell_idx}"
    saved_key = f"pause_cell_saved_at_{pause_id}_{cell_idx}"

    if editor_key not in st.session_state:
        st.session_state[editor_key] = src
        st.session_state.pop(ace_key, None)
    elif not st.session_state.get(editing_key, False):
        # When not actively editing, sync the editor cache to latest notebook source.
        st.session_state[editor_key] = src
        st.session_state.pop(ace_key, None)

    editing = st.session_state.get(editing_key, False)

    run_success = st.session_state.get("_cell_run_success")
    is_success_this_cell = (
        isinstance(run_success, dict)
        and run_success.get("nb_path") == nb_path
        and run_success.get("pause_id") == pause_id
        and int(run_success.get("cell_index", -1)) == cell_idx
        and (time.time() - float(run_success.get("completed_at", 0.0))) <= 10.0
    )

    with st.container(border=True):
        if cell.cell_type == "code":
            if editing:
                try:
                    from streamlit_ace import st_ace  # Optional syntax-highlighted editor
                    ace_height = min(
                        900,
                        max(
                            170,
                            36 + len((st.session_state.get(editor_key, src) or "").splitlines()) * 22,
                        ),
                    )

                    editor = st_ace(
                        value=st.session_state.get(editor_key, src),
                        language="python",
                        theme="monokai",
                        height=ace_height,
                        key=ace_key,
                        auto_update=True,
                        wrap=True,
                        show_gutter=False,
                        font_size=18,
                    )
                    if editor is None:
                        editor = st.session_state.get(editor_key, src)
                    st.session_state[editor_key] = editor
                except Exception:
                    editor = st.text_area(
                        "Code source",
                        height=height,
                        key=editor_key,
                        label_visibility="collapsed",
                    )
                _btn = st.button if use_button else st.form_submit_button
                if _btn("Save", key=f"save_cell_{pause_id}_{cell_idx}"):
                    st.session_state["_cell_inline_edit_toggled"] = True
                    st.session_state[saved_key] = time.time()
                    st.session_state[editing_key] = False
                saved_at = st.session_state.get(saved_key)
                if saved_at:
                    st.caption(f"Saved at {time.strftime('%H:%M:%S', time.localtime(saved_at))}")
            else:
                st.code(st.session_state.get(editor_key, src), language="python")
                _btn = st.button if use_button else st.form_submit_button
                if _btn("✏️ Edit cell", key=f"edit_cell_{pause_id}_{cell_idx}"):
                    st.session_state[editing_key] = True
                    st.session_state["_cell_inline_edit_toggled"] = True
                editor = st.session_state.get(editor_key, src)
            _render_cell_outputs(cell, show_success_toast=is_success_this_cell)
        else:
            if editing:
                editor = st.text_area(
                    "Markdown source",
                    height=height,
                    key=editor_key,
                    label_visibility="collapsed",
                )
                _btn = st.button if use_button else st.form_submit_button
                if _btn("Save", key=f"save_cell_{pause_id}_{cell_idx}"):
                    st.session_state["_cell_inline_edit_toggled"] = True
                    st.session_state[saved_key] = time.time()
                    st.session_state[editing_key] = False
                saved_at = st.session_state.get(saved_key)
                if saved_at:
                    st.caption(f"Saved at {time.strftime('%H:%M:%S', time.localtime(saved_at))}")
            else:
                st.markdown(st.session_state.get(editor_key, src))
                _btn = st.button if use_button else st.form_submit_button
                if _btn("✏️ Edit cell", key=f"edit_cell_{pause_id}_{cell_idx}"):
                    st.session_state[editing_key] = True
                    st.session_state["_cell_inline_edit_toggled"] = True
                editor = st.session_state.get(editor_key, src)
    return editor


def _save_last_displayed_snapshot(nb_path: str, nb, output_dir: str | None) -> None:
    """Save a snapshot of the notebook for restore-on-stop. Called when rendering during run."""
    if not output_dir:
        return
    out = Path(output_dir)
    snap_dir = out / _LAST_DISPLAYED_DIR
    snap_dir.mkdir(exist_ok=True)
    nb_name = Path(nb_path).name
    try:
        import nbformat as nbf
        with open(snap_dir / nb_name, "w", encoding="utf-8") as f:
            nbf.write(nb, f)
    except Exception:
        pass


def _restore_last_displayed(output_dir: Path) -> None:
    """Overwrite notebooks with last-displayed snapshots (used when user stops analysis)."""
    snap_dir = output_dir / _LAST_DISPLAYED_DIR
    if not snap_dir.exists():
        return
    for snap in snap_dir.glob("*.ipynb"):
        target = output_dir / snap.name
        if target.exists():
            try:
                import shutil
                shutil.copy2(snap, target)
            except Exception:
                pass


def _render_notebook_jupyter_style(nb_path, editable=False, pause_id=None, standalone_edit=False, save_snapshot=False, output_dir=None, sidebar_actions=False):
    """Render notebook. When standalone_edit=True (completed analyses), show Edit/Save only; no agent feedback."""
    import nbformat as nbf
    try:
        with open(nb_path, encoding="utf-8") as f:
            content = f.read()
        if not content.strip():
            st.warning(f"Notebook is empty or still being written: `{Path(nb_path).name}`")
            return None
        nb = nbf.reads(content, as_version=4)
        if save_snapshot and output_dir:
            _save_last_displayed_snapshot(nb_path, nb, output_dir)
    except (nbf.reader.NotJSONError, ValueError, Exception) as e:
        st.warning(f"Could not load notebook `{Path(nb_path).name}` (empty or invalid): {e}")
        return None
    # If a cell was just killed, clear its outputs from the notebook so the error doesn't linger
    _killed = st.session_state.pop("_killed_cell", None)
    if _killed and _killed.get("nb_path") == str(nb_path):
        _ki = _killed.get("cell_index")
        if _ki is not None and _ki < len(nb.cells) and nb.cells[_ki].cell_type == "code":
            nb.cells[_ki].outputs = []
            try:
                with open(nb_path, "w", encoding="utf-8") as f:
                    nbf.write(nb, f)
            except Exception:
                pass
    # Read the running-cell signal file (written by the execution backend) — only if it is
    # about this notebook (other analyses' tabs must not show the indicator).
    _running_cell_info = _read_running_cell(nb_path)
    edit_mode = editable and pause_id and st.session_state.get(f"pause_edit_mode_{pause_id}", False)
    if edit_mode:
        st.markdown(
            """
            <style>
            @keyframes cellvoyager-success-fade {
                0% { opacity: 0; transform: translateY(4px); }
                8% { opacity: 1; transform: translateY(0); }
                80% { opacity: 1; transform: translateY(0); }
                100% { opacity: 0; transform: translateY(-2px); }
            }
            .cellvoyager-success-toast {
                border: 1px solid #86efac;
                background: #ecfdf3;
                color: #166534;
                border-radius: 10px;
                padding: 0.5rem 0.75rem;
                font-size: 1.25rem;
                font-weight: 600;
                animation: cellvoyager-success-fade 10s ease forwards;
                text-align: center;
                white-space: nowrap;
            }
            .cellvoyager-success-toast-overlay {
                position: absolute;
                top: 0.55rem;
                right: 0.6rem;
                z-index: 2;
                box-shadow: 0 3px 10px rgba(22, 101, 52, 0.16);
                pointer-events: none;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
    # Auto-open a newly inserted cell for editing
    open_cell = st.session_state.pop("open_edit_cell", None)
    if open_cell is not None and pause_id:
        st.session_state[f"pause_cell_editing_{pause_id}_{open_cell}"] = True
        # Clear any stale cached content so the new blank cell starts empty
        _ek = f"pause_cell_{pause_id}_{open_cell}"
        st.session_state.pop(_ek, None)
        st.session_state.pop(f"ace_{_ek}", None)

    cell_sources = []
    run_clicked = None
    insert_after_idx = -1
    insert_type = None
    step_display_counter = 0
    run_monitor = st.session_state.get("_cell_run_monitor")
    for i, cell in enumerate(nb.cells):
        if _is_step_summary(cell):
            step_display_counter += 1
            _step_separator(str(step_display_counter))
        with st.container():
            cell_kind = "Code" if cell.cell_type == "code" else "Markdown"
            st.markdown(f"**Cell {i}** · {cell_kind}")
            if edit_mode:
                edited = _render_editable_cell(cell, i, pause_id, nb_path, use_button=sidebar_actions)
                cell_sources.append(edited)
            else:
                _render_cell_display(cell)
                if editable:
                    cell_sources.append(_cell_source_str(cell))
                # In non-edit running view, show progress for the currently executing cell
                # using the signal file written by the execution backend
                if (not edit_mode and not editable
                        and cell.cell_type == "code"
                        and _running_cell_info is not None
                        and _running_cell_info["cell_index"] == i):
                    _elapsed = time.time() - _running_cell_info["started_at"]
                    _rc, _kc = st.columns([4, 1])
                    with _rc:
                        st.info(f"⏳ Running... ({_elapsed:.0f}s)")
                    with _kc:
                        if st.button("⛔ Kill", key=f"kill_cell_agent_{nb_path}_{i}", type="primary"):
                            _request_kill_cell(nb_path, i)
            if edit_mode:
                if cell.cell_type == "code" and not standalone_edit:
                    is_running_this_cell = (
                        isinstance(run_monitor, dict)
                        and run_monitor.get("nb_path") == nb_path
                        and run_monitor.get("pause_id") == pause_id
                        and int(run_monitor.get("cell_index", -1)) == i
                    )
                    if is_running_this_cell:
                        elapsed = time.monotonic() - float(run_monitor.get("started_monotonic", time.monotonic()))
                        _rc, _kc = st.columns([4, 1])
                        with _rc:
                            st.info(f"⏳ Running code cell... ({elapsed:.0f}s)")
                        with _kc:
                            if st.button("⛔ Kill", key=f"kill_cell_edit_{pause_id}_{i}", type="primary"):
                                if not _request_kill_cell(nb_path, i):
                                    # Not started yet (or already finished): withdraw the request.
                                    _out = Path(nb_path).parent
                                    _req = _read_json(_out / _EXECUTE_REQUEST_FILE)
                                    if isinstance(_req, dict) and _req.get("request_id") == run_monitor.get("request_id"):
                                        (_out / _EXECUTE_REQUEST_FILE).unlink(missing_ok=True)
                                st.session_state.pop("_cell_run_monitor", None)
                                st.session_state["_killed_cell"] = {
                                    "nb_path": nb_path,
                                    "cell_index": i,
                                }
                                st.rerun()
                    else:
                        _btn = st.button if sidebar_actions else st.form_submit_button
                        if _btn(
                            "▶ Run Code Cell",
                            key=f"run_cell_{pause_id}_{i}",
                            type="primary",
                            width="stretch",
                            # One cell at a time: a second request would replace the pending one
                            disabled=isinstance(run_monitor, dict),
                        ):
                            run_clicked = i
                ins_cols = st.columns([1, 1, 2])
                with ins_cols[0]:
                    _btn = st.button if sidebar_actions else st.form_submit_button
                    if _btn("Insert Code Below", key=f"ins_code_{pause_id}_{i}"):
                        insert_after_idx = i
                        insert_type = "code"
                with ins_cols[1]:
                    _btn = st.button if sidebar_actions else st.form_submit_button
                    if _btn("Insert Markdown Below", key=f"ins_md_{pause_id}_{i}"):
                        insert_after_idx = i
                        insert_type = "markdown"
            st.divider()
    add_code, add_md, continue_clicked, finish_clicked, edit_clicked, save_clicked = False, False, False, False, False, False
    if editable:
        if sidebar_actions:
            # Feedback textarea lives in the sidebar; just read the value here
            feedback = st.session_state.get(f"pause_feedback_{pause_id}", "")
            # Consume sidebar button flags set this rerun
            if st.session_state.pop("_sb_continue", False):
                continue_clicked = True
            if st.session_state.pop("_sb_edit", False):
                edit_clicked = True
            if st.session_state.pop("_sb_finish", False):
                finish_clicked = True
        elif not standalone_edit:
            st.markdown(
                '<div class="feedback-box-header">💬 <strong>Feedback for the agent (gets passed to the Agent once you hit Continue Analysis)</strong></div>',
                unsafe_allow_html=True,
            )
            feedback = st.text_area(
                "Feedback",
                placeholder="e.g., focus more on cluster 3, or skip the next visualization...",
                height=100, key=f"pause_feedback_{pause_id}", label_visibility="collapsed",
            )
            st.caption("Click Edit to modify cells, or Continue/Finish to proceed.")
        else:
            feedback = ""
            st.caption("Click Edit to modify cells, then Save changes to persist edits.")
        if not sidebar_actions:
            try:
                from streamlit_extras.stylable_container import stylable_container
                button_container = stylable_container(
                    key=f"pause_buttons_{pause_id}",
                    css_styles="""
                        button {
                            padding: 0.5rem 2rem !important;
                            font-size: 1.75rem !important;
                            font-weight: 700 !important;
                            min-height: 48px !important;
                        }
                    """,
                )
            except ImportError:
                button_container = st.container()
            with button_container:
                if standalone_edit:
                    btn_cols = st.columns(2)
                    with btn_cols[0]:
                        edit_clicked = st.form_submit_button("✏️ Edit", help="Show edit options for cells", type="primary", width="stretch")
                    with btn_cols[1]:
                        save_clicked = st.form_submit_button("💾 Save changes", help="Save notebook edits", type="primary", width="stretch")
                else:
                    _, c1, c2, c3, _ = st.columns([0.4, 1, 1, 1, 0.4])
                    with c1:
                        edit_clicked = st.form_submit_button("Edit Analysis", help="Show edit options for cells", type="primary", width="stretch")
                    with c2:
                        continue_clicked = st.form_submit_button("Continue Analysis", help="Send feedback and continue analysis", type="primary", width="stretch")
                    with c3:
                        finish_clicked = st.form_submit_button("Finish Analysis", help="Tell agent to finish the analysis", type="primary", width="stretch")
        if edit_mode and not standalone_edit:
            st.caption("Use per-cell controls to run and insert below. Run code cells, then Continue or Finish.")
        if add_code and insert_type is None:
            insert_after_idx = len(nb.cells) - 1
            insert_type = "code"
        elif add_md and insert_type is None:
            insert_after_idx = len(nb.cells) - 1
            insert_type = "markdown"
        return cell_sources, feedback, nb, run_clicked, insert_after_idx, insert_type, continue_clicked, finish_clicked, edit_clicked, save_clicked
    return None


def _pause_request_path():
    out = st.session_state.get("run_output_dir")
    if not out:
        return None
    return Path(out) / _PAUSE_REQUEST_FILE


def _pause_response_path():
    out = st.session_state.get("run_output_dir")
    if not out:
        return None
    return Path(out) / _PAUSE_RESPONSE_FILE


def _chat_via_api(messages: list, output_dir: str, analysis_idx: int | None = None) -> str | None:
    try:
        import nbformat as nbf
    except ImportError:
        return None
    out = Path(output_dir)
    if analysis_idx is not None:
        notebooks = sorted(out.glob(f"*_analysis_{analysis_idx}.ipynb"))
    else:
        notebooks = list(out.glob("*.ipynb"))
    context_parts = []
    for nb_path in notebooks[:3]:
        try:
            with open(nb_path, encoding="utf-8") as f:
                nb = nbf.read(f, as_version=4)
            for cell in nb.cells[:50]:
                src = "\n".join(cell.source) if isinstance(cell.source, list) else (cell.source or "")
                if src.strip():
                    context_parts.append(f"[{cell.cell_type}]\n{src[:2000]}")
        except Exception:
            pass
    context = "\n\n---\n\n".join(context_parts)[:15000]
    system = (
        "You are the agent that performed this single-cell transcriptomics analysis. "
        "The user is viewing the Jupyter notebook with your results. Answer their questions concisely based on the notebook content below.\n\n"
        "Notebook content:\n" + (context or "(no notebook loaded)")
    )
    llm = _utility_llm(output_dir)
    if llm is None:
        return None
    try:
        api_messages = [
            {"role": m["role"], "content": m["content"]}
            for m in messages
            if m.get("role") in ("user", "assistant")
        ]
        return llm.complete(api_messages, system=system) or None
    except Exception as e:
        print(f"[cellvoyager gui] chat failed ({llm.spec.id}): {e}", file=sys.stderr)
        return None


def _render_chat_box(
    output_dir: str | None,
    analysis_idx: int | None = None,
    floating: bool = False,
):
    """Lightweight chat panel with message history and input bar.
    When floating=True, pins the parent column to the viewport."""
    if not output_dir:
        return

    # Header with expand/collapse toggle
    expanded = st.session_state.get("cv_chat_expanded", False)
    _h_col, _btn_col = st.columns([3, 1])

    with _h_col:
        st.markdown(
            '<p style="margin:0 0 0.4rem 0;font-size:0.95rem;font-weight:700;color:#1e293b">💬 Chat with Agent</p>',
            unsafe_allow_html=True,
        )
    with _btn_col:
        if st.button(
            "✕ Close" if expanded else "⤢ Expand",
            key=f"cv_chat_expand_btn_{analysis_idx}",
            help="Close overlay" if expanded else "Expand to full overlay",
        ):
            st.session_state["cv_chat_expanded"] = not expanded
            st.rerun()

    suffix = f"_analysis_{analysis_idx}" if analysis_idx is not None else ""
    key = f"agent_chat_{output_dir}{suffix}"
    pending_reply_key = f"agent_chat_pending_reply_{output_dir}{suffix}"
    if key not in st.session_state:
        st.session_state[key] = _load_chat_history(output_dir, analysis_idx)
    messages = st.session_state[key]

    # CSS — base styles + optional overlay when expanded
    _overlay_css = (
        # Backdrop — covers everything including sidebar; pointer-events blocks interaction with background
        "body::before { content:''; position:fixed; inset:0; background:rgba(0,0,0,0.52); z-index:9998; pointer-events:all; }"
        # Float chat column as centered modal above the backdrop
        "[data-testid='stColumn']:has([data-testid='stForm']) {"
        "  position:fixed !important; top:5vh !important; left:calc(28rem + (100vw - 28rem) / 2) !important;"
        "  transform:translateX(-50%) !important; width:min(70vw, calc(100vw - 30rem)) !important;"
        "  max-height:90vh !important; overflow-y:auto !important;"
        "  z-index:9999 !important; background:#fff !important;"
        "  border-radius:16px !important; box-shadow:0 32px 80px rgba(0,0,0,0.35) !important;"
        "  padding:28px !important; pointer-events:all !important; }"
        # Pin close button to top-right corner of the modal
        # Target the header row specifically: has a <p> but NOT an <input> (unlike the form's input row)
        "[data-testid='stColumn']:has([data-testid='stForm']) [data-testid='stHorizontalBlock']:has(p):not(:has(input)) [data-testid='stColumn']:last-child {"
        "  position:absolute !important; top:16px !important; right:20px !important; width:auto !important; }"
        "[data-testid='stColumn']:has([data-testid='stForm']) [data-testid='stHorizontalBlock']:has(p):not(:has(input)) [data-testid='stColumn']:last-child button {"
        "  width:auto !important; padding:3px 12px !important; font-size:0.8rem !important; }"
    ) if expanded else ""

    st.markdown(
        '<div class="cv-chat-top-anchor"></div>'
        '<style>'
        '[data-testid="InputInstructions"] { display:none !important; }'
        # Fix gap above expand button: vertically align header row
        '[data-testid="stColumn"]:has([data-testid="stForm"]) [data-testid="stHorizontalBlock"]:first-of-type { align-items:center !important; }'
        '[data-testid="stColumn"]:has([data-testid="stForm"]) [data-testid="stHorizontalBlock"]:first-of-type [data-testid="stColumn"]:last-child > div { margin-top:0 !important; padding-top:0 !important; }'
        # Form styles
        '[data-testid="stForm"] { border:none !important; padding:0 !important; margin:0 !important; }'
        '[data-testid="stForm"] > div { padding:0 !important; margin:0 !important; }'
        '[data-testid="stForm"] [data-testid="stHorizontalBlock"] { gap:6px !important; padding:0 !important; }'
        '[data-testid="stForm"] [data-testid="stColumn"] { padding:0 !important; min-width:0 !important; }'
        '[data-testid="stForm"] button { width:100% !important; padding:4px 6px !important; min-height:0 !important; font-size:0.85rem !important; }'
        # Expand/Close button — smaller font so it stays on one line at laptop screen widths
        '[data-testid="stColumn"]:has([data-testid="stForm"]) [data-testid="stHorizontalBlock"]:first-of-type [data-testid="stColumn"]:last-child button { font-size:0.72rem !important; padding:3px 8px !important; white-space:nowrap !important; overflow:visible !important; }'
        # Analysis label + selector row — align items vertically
        '[data-testid="stColumn"]:has([data-testid="stForm"]) [data-testid="stHorizontalBlock"]:has(select) { align-items:center !important; }'
        '[data-testid="stForm"] input { background:#fff !important; border:1px solid #cbd5e1 !important; border-radius:6px !important; color:#0f172a !important; }'
        '[data-testid="stForm"] input::placeholder { color:#94a3b8 !important; }'
        '[data-testid="stColumn"]:has(.cv-chat-top-anchor) [data-testid="stForm"] { margin-bottom:0 !important; padding-bottom:0 !important; border:none !important; }'
        '[data-testid="stColumn"]:has(.cv-chat-top-anchor) [data-testid="stForm"] > div { padding-bottom:0 !important; gap:0 !important; }'
        '[data-testid="stColumn"]:has(.cv-chat-top-anchor) [data-testid="stVerticalBlockBorderWrapper"] { margin-bottom:0 !important; padding-bottom:0 !important; }'
        '[data-testid="stColumn"]:has(.cv-chat-top-anchor) [data-testid="stVerticalBlock"] { gap:0.35rem !important; }'
        '[data-testid="stColumn"]:has(.cv-chat-top-anchor) .cv-chat-anchor { display:none !important; }'
        # Script-only st.html elements: no box, no flex gap
        '[data-testid="stColumn"]:has(.cv-chat-top-anchor) [data-testid="stElementContainer"]:has(.cv-js) { display:none !important; }'
        # Chat box container — prominent border so it stands out on dark backgrounds
        '[data-testid="stColumn"]:has(.cv-chat-top-anchor) { background:#ffffff !important; border:2px solid #60a5fa !important; border-radius:12px !important; padding:0.75rem 0.75rem 0.25rem 0.75rem !important; box-shadow:0 0 20px rgba(96,165,250,0.6), 0 0 40px rgba(96,165,250,0.25) !important; max-height:500px !important; overflow-y:auto !important; }'
        # All text inside chat box — force dark (override dark theme)
        '[data-testid="stColumn"]:has(.cv-chat-top-anchor) * { color:#0f172a !important; }'
        # Buttons inside chat box — restore white text for dark-theme buttons
        '[data-testid="stColumn"]:has(.cv-chat-top-anchor) button { color:#ffffff !important; background-color:rgb(19,23,32) !important; }'
        '[data-testid="stColumn"]:has(.cv-chat-top-anchor) button p,'
        '[data-testid="stColumn"]:has(.cv-chat-top-anchor) button span { color:#ffffff !important; }'
        # Selectbox inside chat box — white text on dark background
        '[data-testid="stColumn"]:has(.cv-chat-top-anchor) [data-testid="stSelectbox"] *,'
        '[data-testid="stColumn"]:has(.cv-chat-top-anchor) select,'
        '[data-testid="stColumn"]:has(.cv-chat-top-anchor) [data-baseweb="select"] * { color:#ffffff !important; }'
        # User bubble text — keep white
        '.cv-user-bubble, .cv-user-bubble * { color:#ffffff !important; }'
        # Agent response bubble text — force dark on all children
        '.cv-agent-bubble, .cv-agent-bubble * { color:#0f172a !important; }'
        + _overlay_css +
        '</style>',
        unsafe_allow_html=True,
    )
    _run_js(
        """<script>
        (function() {
          const p = window;
          const setInputAttrs = () => {
            p.document.querySelectorAll(
              '[data-testid="stChatInputTextArea"] textarea, .stTextInput input'
            ).forEach(el => {
              el.setAttribute('autocomplete', 'off');
              el.setAttribute('autocorrect', 'off');
              el.setAttribute('autocapitalize', 'off');
              el.setAttribute('spellcheck', 'false');
            });
          };
          const killGaps = () => {
            p.document.querySelectorAll('[data-testid="stForm"]').forEach(form => {
              let el = form;
              for (let i = 0; i < 12; i++) {
                el.style.setProperty('margin-bottom', '0', 'important');
                el.style.setProperty('padding-bottom', '0', 'important');
                el.style.setProperty('margin-right', '0', 'important');
                el.style.setProperty('padding-right', '0', 'important');
                if (!el.parentElement) break;
                if (el.matches('[data-testid="stColumn"]')) { el = el.parentElement; break; }
                el = el.parentElement;
              }
            });
            p.document.querySelectorAll('[data-testid="stColumn"]').forEach(col => {
              if (col.querySelector('[data-testid="stForm"]')) {
                col.style.setProperty('padding-bottom', '0', 'important');
                col.style.setProperty('padding-right', '0', 'important');
              }
            });
          };
          setInputAttrs(); killGaps();
          [300, 800, 1500].forEach(t => setTimeout(() => { setInputAttrs(); killGaps(); }, t));
          const obs = new MutationObserver(killGaps);
          obs.observe(p.document.body, { childList: true, subtree: true });
          setTimeout(() => obs.disconnect(), 6000);
        })();
        </script>"""
    )

    # Scrollable message history — user bubbles right, assistant left
    _history_height = 520 if expanded else 280
    with st.container(height=_history_height, border=False):
        for msg in messages:
            if msg["role"] == "user":
                safe = html.escape(msg["content"]).replace("\n", "<br>")
                st.markdown(
                    f'<div style="display:flex;justify-content:flex-end;margin:4px 8px 4px 0">'
                    f'<div class="cv-user-bubble" style="background:#2563eb;color:#fff;padding:8px 12px;'
                    f'border-radius:16px 16px 4px 16px;max-width:85%;font-size:1.25rem;line-height:1.45">'
                    f'{safe}</div></div>',
                    unsafe_allow_html=True,
                )
            else:
                # Model output: Markdown -> HTML, then allowlist-sanitized (raw HTML in the reply
                # must not run in the app page)
                rendered = _sanitize_html(
                    _markdown.markdown(msg["content"], extensions=["nl2br", "tables", "fenced_code"])
                )
                st.markdown(
                    f'<div style="display:flex;justify-content:flex-start;margin:4px 0">'
                    f'<div class="cv-agent-bubble" style="background:#f1f5f9;padding:8px 12px;'
                    f'border-radius:16px 16px 16px 4px;max-width:85%;font-size:1.25rem;line-height:1.45">'
                    f'{rendered}</div></div>',
                    unsafe_allow_html=True,
                )
        if st.session_state.get(pending_reply_key, False):
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    reply = _chat_via_api(messages, output_dir, analysis_idx=analysis_idx)
                    messages.append({
                        "role": "assistant",
                        "content": reply or "*(Could not get a response. Your message was saved.)*",
                    })
                    _save_chat_history(output_dir, analysis_idx, messages)
                    # Clear AFTER reply is received so any rerun mid-spinner retries correctly
                    st.session_state.pop(pending_reply_key, None)
            st.rerun()

    # Input bar
    with st.form(key=f"chat_form_{key}", clear_on_submit=True):
        cols = st.columns([10, 1])
        with cols[0]:
            user_input = st.text_input(
                "Message", placeholder="Ask about the results…", label_visibility="collapsed"
            )
        with cols[1]:
            submitted = st.form_submit_button("→", width="stretch")
    if submitted and user_input.strip():
        messages.append({"role": "user", "content": user_input.strip()})
        _save_chat_history(output_dir, analysis_idx, messages)
        st.session_state[pending_reply_key] = True
        st.rerun()

    # Bottom sentinel
    st.markdown('<div class="cv-chat-anchor"></div>', unsafe_allow_html=True)
    if floating:
        _run_js(
            """
            <script>
            (function () {
              try {
                const p = window;
                const applyFloatAll = () => {
                  // Apply floating to ALL chat columns (each tab has its own)
                  const anchors = p.document.querySelectorAll('.cv-chat-top-anchor');
                  anchors.forEach(anchor => {
                    let col = anchor.parentElement;
                    while (col && col.getAttribute && col.getAttribute('data-testid') !== 'stColumn') {
                      col = col.parentElement;
                    }
                    if (!col) return;
                    Object.assign(col.style, {
                      position:    'sticky',
                      top:         '3.5rem',
                      alignSelf:   'flex-start',
                      maxHeight:   'calc(100vh - 5rem)',
                      overflowY:   'auto',
                      zIndex:      '998',
                      borderRadius:'10px',
                      boxShadow:   '0 4px 20px rgba(30,64,175,0.18)',
                      padding:     '0.5rem',
                    });
                  });
                  return anchors.length > 0;
                };
                // Retry until anchors are in DOM
                let tries = 0;
                const retry = () => { if (!applyFloatAll() && tries++ < 20) setTimeout(retry, 150); };
                retry();
                // Re-apply on resize
                if (!p._cvChatResizeWired) {
                  p._cvChatResizeWired = true;
                  p.addEventListener('resize', applyFloatAll, { passive: true });
                }
                // Re-apply whenever DOM changes (Streamlit reruns may recreate the column)
                if (!p._cvChatObserver) {
                  p._cvChatObserver = new p.MutationObserver(() => applyFloatAll());
                  p._cvChatObserver.observe(p.document.body, { childList: true, subtree: false });
                }
              } catch (e) {}
            })();
            </script>
            """
        )


def _run_js(script: str) -> None:
    """Run a <script> in the app page itself, with no visible output (replaces the deprecated
    zero-height components.html iframes; code uses window/document directly, not window.parent).
    The script runs when the element first renders and again only if its text changes."""
    st.html(f'<span class="cv-js"></span>{script}', unsafe_allow_javascript=True)


def _render_edit_mode_banner_sticky() -> None:
    """Render the edit mode banner fixed at center-right of the viewport, following the user as they scroll."""
    has_ace = True
    try:
        import streamlit_ace  # noqa: F401
    except Exception:
        has_ace = False
    tip = "" if has_ace else '<p style="font-size:1.1rem;color:#6b7280;margin-top:0.4rem;">Tip: install <code>streamlit-ace</code> for syntax highlighting.</p>'
    st.markdown(
        f"""
        <div style="position:fixed;top:50%;right:1.5rem;transform:translateY(-50%);
            width:22%;max-width:280px;z-index:1000;
            background:#eff6ff;border:1px solid #bfdbfe;border-radius:8px;
            padding:1rem;font-size:1.25rem;color:#1e40af;
            box-shadow:0 2px 10px rgba(30,64,175,0.15);">
            <strong>Edit mode is ON.</strong> Click <strong>Edit cell</strong> on any cell to modify it,
            then <strong>Save</strong> to apply changes. To <strong>run</strong> a code cell, click
            <strong>Run Code Cell</strong>.
            {tip}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _should_show_chat():
    if st.session_state.get("run_started") and _has_live_run():
        proc = st.session_state.get("run_proc")
        in_pause = (
            st.session_state.get("run_interactive_mode")
            and _pause_request_path()
            and _pause_request_path().exists()
        )
        if proc is not None:
            return in_pause or proc.poll() is not None
        return in_pause or True
    return bool(st.session_state.get("run_output_dir"))
