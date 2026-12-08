# cellvoyager_claude_mcp.py
#
# Minimal CellVoyager executor:
# - Custom MCP notebook tools (your own server, over stdio)
# - One long-lived Jupyter kernel
# - Direct .ipynb edits + execution
# - Streaming Claude logs written to a plain text file
#
# Install:
#   pip install claude-agent-sdk mcp jupyter_client nbformat ipykernel

from __future__ import annotations

import asyncio
import json
import os
import queue
import re
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from cellvoyager.llm import ModelSpec

import nbformat as nbf
from nbformat.v4 import (
    new_code_cell,
    new_markdown_cell,
    new_notebook,
    new_output,
)
from jupyter_client import KernelManager


# -----------------------------------------------------------------------------
# Small helpers
# -----------------------------------------------------------------------------

def strip_code_fences(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"^```python\s*", "", text.strip())
    text = re.sub(r"^```\s*", "", text.strip())
    text = re.sub(r"\s*```$", "", text.strip())
    return text.strip()


def now_str() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def default_max_turns(max_iterations: int) -> int:
    """Agent turn limit per analysis. Interactive prompts use about 10 turns per step
    (check_user_stop before each tool call, read_cell, pause), so allow 30 per step."""
    return max(60, 30 * int(max_iterations or 1))


# -----------------------------------------------------------------------------
# Control files shared with the GUI (all live in the run's output dir).
# JSON files are written atomically (<name>.tmp, then os.replace); readers treat
# missing, partial or legacy-format files as absent.
# -----------------------------------------------------------------------------

_PAUSE_REQUEST_FILE = ".cellvoyager_pause_request"      # agent: {"nb_path", "kind": step|forced|between}
_PAUSE_RESPONSE_FILE = ".cellvoyager_pause_response"    # GUI/terminal: feedback text
_EXECUTE_REQUEST_FILE = ".cellvoyager_execute_request"  # GUI: {"cell_index", "nb_path", "request_id"}
_EXECUTE_DONE_FILE = ".cellvoyager_execute_done"        # agent: {"request_id", "ok", "error"}
_STEP_COUNT_FILE = ".cellvoyager_step_count"
_AGENT_SUMMARY_FILE = ".cellvoyager_agent_summary"      # written only by the agent
_STOP_REQUEST_FILE = ".cellvoyager_stop_request"
_KILL_CELL_FILE = ".cellvoyager_kill_cell"              # GUI: {"cell_index", "nb_path", "requested_at"}
_RUNNING_CELL_FILE = ".cellvoyager_running_cell"        # agent: {"cell_index", "nb_path", "started_at"}

# Files that only make sense for a live notebook session; cleared when a session starts.
_SESSION_CONTROL_FILES = (_KILL_CELL_FILE, _EXECUTE_REQUEST_FILE, _EXECUTE_DONE_FILE, _RUNNING_CELL_FILE)

_POLL_SECONDS = 0.05        # pause loops
_KERNEL_POLL_SECONDS = 0.25  # how often a running cell checks the kill file and kernel liveness


def _write_json_atomic(path: Path, payload: Any) -> None:
    _write_text_atomic(path, json.dumps(payload))


def _write_text_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path) -> dict | None:
    """The file's JSON object, or None if it is missing, partial or not a JSON object."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _same_path(a: Any, b: Any) -> bool:
    try:
        return Path(str(a)).resolve() == Path(str(b)).resolve()
    except Exception:
        return False


# -----------------------------------------------------------------------------
# Notebook + kernel state (owned by the MCP server)
# -----------------------------------------------------------------------------

class NotebookSession:
    def __init__(self, notebook_path: str):
        self.path = Path(notebook_path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)

        # Kill/execute/running-cell files left over from an earlier session refer to a
        # kernel that no longer exists.
        for name in _SESSION_CONTROL_FILES:
            try:
                (self.path.parent / name).unlink(missing_ok=True)
            except OSError:
                pass

        if self.path.exists():
            self.nb = nbf.read(self.path, as_version=4)
        else:
            self.nb = new_notebook()

        self._start_kernel()
        self.save()

    def _start_kernel(self) -> None:
        self.km = KernelManager()
        self.km.start_kernel(cwd=str(self.path.parent))
        self.kc = self.km.client()
        self.kc.start_channels()
        self.kc.wait_for_ready(timeout=60)
        self.setup_executed = False

        # Make inline plots show up in notebook outputs and ensure cwd is correct.
        bootstrap = (
            "%matplotlib inline\n"
            "import warnings\n"
            "warnings.filterwarnings('ignore')\n"
            "import os\n"
            f"os.chdir(r'''{self.path.parent}''')\n"
        )
        self._execute_source(bootstrap)

    def shutdown(self) -> None:
        try:
            self.kc.stop_channels()
        except Exception:
            pass
        try:
            self.km.shutdown_kernel(now=True)
        except Exception:
            pass

    def restart_kernel(self) -> dict[str, Any] | None:
        """Restart the kernel and re-run the setup cell so `adata` is defined again.
        Returns the setup cell's execute_cell result, or None if there is no setup cell."""
        self.shutdown()
        self._start_kernel()
        return self.run_setup_cell()

    def setup_cell_index(self) -> int | None:
        """Index of the data-loading setup cell (cell 1 in CellVoyager notebooks), if any."""
        if len(self.nb.cells) > 1 and self.nb.cells[1].cell_type == "code":
            return 1
        return None

    def run_setup_cell(self) -> dict[str, Any] | None:
        idx = self.setup_cell_index()
        if idx is None:
            return None
        result = self.execute_cell(idx)
        self.setup_executed = True
        return result

    def reload_from_disk(self) -> None:
        """Pick up edits the user made to the notebook file (e.g. in the GUI while paused)."""
        try:
            if self.path.exists():
                self.nb = nbf.read(self.path, as_version=4)
        except Exception as e:
            sys.stderr.write(f"[CellVoyager] Could not reload {self.path}: {e}\n")

    def save(self) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            nbf.write(self.nb, f)

    def _normalize_insert_index(self, index: int | None) -> int:
        if index is None or index < 0 or index > len(self.nb.cells):
            return len(self.nb.cells)
        return index

    def _require_index(self, index: int) -> None:
        if index < 0 or index >= len(self.nb.cells):
            raise IndexError(f"Cell index {index} out of range (0..{len(self.nb.cells)-1})")

    def insert_cell(self, index: int | None, cell_type: str, source: str) -> dict[str, Any]:
        index = self._normalize_insert_index(index)

        if cell_type == "markdown":
            cell = new_markdown_cell(source)
        elif cell_type == "code":
            cell = new_code_cell(source)
        else:
            raise ValueError("cell_type must be 'markdown' or 'code'")

        self.nb.cells.insert(index, cell)
        self.save()
        return {
            "ok": True,
            "cell_index": index,
            "cell_type": cell_type,
            "num_cells": len(self.nb.cells),
        }

    def overwrite_cell_source(self, index: int, source: str) -> dict[str, Any]:
        self._require_index(index)
        self.nb.cells[index].source = source
        if self.nb.cells[index].cell_type == "code":
            self.nb.cells[index]["outputs"] = []
            self.nb.cells[index]["execution_count"] = None
        self.save()
        return {"ok": True, "cell_index": index}

    def delete_cell(self, index: int) -> dict[str, Any]:
        self._require_index(index)
        deleted_type = self.nb.cells[index].cell_type
        del self.nb.cells[index]
        self.save()
        return {
            "ok": True,
            "deleted_index": index,
            "deleted_type": deleted_type,
            "num_cells": len(self.nb.cells),
        }

    def read_notebook(self) -> dict[str, Any]:
        # Reload from disk to pick up user edits (e.g. from Jupyter UI during interactive pause)
        if self.path.exists():
            self.nb = nbf.read(self.path, as_version=4)
        cells = []
        for i, cell in enumerate(self.nb.cells):
            cells.append({
                "index": i,
                "cell_type": cell.cell_type,
                "source_preview": self._trim(cell.source, 600),
                "output_preview": self._cell_output_preview(cell, 1200),
            })
        return {
            "ok": True,
            "notebook_path": str(self.path),
            "num_cells": len(self.nb.cells),
            "cells": cells,
        }

    def read_cell(self, index: int) -> dict[str, Any]:
        self._require_index(index)
        cell = self.nb.cells[index]
        return {
            "ok": True,
            "cell_index": index,
            "cell_type": cell.cell_type,
            "source": cell.source,
            "output_preview": self._cell_output_preview(cell, 4000),
            "execution_count": cell.get("execution_count"),
        }

    def execute_cell(self, index: int) -> dict[str, Any]:
        self._require_index(index)
        cell = self.nb.cells[index]
        if cell.cell_type != "code":
            raise ValueError(f"Cell {index} is not a code cell")

        source = cell.source
        if isinstance(source, list):
            source = "\n".join(source)

        # A kill request left over from an earlier cell must not interrupt this one.
        kill_path = self.path.parent / _KILL_CELL_FILE
        try:
            kill_path.unlink(missing_ok=True)
        except OSError:
            pass

        # Signal to the GUI that this cell is executing
        running_path = self.path.parent / _RUNNING_CELL_FILE
        try:
            _write_json_atomic(running_path, {
                "cell_index": index,
                "nb_path": str(self.path),
                "started_at": time.time(),
            })
        except Exception:
            pass

        try:
            result = self._execute_source(source, cell_index=index)
        finally:
            # Clear the running signal
            try:
                running_path.unlink(missing_ok=True)
            except Exception:
                pass

        cell["outputs"] = result["outputs"]
        cell["execution_count"] = result["execution_count"]
        self.save()

        out = {
            "ok": result["ok"],
            "cell_index": index,
            "execution_count": result["execution_count"],
            "output_preview": result["preview"],
            "error": result.get("error"),
        }
        if result.get("kernel_died"):
            out["kernel_died"] = True
        return out

    def insert_execute_code_cell(self, index: int | None, source: str) -> dict[str, Any]:
        inserted = self.insert_cell(index=index, cell_type="code", source=source)
        return self.execute_cell(inserted["cell_index"])

    def _kill_requested(self, cell_index: int) -> bool:
        """True if the GUI asked to kill this cell (protocol: match nb_path and cell_index
        when present; a request without them is honored)."""
        kill_path = self.path.parent / _KILL_CELL_FILE
        try:
            raw = kill_path.read_text(encoding="utf-8")
        except OSError:
            return False
        try:
            data = json.loads(raw)
        except ValueError:
            data = None
        if not isinstance(data, dict):
            data = {}
        nb_path = data.get("nb_path")
        if nb_path is not None and not _same_path(nb_path, self.path):
            return False
        req_index = data.get("cell_index")
        if req_index is not None:
            try:
                if int(req_index) != int(cell_index):
                    return False
            except (TypeError, ValueError):
                return False
        return True

    def _dead_kernel_result(self, outputs: list[Any], execution_count: Any) -> dict[str, Any]:
        message = (
            "The kernel died while running this cell (it may have run out of memory). All "
            "variables are lost. Call restart_kernel (it re-runs the setup cell, so `adata` is "
            "loaded again), then re-run the cells this step depends on, using less memory if possible."
        )
        outputs = list(outputs) + [new_output(
            output_type="error",
            ename="DeadKernelError",
            evalue=message,
            traceback=[f"DeadKernelError: {message}"],
        )]
        return {
            "ok": False,
            "outputs": outputs,
            "execution_count": execution_count,
            "preview": self._outputs_preview(outputs, 4000),
            "error": message,
            "killed_by_user": False,
            "kernel_died": True,
        }

    def _execute_source(self, source: str, cell_index: int | None = None) -> dict[str, Any]:
        """Run source in the kernel and collect its outputs. For a notebook cell
        (cell_index given), honor GUI kill requests for that cell while it runs."""
        outputs = []
        execution_count = None
        error_text = None
        killed_by_user = False

        if not self.km.is_alive():
            return self._dead_kernel_result(outputs, execution_count)

        msg_id = self.kc.execute(source, allow_stdin=False, stop_on_error=False)
        kill_path = self.path.parent / _KILL_CELL_FILE
        next_kill_check = 0.0

        while True:
            # Check for a kill request on every iteration (rate-limited), whether or not the
            # kernel is producing output, so chatty cells can be killed too.
            if cell_index is not None and time.monotonic() >= next_kill_check:
                next_kill_check = time.monotonic() + _KERNEL_POLL_SECONDS
                if self._kill_requested(cell_index):
                    try:
                        kill_path.unlink(missing_ok=True)
                        self.km.interrupt_kernel()
                        killed_by_user = True
                    except Exception as e:
                        sys.stderr.write(f"[CellVoyager] Could not interrupt the kernel: {e}\n")
            try:
                msg = self.kc.get_iopub_msg(timeout=_KERNEL_POLL_SECONDS)
            except queue.Empty:
                # No idle message will ever come from a dead kernel (e.g. killed for using
                # too much memory), so don't wait for one.
                if not self.km.is_alive():
                    return self._dead_kernel_result(outputs, execution_count)
                continue
            if msg.get("parent_header", {}).get("msg_id") != msg_id:
                continue

            msg_type = msg["msg_type"]
            content = msg["content"]

            if msg_type == "status":
                if content.get("execution_state") == "idle":
                    break

            elif msg_type == "execute_input":
                execution_count = content.get("execution_count", execution_count)

            elif msg_type == "stream":
                outputs.append(new_output(
                    output_type="stream",
                    name=content["name"],
                    text=content["text"],
                ))

            elif msg_type == "display_data":
                outputs.append(new_output(
                    output_type="display_data",
                    data=content["data"],
                    metadata=content.get("metadata", {}),
                ))

            elif msg_type == "execute_result":
                execution_count = content.get("execution_count", execution_count)
                outputs.append(new_output(
                    output_type="execute_result",
                    data=content["data"],
                    metadata=content.get("metadata", {}),
                    execution_count=execution_count,
                ))

            elif msg_type == "error":
                outputs.append(new_output(
                    output_type="error",
                    ename=content["ename"],
                    evalue=content["evalue"],
                    traceback=content["traceback"],
                ))
                error_text = "\n".join(content["traceback"][-8:])

            elif msg_type == "clear_output":
                outputs = []

        preview = self._outputs_preview(outputs, 4000)
        ok = error_text is None and not killed_by_user

        if killed_by_user:
            error_text = "Cell execution was interrupted by user."

        return {
            "ok": ok,
            "outputs": outputs,
            "execution_count": execution_count,
            "preview": preview,
            "error": error_text,
            "killed_by_user": killed_by_user,
        }

    @staticmethod
    def _trim(text: str, limit: int) -> str:
        text = text or ""
        return text if len(text) <= limit else text[:limit] + "...[truncated]"

    def _cell_output_preview(self, cell: Any, limit: int) -> str:
        outputs = cell.get("outputs", []) if cell.cell_type == "code" else []
        return self._outputs_preview(outputs, limit)

    def _outputs_preview(self, outputs: list[Any], limit: int) -> str:
        parts = []

        for out in outputs:
            ot = out.get("output_type")

            if ot == "stream":
                parts.append(out.get("text", ""))

            elif ot in ("display_data", "execute_result"):
                data = out.get("data", {})
                if "text/plain" in data:
                    parts.append(str(data["text/plain"]))
                elif "image/png" in data:
                    parts.append("[image/png output]")
                elif "text/html" in data:
                    parts.append("[text/html output]")
                else:
                    parts.append("[rich output]")

            elif ot == "error":
                parts.append("\n".join(out.get("traceback", [])))

        joined = "\n".join(parts).strip()
        return self._trim(joined, limit)


class SessionRegistry:
    def __init__(self):
        self.current: NotebookSession | None = None

    def use_notebook(self, notebook_path: str) -> NotebookSession:
        notebook_path = str(Path(notebook_path).resolve())

        if self.current is not None:
            if str(self.current.path) == notebook_path:
                return self.current
            self.current.shutdown()

        self.current = NotebookSession(notebook_path)
        return self.current

    def require_current(self) -> NotebookSession:
        if self.current is None:
            raise RuntimeError("No active notebook. Call use_notebook first.")
        return self.current


REGISTRY = SessionRegistry()


# -----------------------------------------------------------------------------
# Pause / execute-request handling shared by the MCP tools (GUI <-> agent protocol)
# -----------------------------------------------------------------------------

_FEEDBACK_CELL_MARKER = "## 📝 Your feedback"

_FORCED_PAUSE_MESSAGE = (
    "The user paused and has resumed. Incorporate user_feedback, then re-issue this call if it "
    "is still needed. Do not call pause_for_user_review for this pause."
)


def _extract_agent_summary(nb: Any) -> str:
    """Use an LLM to produce a 2-bullet summary of what the agent has done so far."""
    md_parts = []
    for cell in nb.cells:
        if cell.cell_type != "markdown":
            continue
        src = cell.source
        text = "\n".join(src) if isinstance(src, list) else (src or "")
        text = text.strip()
        if text and not text.startswith(_FEEDBACK_CELL_MARKER):
            md_parts.append(text)
    if not md_parts:
        return "No steps completed yet."
    context = "\n\n".join(md_parts[-6:])[:4000]
    prompt = (
        "Below are markdown cells from a single-cell transcriptomics analysis notebook. "
        "Summarize what the analysis has done so far in exactly 2 short bullet points. "
        "Just return the 2 bullet points, nothing else.\n\n" + context
    )
    utility_model = os.environ.get("CELLVOYAGER_UTILITY_MODEL")
    if utility_model:
        try:
            from cellvoyager.llm import get_client

            llm = get_client(utility_model, base_url=os.environ.get("CELLVOYAGER_UTILITY_BASE_URL") or None)
            summary = llm.complete(prompt)
            if summary:
                return summary
        except Exception as e:
            print(f"[cellvoyager] progress summary failed: {e}", file=sys.stderr)
    return "No steps completed yet."


_summary_generation = [0]


def _refresh_agent_summary(output_dir: Path, nb: Any) -> None:
    """Clear the agent summary at the start of a pause and write a new one in the
    background (one summary LLM call per pause)."""
    path = output_dir / _AGENT_SUMMARY_FILE
    path.unlink(missing_ok=True)
    _summary_generation[0] += 1
    generation = _summary_generation[0]

    def _write_summary() -> None:
        try:
            text = _extract_agent_summary(nb)
            if generation == _summary_generation[0]:  # a newer pause owns the file now
                _write_text_atomic(path, text)
        except Exception:
            pass

    threading.Thread(target=_write_summary, daemon=True).start()


def _unlink_request(path: Path, request_id: Any) -> None:
    """Delete an execute request unless the GUI has already replaced it with a new one."""
    current = _read_json(path)
    if current is None or current.get("request_id") == request_id:
        path.unlink(missing_ok=True)


def _handle_execute_request(output_dir: Path, session: "NotebookSession | None") -> None:
    """Run a GUI "Run Code Cell" request while paused (protocol item 3): only for this
    session's notebook; write .cellvoyager_execute_done, then delete the request."""
    req_path = output_dir / _EXECUTE_REQUEST_FILE
    if not req_path.exists():
        return
    req = _read_json(req_path)
    if req is None:
        # Not JSON yet (being written) or a legacy/garbage file: drop it once it's clearly stale.
        try:
            if time.time() - req_path.stat().st_mtime > 2:
                req_path.unlink(missing_ok=True)
        except OSError:
            pass
        return
    request_id = req.get("request_id")
    nb_path = req.get("nb_path")
    if session is None or nb_path is None or not _same_path(nb_path, session.path):
        _unlink_request(req_path, request_id)  # stale: meant for another notebook
        return

    ok, error = False, None
    try:
        idx = int(req.get("cell_index", -1))
        session.reload_from_disk()  # run the user's latest edits
        if not 0 <= idx < len(session.nb.cells):
            error = f"Cell index {idx} is out of range (0..{len(session.nb.cells) - 1})"
        elif session.nb.cells[idx].cell_type != "code":
            error = f"Cell {idx} is not a code cell"
        else:
            result = session.execute_cell(idx)
            ok, error = bool(result.get("ok")), result.get("error")
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        sys.stderr.write(f"[CellVoyager] Execute request failed: {error}\n")
    try:
        _write_json_atomic(output_dir / _EXECUTE_DONE_FILE, {"request_id": request_id, "ok": ok, "error": error})
    except OSError as e:
        sys.stderr.write(f"[CellVoyager] Could not write {_EXECUTE_DONE_FILE}: {e}\n")
    _unlink_request(req_path, request_id)


def _discard_execute_request(output_dir: Path, reason: str) -> None:
    """Answer an execute request that can't run (no kernel) so the GUI doesn't wait for it."""
    req_path = output_dir / _EXECUTE_REQUEST_FILE
    if not req_path.exists():
        return
    req = _read_json(req_path) or {}
    try:
        _write_json_atomic(
            output_dir / _EXECUTE_DONE_FILE,
            {"request_id": req.get("request_id"), "ok": False, "error": reason},
        )
    except OSError:
        pass
    req_path.unlink(missing_ok=True)


def _wait_for_pause_response(output_dir: Path, session: "NotebookSession", kind: str, gui_mode: bool) -> str:
    """Write the pause request and block until the user answers. Returns the feedback
    ("__STOP__" in terminal mode when a stop file appears)."""
    request_path = output_dir / _PAUSE_REQUEST_FILE
    response_path = output_dir / _PAUSE_RESPONSE_FILE
    stop_path = output_dir / _STOP_REQUEST_FILE

    if kind != "forced":
        # A forced pause keeps an answer the GUI already wrote; a new step pause must not
        # be ended by a stale one.
        response_path.unlink(missing_ok=True)
    if gui_mode:
        _refresh_agent_summary(output_dir, session.nb)
    _write_json_atomic(request_path, {"nb_path": str(session.path), "kind": kind})

    while True:
        # User requested stop (cooperative): return immediately so agent exits cleanly
        if not gui_mode and stop_path.exists():
            request_path.unlink(missing_ok=True)
            session.reload_from_disk()
            return "__STOP__"
        # GUI mode: process execute requests (run a cell, save, continue waiting)
        if gui_mode:
            _handle_execute_request(output_dir, session)
        if response_path.exists():
            try:
                feedback = response_path.read_text(encoding="utf-8").strip()
            except OSError:
                time.sleep(_POLL_SECONDS)
                continue
            response_path.unlink(missing_ok=True)
            request_path.unlink(missing_ok=True)
            if gui_mode:
                stop_path.unlink(missing_ok=True)  # Clear so agent doesn't pause again
            # Reload the notebook from disk so the agent sees the user's edits
            session.reload_from_disk()
            return feedback
        time.sleep(_POLL_SECONDS)


def _forced_pause_if_requested(output_dir: Path, session: "NotebookSession | None", gui_mode: bool) -> tuple[bool, str]:
    """Server-side pause gate: honor GUI Stop even if the agent misses check_user_stop.
    Returns (paused, user_feedback)."""
    if not gui_mode or session is None:
        return False, ""
    if not ((output_dir / _STOP_REQUEST_FILE).exists() or (output_dir / _PAUSE_REQUEST_FILE).exists()):
        return False, ""
    return True, _wait_for_pause_response(output_dir, session, "forced", gui_mode)


# -----------------------------------------------------------------------------
# MCP server
# -----------------------------------------------------------------------------

def run_mcp_server() -> None:
    try:
        from mcp.server.mcpserver import MCPServer  # mcp >= 2 (FastMCP was renamed)
    except ImportError:
        from mcp.server.fastmcp import FastMCP as MCPServer  # mcp 1.x

    mcp = MCPServer("jupyter")

    gui_mode = os.environ.get("CELLVOYAGER_GUI_INTERACTIVE") == "1"
    output_dir = Path(os.environ.get("CELLVOYAGER_INTERACTIVE_OUTPUT_DIR", "."))
    request_path = output_dir / _PAUSE_REQUEST_FILE
    stop_request_path = output_dir / _STOP_REQUEST_FILE

    # Feedback from a forced (Stop) pause that a tool already returned. A
    # pause_for_user_review right after it returns this instead of pausing a second time;
    # any tool that performs an action clears it.
    state: dict[str, Any] = {"forced_feedback": None}

    def _forced_pause(session: NotebookSession | None) -> tuple[bool, str]:
        paused, feedback = _forced_pause_if_requested(output_dir, session, gui_mode)
        if paused:
            state["forced_feedback"] = feedback
        return paused, feedback

    def _not_performed(user_feedback: str) -> dict[str, Any]:
        return {
            "ok": False,
            "not_performed": True,
            "resumed_after_pause": True,
            "user_feedback": user_feedback,
            "message": _FORCED_PAUSE_MESSAGE,
        }

    def _performed() -> None:
        state["forced_feedback"] = None

    @mcp.tool()
    def use_notebook(notebook_path: str) -> dict[str, Any]:
        session = REGISTRY.use_notebook(notebook_path)
        out: dict[str, Any] = {"ok": True, "notebook_path": str(session.path)}
        # Auto-execute setup cell exactly once per kernel session so adata is loaded once.
        if not session.setup_executed:
            setup = session.run_setup_cell()
            if setup is not None:
                out["setup_ok"] = setup["ok"]
                if not setup["ok"]:
                    out["setup_error"] = setup.get("error")
        # Insert initial analysis plan only after setup has finished executing.
        if session.setup_executed and not bool(session.nb.metadata.get("cellvoyager_plan_inserted", False)):
            plan = session.nb.metadata.get("cellvoyager_initial_plan")
            if isinstance(plan, list) and plan:
                plan_md = "# Analysis Plan\n\n" + "\n".join(
                    f"{i+1}. {step}" for i, step in enumerate(plan)
                )
                session.insert_cell(index=2, cell_type="markdown", source=plan_md)
            session.nb.metadata["cellvoyager_plan_inserted"] = True
            session.save()
        _performed()
        # Honor a Stop only now: the notebook is ready (adata loaded, plan inserted).
        paused, user_feedback = _forced_pause(session)
        if paused:
            out.update(
                resumed_after_pause=True,
                user_feedback=user_feedback,
                message="The notebook is ready (setup ran). The user paused and has resumed. "
                "Incorporate user_feedback. Do not call pause_for_user_review for this pause.",
            )
        out["num_cells"] = len(session.nb.cells)
        return out

    @mcp.tool()
    def read_notebook() -> dict[str, Any]:
        session = REGISTRY.require_current()
        paused, user_feedback = _forced_pause(session)
        out = session.read_notebook()
        if paused:
            out.update(resumed_after_pause=True, user_feedback=user_feedback)
        return out

    @mcp.tool()
    def read_cell(index: int) -> dict[str, Any]:
        session = REGISTRY.require_current()
        paused, user_feedback = _forced_pause(session)
        out = session.read_cell(index)
        if paused:
            out.update(resumed_after_pause=True, user_feedback=user_feedback)
        return out

    @mcp.tool()
    def insert_cell(index: int | None, cell_type: str, source: str) -> dict[str, Any]:
        # In GUI interactive mode, always append to preserve user-inserted cell positions
        if gui_mode:
            index = None
        session = REGISTRY.require_current()
        paused, user_feedback = _forced_pause(session)
        if paused:
            return _not_performed(user_feedback)
        _performed()
        return session.insert_cell(index=index, cell_type=cell_type, source=source)

    @mcp.tool()
    def overwrite_cell_source(index: int, source: str) -> dict[str, Any]:
        session = REGISTRY.require_current()
        paused, user_feedback = _forced_pause(session)
        if paused:
            return _not_performed(user_feedback)
        _performed()
        return session.overwrite_cell_source(index=index, source=source)

    @mcp.tool()
    def delete_cell(index: int) -> dict[str, Any]:
        session = REGISTRY.require_current()
        paused, user_feedback = _forced_pause(session)
        if paused:
            return _not_performed(user_feedback)
        _performed()
        return session.delete_cell(index=index)

    @mcp.tool()
    def execute_cell(index: int) -> dict[str, Any]:
        session = REGISTRY.require_current()
        paused, user_feedback = _forced_pause(session)
        if paused:
            return _not_performed(user_feedback)
        _performed()
        return session.execute_cell(index=index)

    @mcp.tool()
    def insert_execute_code_cell(index: int | None, source: str) -> dict[str, Any]:
        if gui_mode:
            index = None
        session = REGISTRY.require_current()
        paused, user_feedback = _forced_pause(session)
        if paused:
            return _not_performed(user_feedback)
        _performed()
        return session.insert_execute_code_cell(index=index, source=source)

    @mcp.tool()
    def restart_kernel() -> dict[str, Any]:
        """Restart the kernel (e.g. after it died). Re-runs the setup cell so `adata` is loaded
        again; every other variable is lost."""
        session = REGISTRY.require_current()
        paused, user_feedback = _forced_pause(session)
        if paused:
            out = _not_performed(user_feedback)
            out["notebook_path"] = str(session.path)
            return out
        _performed()
        setup = session.restart_kernel()
        out: dict[str, Any] = {"ok": True, "notebook_path": str(session.path)}
        if setup is None:
            out["message"] = "Kernel restarted. No setup cell found; every variable is gone."
        else:
            out["setup_ok"] = setup["ok"]
            if not setup["ok"]:
                out["setup_error"] = setup.get("error")
            out["message"] = (
                "Kernel restarted and the setup cell (cell 1) was re-run, so `adata` is loaded "
                "again. Every other variable is gone: re-run the cells your next step depends on."
            )
        return out

    if os.environ.get("CELLVOYAGER_INTERACTIVE_MODE") == "1":
        step_count_path = output_dir / _STEP_COUNT_FILE
        _INTERVENE_EVERY = max(1, int(os.environ.get("CELLVOYAGER_INTERVENE_EVERY", "1")))

        @mcp.tool()
        def check_user_stop() -> dict[str, Any]:
            """Check if the user has requested to stop or pause. Call before each new step and before tool calls.
            If stop_requested is True, do not add any more steps; exit immediately.
            If pause_requested is True (GUI Stop button), call pause_for_user_review immediately."""
            stop_exists = stop_request_path.exists()
            # In GUI mode, STOP file means pause (not exit); agent should call pause_for_user_review
            if gui_mode and stop_exists:
                return {"stop_requested": False, "pause_requested": True}
            return {"stop_requested": stop_exists, "pause_requested": False}

        @mcp.tool()
        def pause_for_user_review() -> dict[str, Any]:
            """Pause so the user can edit the notebook and/or add feedback.
            In terminal mode: the user answers in the terminal. In GUI mode: uses the GUI feedback box only."""
            session = REGISTRY.current
            if not session:
                return {"ready": True, "user_feedback": ""}

            # A tool call just paused for a Stop and returned the feedback: don't pause twice.
            if state["forced_feedback"] is not None and not (gui_mode and stop_request_path.exists()):
                feedback = state["forced_feedback"]
                state["forced_feedback"] = None
                return {
                    "ready": True,
                    "user_feedback": feedback,
                    "already_reviewed": True,
                    "message": "The user already reviewed the notebook in the pause a tool call just "
                    "returned; this is that same feedback. Continue without pausing again.",
                }

            # In GUI mode, a pause can be requested either by explicit pause file or by STOP.
            forced = gui_mode and (stop_request_path.exists() or request_path.exists())
            if not forced:
                # Step counting: skip pause if not at an "intervene" step
                step_count = 0
                try:
                    if step_count_path.exists():
                        step_count = int(step_count_path.read_text(encoding="utf-8").strip() or "0")
                except (ValueError, OSError):
                    pass
                step_count += 1
                step_count_path.write_text(str(step_count), encoding="utf-8")

                if step_count % _INTERVENE_EVERY != 0:
                    return {"ready": True, "user_feedback": ""}

            state["forced_feedback"] = None
            feedback = _wait_for_pause_response(output_dir, session, "forced" if forced else "step", gui_mode)
            return {"ready": True, "user_feedback": feedback}

    mcp.run(transport="stdio")


# -----------------------------------------------------------------------------
# Interactive mode: file-based handoff (main process has terminal, MCP runs in subprocess)
# -----------------------------------------------------------------------------

def _read_terminal_line(prompt: str = "> ") -> str:
    """Read one line from the controlling terminal (stdin may be a pipe)."""
    if Path("/dev/tty").exists():
        try:
            with open("/dev/tty", "r") as tty:
                print(prompt, end="", flush=True)
                return tty.readline().rstrip("\n")
        except OSError:
            pass
    return input(prompt)


class _InteractiveWatcher:
    """Background thread that watches for pause requests and prompts user at terminal."""

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.request_path = self.output_dir / _PAUSE_REQUEST_FILE
        self.response_path = self.output_dir / _PAUSE_RESPONSE_FILE
        self._stop = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._watch_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop = True
        if self._thread:
            self._thread.join(timeout=2)

    def _watch_loop(self) -> None:
        while not self._stop:
            if self.request_path.exists():
                req = _read_json(self.request_path)
                if req is not None:
                    nb_path = str(req.get("nb_path") or "(unknown)")
                else:  # legacy format: just the notebook path
                    try:
                        nb_path = self.request_path.read_text(encoding="utf-8").strip()
                    except Exception:
                        nb_path = "(unknown)"
                self.request_path.unlink(missing_ok=True)
                try:
                    print("\n=== PAUSE: Agent is waiting for your feedback ===", flush=True)
                    print(f"Notebook: {nb_path}", flush=True)
                    print("You can edit the notebook directly before continuing.", flush=True)
                    print("Enter feedback below (or press Enter to continue without feedback):", flush=True)
                    feedback = _read_terminal_line("> ").strip()
                except Exception as e:
                    feedback = f"(error reading input: {e})"
                self.response_path.write_text(feedback, encoding="utf-8")
            time.sleep(0.2)


def _start_interactive_watcher(output_dir: Path) -> "_InteractiveWatcher":
    watcher = _InteractiveWatcher(output_dir)
    watcher.start()
    return watcher


# -----------------------------------------------------------------------------
# Simple file logger
# -----------------------------------------------------------------------------

class FileLogger:
    def __init__(self, log_path: str):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, tag: str, text: str) -> None:
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(f"[{now_str()}] [{tag}] {text}\n")

    def log_json(self, tag: str, payload: Any) -> None:
        self.log(tag, json.dumps(payload, ensure_ascii=False))


# -----------------------------------------------------------------------------
# Claude runner
# -----------------------------------------------------------------------------

# Prompt context limits (characters).
_CONTEXT_LIMIT = 6000
_GUIDELINES_LIMIT = 20000

_FORCED_PAUSE_RULE = (
    "- If any notebook tool result has resumed_after_pause: true, the user clicked Stop and that tool "
    "already paused for their review: do NOT call pause_for_user_review for that pause. Treat its "
    "user_feedback exactly like feedback from pause_for_user_review (including \"__STOP__\" and "
    "\"__FINISH__\") and call read_notebook to see any edits. If the result also has not_performed: "
    "true, that call was NOT carried out; re-issue it only if it is still needed."
)

class CellVoyagerClaudeRunner:
    """
    Minimal executor.

    Expected analysis dict:
        {
            "hypothesis": "...",
            "analysis_plan": ["step 1", "step 2", ...],
            "first_step_code": "..."
        }
    """

    def __init__(
        self,
        output_dir: str,
        h5ad_path: str,
        log_file: str,
        anthropic_api_key: str | None = None,
        adata_summary: str = "",
        paper_summary: str = "",
        coding_guidelines: str = "",
        max_turns: int | None = None,
        max_iterations: int = 8,
        analysis_name: str = "cellvoyager",
        interactive_mode: bool = False,
        intervene_every: int = 1,
        execution_model: "str | ModelSpec | None" = None,
        execution_base_url: str | None = None,
        utility_model: "str | ModelSpec | None" = None,
    ):
        """
        Args:
            execution_model: Model spec for the agent: anthropic/<model> (Claude API or an
                Anthropic-compatible server), bedrock/<Claude model ID>, or ollama/<model>.
                Defaults to DEFAULT_MODEL.
            execution_base_url: Optional endpoint override for execution_model.
            utility_model: Model for the short progress summaries shown in the GUI.
                Defaults to execution_model.
            anthropic_api_key: Optional explicit key; otherwise the environment is used.
            max_turns: Agent turn limit per analysis. Defaults to default_max_turns(max_iterations);
                interactive runs use about 10 turns per step.
        """
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.h5ad_path = str(Path(h5ad_path).resolve())
        self.logger = FileLogger(log_file)
        self.adata_summary = adata_summary
        self.paper_summary = paper_summary
        self.coding_guidelines = coding_guidelines
        self.max_iterations = max_iterations
        self.max_turns_explicit = bool(max_turns)
        self.max_turns = int(max_turns) if max_turns else default_max_turns(max_iterations)
        self.last_run_error: str | None = None
        self.analysis_name = analysis_name
        self.interactive_mode = interactive_mode
        self.intervene_every = max(1, int(intervene_every))

        from cellvoyager.llm import DEFAULT_MODEL, parse_model_spec
        from cellvoyager.llm.claude_code import claude_code_settings

        self.execution_spec = parse_model_spec(execution_model or DEFAULT_MODEL, execution_base_url)
        self.utility_spec = parse_model_spec(utility_model) if utility_model else self.execution_spec
        # Raises LLMConfigError early if the spec can't drive the agent (e.g. an OpenAI-only model).
        self._agent_env, self.execution_model = claude_code_settings(self.execution_spec, anthropic_api_key)

    def _server_command(self) -> list[str]:
        return [sys.executable, str(Path(__file__).resolve()), "mcp-server"]

    def _mcp_env(self, interactive: bool, gui: bool) -> dict[str, str]:
        env = {
            "CELLVOYAGER_UTILITY_MODEL": self.utility_spec.id,
            "CELLVOYAGER_UTILITY_BASE_URL": self.utility_spec.base_url or "",
        }
        if interactive:
            env["CELLVOYAGER_INTERACTIVE_MODE"] = "1"
            env["CELLVOYAGER_INTERACTIVE_OUTPUT_DIR"] = str(self.output_dir)
            env["CELLVOYAGER_INTERVENE_EVERY"] = str(self.intervene_every)
            if gui:
                env["CELLVOYAGER_GUI_INTERACTIVE"] = "1"
        return env

    def _mcp_config(self, interactive: bool, gui: bool) -> dict[str, Any]:
        command = self._server_command()
        return {"command": command[0], "args": command[1:], "env": self._mcp_env(interactive, gui)}

    @staticmethod
    def _allowed_tools(interactive: bool) -> list[str]:
        tools = [
            "mcp__jupyter__use_notebook",
            "mcp__jupyter__read_notebook",
            "mcp__jupyter__read_cell",
            "mcp__jupyter__insert_cell",
            "mcp__jupyter__overwrite_cell_source",
            "mcp__jupyter__delete_cell",
            "mcp__jupyter__execute_cell",
            "mcp__jupyter__insert_execute_code_cell",
            "mcp__jupyter__restart_kernel",
            "mcp__jupyter__check_user_stop",
        ]
        if interactive:
            tools.append("mcp__jupyter__pause_for_user_review")
        return tools

    def _agent_options(self, mcp_config: dict, allowed_tools: list[str], max_turns: int | None = None):
        from claude_agent_sdk import ClaudeAgentOptions

        # Don't let the user's own Claude Code settings (env overrides, hooks, plugins) change
        # which endpoint or model the agent uses. Opt in with e.g.
        # CELLVOYAGER_CLAUDE_SETTING_SOURCES=user,project
        sources = os.environ.get("CELLVOYAGER_CLAUDE_SETTING_SOURCES", "")
        return ClaudeAgentOptions(
            mcp_servers={"jupyter": mcp_config},
            cwd=str(self.output_dir),
            permission_mode="bypassPermissions",
            allowed_tools=allowed_tools,
            include_partial_messages=True,
            max_turns=max_turns or self.max_turns,
            model=self.execution_model,
            env=self._agent_env,
            setting_sources=[s.strip() for s in sources.split(",") if s.strip()],
        )

    def _write_initial_notebook(self, analysis: dict[str, Any], analysis_idx: int) -> Path:
        nb = new_notebook()

        hypothesis = analysis.get("hypothesis", "No hypothesis provided")
        plan = analysis.get("analysis_plan", [])

        nb.cells.append(new_markdown_cell(f"# Analysis\n\n**Hypothesis**: {hypothesis}"))

        setup_code = f"""import scanpy as sc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("Loading data...")
adata = sc.read_h5ad(r'''{self.h5ad_path}''')
print(f"Loaded: {{adata.n_obs}} cells x {{adata.n_vars}} genes")
"""
        nb.cells.append(new_code_cell(setup_code))
        # Defer rendering the plan cell until setup finishes so the UI order is clear.
        nb.metadata["cellvoyager_initial_plan"] = plan
        nb.metadata["cellvoyager_plan_inserted"] = False

        notebook_path = self.output_dir / f"{self.analysis_name}_analysis_{analysis_idx + 1}.ipynb"
        with open(notebook_path, "w", encoding="utf-8") as f:
            nbf.write(nb, f)

        return notebook_path

    def _build_prompt(self, analysis: dict[str, Any], notebook_path: Path) -> str:
        hypothesis = analysis.get("hypothesis", "No hypothesis provided")
        plan = analysis.get("analysis_plan", [])
        first_step_code = strip_code_fences(analysis.get("first_step_code", ""))

        plan_text = "\n".join(f"{i+1}. {step}" for i, step in enumerate(plan))

        interactive_block = ""
        if self.interactive_mode:
            gui_mode = os.environ.get("CELLVOYAGER_GUI_INTERACTIVE") == "1"
            if gui_mode:
                interactive_block = f"""
INTERACTIVE MODE (GUI): The user gives feedback via the GUI. The user can also edit the notebook in the GUI.
- Before each new step AND before every tool call, call check_user_stop. If stop_requested: true, do NOT add any more steps; stop immediately. If pause_requested: true, call pause_for_user_review immediately (do nothing else first).
{_FORCED_PAUSE_RULE}
- After EVERY interpretation cell (including after step 1), you MUST call pause_for_user_review.
- If user_feedback (from pause_for_user_review or a resumed_after_pause tool result) is exactly "__STOP__", the user stopped the analysis. Do NOT add any more steps; stop immediately.
- If user_feedback (from pause_for_user_review or a resumed_after_pause tool result) is exactly "__FINISH__", the user has requested to finish early. Do NOT add any more code or analysis cells. Instead, add exactly one final markdown cell that concisely summarizes the key findings, visualizations, and conclusions from all analyses completed in the notebook so far, then stop immediately. Do not continue to the next analysis.
- The tool blocks. The user edits the notebook and/or types feedback in the GUI, then clicks Continue.
- When it returns, the tool provides user_feedback. You also get the updated notebook state (read_notebook to see changes).
- CRITICAL: Preserve all existing cells. The insert_cell tool in GUI mode ONLY appends — never pass a numeric index. Your new cells will always go at the end. This preserves user-inserted cells in their positions.
- Do NOT use delete_cell. Do NOT use overwrite_cell_source except to fix a code cell that YOU added and that failed to run — never overwrite cells the user may have added.
- Incorporate user_feedback and any user edits into your next steps.
- Do NOT add interpretation cells that merely summarize or repeat user-added code. User-added cells stay as-is; proceed with your next analysis step.
- Proceed with the next step only after pause_for_user_review returns.

"""
            else:
                interactive_block = """
INTERACTIVE MODE (TERMINAL): The user provides feedback directly in the terminal. The user can also edit the notebook between steps.
- Before each new step AND before every tool call, call check_user_stop. If stop_requested: true, do NOT add any more steps; stop immediately. If pause_requested: true, call pause_for_user_review immediately.
- After EVERY interpretation cell (including after step 1), you MUST call pause_for_user_review.
- If pause_for_user_review returns user_feedback exactly "__STOP__", the user stopped the analysis. Do NOT add any more steps; stop immediately.
- If pause_for_user_review returns user_feedback exactly "__FINISH__", the user has requested to finish early. Do NOT add any more code or analysis cells. Instead, add exactly one final markdown cell that concisely summarizes the key findings, visualizations, and conclusions from all analyses completed in the notebook so far, then stop immediately. Do not continue to the next analysis.
- The tool blocks until the user enters feedback in the terminal. The user can also edit the notebook directly while paused. They press Enter to continue (with or without typed feedback).
- When it returns, the tool provides user_feedback from the terminal. After resuming, call read_notebook to pick up any edits the user made to the notebook.
- CRITICAL: Preserve all existing cells. Use insert_cell with index=None (append) so your new cells go at the end. Do NOT use delete_cell. Do NOT use overwrite_cell_source except to fix a code cell that YOU added and that failed to run.
- Incorporate user_feedback and any user edits into your next steps. Proceed with the next step only after pause_for_user_review returns.

"""

        return f"""
You are executing a single-cell transcriptomics analysis in a LIVE notebook.

You have custom notebook tools. Use them directly.
{interactive_block}

Required workflow:
1. Call use_notebook with notebook_path="{notebook_path}" — this automatically runs the setup cell (loads AnnData ONCE per kernel session). Do NOT add or run step 1 until use_notebook returns successfully.
2. Add the step 1 markdown summary cell and step 1 code cell (append to end), execute that new code cell, inspect with read_cell, then add a markdown interpretation cell (output summary + whether changing next steps + why).
   - IMPORTANT: AnnData is already loaded in memory as `adata` by setup. Reuse that in step 1 and all later steps. Do NOT call sc.read_h5ad again.
3. For every remaining step in the analysis plan:
   - add a markdown summary cell in this format:
     ## Step N summary - Short summary in header
     
     A more detailed 1-2 sentences explaining the motivation behind this step.
     (Use the word "summary" in the header, e.g. "## Step 2 summary - Load and QC data")
   - add a code cell implementing that step
   - execute it
   - inspect outputs with read_cell
   - if it fails, fix that same code cell with overwrite_cell_source and re-run
   - you may try at most 3 fixes for the same step
   - if still failing after 3 fixes, abandon that step and move to a different useful step
   - after every successful code execution, add a markdown interpretation cell (header like "## Step N — Interpretation: ...") that:
     (a) interprets the output (figures and printed text): what do the results show?
     (b) states whether you are changing the next steps or keeping the original plan
     (c) explains why: if changing, why the results justify a different approach; if keeping, why the current plan still holds
4. If the results suggest a better next step, update the plan in notebook markdown and continue.
5. End with a final markdown cell headed "## Final summary of findings" that summarizes the findings.

CRITICAL — Step limit: You MUST complete the analysis in at most {self.max_iterations} interpretation steps (each step = one code cell + one interpretation markdown). Do NOT exceed this limit. Once you have reached step {self.max_iterations}, write your final summary and stop. Prioritize the most important steps if the plan is long.

Critical behavior:
- Actually execute code. Do not just describe what you would do.
- Use read_cell after running code so you can interpret outputs.
- After each code cell execution, add an interpretation markdown cell covering: what the output shows, whether you are adjusting your next steps, and why.
- Keep the notebook clean and readable.
- Do not use hidden scratchpads; put summaries/interpretations in markdown cells.
- Never re-load the dataset after setup; always reuse the existing `adata` object.

Notebook already contains:
- cell 0: hypothesis markdown
- cell 1: setup code
- initial analysis plan is inserted automatically only after setup finishes
- Step 1 cells do not exist yet; create them only after setup has finished.

Hypothesis:
{hypothesis}

Analysis plan:
{plan_text}

First step code template (insert this as your step 1 code, adapted to reuse existing `adata`):
```python
{first_step_code}
```

Context:
adata summary: {self.adata_summary[:_CONTEXT_LIMIT]}

user context (dataset summary / past analyses / focus directions / biological background): {self.paper_summary[:_CONTEXT_LIMIT]}

coding guidelines: {self.coding_guidelines[:_GUIDELINES_LIMIT]}
""".strip()

    def _log_stream_item(self, item: Any) -> None:
        """ Logs:
        - partial streamed text
        - tool starts
        - final assistant text
        - final result/error
        """
        event = getattr(item, "event", None)
        # Streaming event path
        if isinstance(event, dict):
            ev_type = event.get("type")

            if ev_type == "content_block_start":
                block = event.get("content_block", {})
                if block.get("type") == "tool_use":
                    self.logger.log_json("tool_start", {
                        "name": block.get("name"),
                        "input": block.get("input"),
                    })

            elif ev_type == "content_block_delta":
                delta = event.get("delta", {})
                if delta.get("type") == "text_delta":
                    text = delta.get("text", "")
                    if text:
                        # Shown live; the complete text is logged once as assistant_text.
                        print(text, end="", flush=True)
                elif delta.get("type") == "input_json_delta":
                    pass  # Partial tool input; full block logged via assistant_tool_block

            elif ev_type == "message_delta":
                self.logger.log_json("message_delta", event)

            elif ev_type == "message_stop":
                self.logger.log("message_stop", "done")

            return

        # Non-streaming / final message path
        content = getattr(item, "content", None)
        if content:
            for block in content:
                text = getattr(block, "text", None)
                if text:
                    self.logger.log("assistant_text", text)

                name = getattr(block, "name", None)
                tool_input = getattr(block, "input", None)
                if name:
                    self.logger.log_json("assistant_tool_block", {
                        "name": name,
                        "input": tool_input,
                    })

        result = getattr(item, "result", None)
        if result:
            self.logger.log("result", str(result))

        is_error = getattr(item, "is_error", None)
        if is_error:
            self.logger.log("error", "Agent returned an error flag")

    def _build_resume_prompt(self, notebook_path: Path, user_feedback: str | None = None,
                             extend: bool = False, gui: bool | None = None) -> str:
        """Prompt for resume mode: execute all code cells to restore kernel state, then pause (or extend)."""
        if gui is None:
            gui = os.environ.get("CELLVOYAGER_GUI_INTERACTIVE") == "1"
        forced_pause_rule = f"\n{_FORCED_PAUSE_RULE}" if gui else ""
        if extend:
            feedback_line = f"\n\nUser feedback:\n{user_feedback}" if user_feedback else ""
            return f"""
You are EXTENDING a completed single-cell analysis with additional steps. The notebook already exists.

Your tasks:
1. Call use_notebook with notebook_path="{notebook_path}" — this runs the setup cell (loads AnnData)
2. Before EVERY tool call, call check_user_stop. If pause_requested: true, call pause_for_user_review immediately.{forced_pause_rule}
3. Execute EVERY existing code cell in order to restore kernel state (skip markdown cells)
4. After restoring kernel state, ACTIVELY ADD NEW analysis steps — the user has asked you to extend this analysis further.
5. Add meaningful new analyses, visualizations, or investigations that build on the existing work.
6. After EVERY interpretation cell you add, call pause_for_user_review to let the user review and give feedback.
7. If user_feedback is exactly "__STOP__", stop immediately.
8. If user_feedback is exactly "__FINISH__", add one final summary markdown cell then stop.

CRITICAL — Step limit: Add at most {self.max_iterations} NEW interpretation steps (each step = one code cell + one interpretation markdown). Once you reach {self.max_iterations} new steps, add a final markdown cell headed "## Final summary of findings" and stop.

CRITICAL: You must add new cells and new analyses. Only append (insert_cell with index=None). Do NOT delete or overwrite existing cells. Do NOT call sc.read_h5ad again (adata is already loaded).{feedback_line}
""".strip()
        feedback_section = (
            f"\n\nThe user has provided the following feedback to guide your continuation:\n{user_feedback}"
            if user_feedback else ""
        )
        if gui:
            phase2_header = "INTERACTIVE MODE (GUI): The user gives feedback via the GUI. The user can also edit the notebook in the GUI."
            phase2_wait = "- The tool blocks. The user edits the notebook and/or types feedback in the GUI, then clicks Continue."
        else:
            phase2_header = "INTERACTIVE MODE (TERMINAL): The user provides feedback directly in the terminal. The user can also edit the notebook between steps."
            phase2_wait = "- The tool blocks until the user enters feedback in the terminal (they press Enter to continue, with or without feedback)."
        return f"""
You are RESUMING a completed single-cell analysis. The notebook already exists with all cells.

Phase 1 — Restore kernel state:
1. Call use_notebook with notebook_path="{notebook_path}" — this automatically runs the setup cell (loads AnnData)
2. Before EVERY tool call, call check_user_stop. If pause_requested: true, call pause_for_user_review immediately.
3. Execute EVERY remaining code cell in the notebook (skip markdown cells) in order to restore kernel state.
4. After all code cells are executed, call pause_for_user_review to let the user review the notebook.

Phase 2 — Interactive extension (after the user continues):
{phase2_header}
- Before each new step AND before every tool call, call check_user_stop. If stop_requested: true, do NOT add any more steps; stop immediately. If pause_requested: true, call pause_for_user_review immediately (do nothing else first).{forced_pause_rule}
- After EVERY interpretation cell you add, you MUST call pause_for_user_review.
- If user_feedback is exactly "__STOP__", stop immediately.
- If user_feedback is exactly "__FINISH__", add one final summary markdown cell then stop.
{phase2_wait}
- When it returns, the tool provides user_feedback. Call read_notebook to see any changes the user made.
- Incorporate user_feedback and any user edits into your next steps.
- Proceed with the next step only after pause_for_user_review returns.

Required workflow for each new step:
- Add a markdown summary cell in this format:
  ## Step N summary - Short summary in header

  A more detailed 1-2 sentences explaining the motivation behind this step.
  (Use the word "summary" in the header, e.g. "## Step 5 summary - Differential expression")
- Add a code cell implementing that step (insert_cell with index=None to append)
- Execute it, then inspect outputs with read_cell
- If it fails, fix with overwrite_cell_source and re-run (up to 3 attempts for the same step)
- If still failing after 3 fixes, abandon that step and move to a different useful step
- After every successful code execution, add a markdown interpretation cell (header like "## Step N — Interpretation: ...") that:
  (a) interprets the output: what do the results show?
  (b) states whether you are changing the next steps or keeping the plan
  (c) explains why

CRITICAL — Step limit: Complete at most {self.max_iterations} NEW interpretation steps. Once you reach {self.max_iterations} new steps, write a final summary markdown and stop.

CRITICAL: Only append new cells (insert_cell with index=None). Do NOT delete or overwrite existing cells. Do NOT call sc.read_h5ad again (adata is already loaded). Do NOT use delete_cell. Only use overwrite_cell_source to fix a code cell YOU just added that failed to run — never overwrite cells the user may have added.

Context:
adata summary: {self.adata_summary[:_CONTEXT_LIMIT]}

user context (dataset summary / past analyses / focus directions / biological background): {self.paper_summary[:_CONTEXT_LIMIT]}

coding guidelines: {self.coding_guidelines[:_GUIDELINES_LIMIT]}{feedback_section}
""".strip()

    def _run_agent(self, prompt: str, options: Any, notebook_path: Path) -> str | None:
        """Run one agent session. Returns None on success, or a description of the error
        that ended it early (the notebook keeps whatever was done so far)."""
        from claude_agent_sdk import ClaudeSDKError, CLINotFoundError, query

        async def _run() -> None:
            async def prompt_gen():
                yield {"type": "user", "message": {"role": "user", "content": prompt}}

            async for item in query(prompt=prompt_gen(), options=options):
                self._log_stream_item(item)

        try:
            asyncio.run(_run())
        except CLINotFoundError:
            raise  # a setup problem: every later analysis would fail the same way
        except ClaudeSDKError as e:
            reason = _describe_agent_error(e, options)
            self.logger.log("agent_error", reason)
            print(
                f"\n⚠️ The Claude agent stopped early: {reason}\n"
                f"   Keeping the partial notebook: {notebook_path}",
                flush=True,
            )
            return reason
        return None

    def execute_idea(self, analysis: dict[str, Any], analysis_idx: int = 0) -> str:
        """
        Returns the notebook path. If the agent run ends with an error (e.g. it hit max_turns
        or the API was overloaded), the partial notebook is kept and self.last_run_error is set.
        """
        notebook_path = self._write_initial_notebook(analysis, analysis_idx)
        prompt = self._build_prompt(analysis, notebook_path)

        self.logger.log("analysis_start", f"analysis_idx={analysis_idx} notebook={notebook_path}")
        self.logger.log("model", self.execution_spec.id)
        self.logger.log("prompt", prompt)

        gui = os.environ.get("CELLVOYAGER_GUI_INTERACTIVE") == "1"
        options = self._agent_options(
            self._mcp_config(interactive=self.interactive_mode, gui=gui),
            self._allowed_tools(self.interactive_mode),
        )

        interactive_watcher = None
        if self.interactive_mode and not gui:
            # Terminal-based watcher only when not running from GUI
            interactive_watcher = _start_interactive_watcher(self.output_dir)

        try:
            self.last_run_error = self._run_agent(prompt, options, notebook_path)
        finally:
            if interactive_watcher is not None:
                interactive_watcher.stop()

        if self.last_run_error:
            self.logger.log("analysis_incomplete", str(notebook_path))
        else:
            self.logger.log("analysis_complete", str(notebook_path))
        return str(notebook_path)

    def inter_analysis_pause(self, notebook_path: str, analysis_idx: int) -> str:
        """Block in interactive mode until the user continues between analyses.

        GUI: writes a pause request with kind "between" and a clear agent-summary message,
        then polls for the response. Terminal: asks at the terminal.
        Returns the user's feedback string, or "__STOP__" / "__FINISH__" /
        "__CONTINUE_CURRENT__[:note]" as appropriate. Returns "" without pausing unless
        interactive, or when CELLVOYAGER_PAUSE_BETWEEN_ANALYSES is "0".
        """
        if not self.interactive_mode:
            return ""
        # No kernel runs between analyses, so a "Run Code Cell" request can't be honored.
        _discard_execute_request(self.output_dir, "No kernel is running between analyses; the cell was not run.")
        if os.environ.get("CELLVOYAGER_PAUSE_BETWEEN_ANALYSES") == "0":
            return ""
        if os.environ.get("CELLVOYAGER_GUI_INTERACTIVE") != "1":
            return self._terminal_inter_analysis_pause(notebook_path, analysis_idx)

        request_path = self.output_dir / _PAUSE_REQUEST_FILE
        response_path = self.output_dir / _PAUSE_RESPONSE_FILE
        stop_path = self.output_dir / _STOP_REQUEST_FILE
        summary_path = self.output_dir / _AGENT_SUMMARY_FILE

        response_path.unlink(missing_ok=True)
        stop_path.unlink(missing_ok=True)

        summary_path.unlink(missing_ok=True)
        _write_text_atomic(
            summary_path,
            f"✅ Analysis {analysis_idx + 1} complete.\n"
            f"Review the notebook above, optionally add feedback below, "
            f"then click **Continue** to start Analysis {analysis_idx + 2}.",
        )
        _write_json_atomic(request_path, {"nb_path": str(Path(notebook_path).resolve()), "kind": "between"})

        while True:
            if stop_path.exists():
                stop_path.unlink(missing_ok=True)
                request_path.unlink(missing_ok=True)
                return "__STOP__"
            if response_path.exists():
                feedback = response_path.read_text(encoding="utf-8").strip()
                response_path.unlink(missing_ok=True)
                request_path.unlink(missing_ok=True)
                stop_path.unlink(missing_ok=True)
                return feedback
            _discard_execute_request(self.output_dir, "No kernel is running between analyses; the cell was not run.")
            time.sleep(_POLL_SECONDS)

    def _terminal_inter_analysis_pause(self, notebook_path: str, analysis_idx: int) -> str:
        print(f"\n=== PAUSE: Analysis {analysis_idx + 1} complete ===", flush=True)
        print(f"Notebook: {notebook_path}", flush=True)
        print(
            f"Press Enter to start Analysis {analysis_idx + 2} (type feedback first to guide it), "
            "'/extend [note]' to keep extending this analysis, or '/stop' to end the run.",
            flush=True,
        )
        try:
            answer = _read_terminal_line("> ").strip()
        except Exception:
            return ""
        command = answer.lower()
        if command in ("/stop", "/finish"):
            return "__STOP__"
        if command.startswith("/extend"):
            note = answer[len("/extend"):].strip()
            return f"__CONTINUE_CURRENT__:{note}" if note else "__CONTINUE_CURRENT__"
        return answer


def _describe_agent_error(error: Exception, options: Any = None) -> str:
    """One-line description of a claude_agent_sdk error, with the result subtype/terminal
    reason when the CLI reported one."""
    text = str(error).strip()
    first_line = text.splitlines()[0][:300] if text else ""
    details = []
    for attr in ("subtype", "terminal_reason", "api_error_status"):
        value = getattr(error, attr, None)
        if value is not None:
            details.append(f"{attr}={value}")
    description = f"{type(error).__name__}: {first_line}" if first_line else type(error).__name__
    if details:
        description += f" ({', '.join(details)})"
    if getattr(error, "subtype", None) == "error_max_turns" or getattr(error, "terminal_reason", None) == "max_turns":
        limit = getattr(options, "max_turns", None)
        description += f". The agent used all {limit or 'its'} turns; raise the limit with --max-turns."
    return description


def _findings_from_notebook(nb: Any) -> str:
    """The final summary written after the last code cell: the last markdown cell there whose
    header mentions summary/finding/conclusion (step-motivation cells don't count), else ""."""
    last_code = max((i for i, c in enumerate(nb.cells) if c.cell_type == "code"), default=-1)
    for cell in reversed(nb.cells[last_code + 1:]):
        if cell.cell_type != "markdown":
            continue
        src = cell.source if isinstance(cell.source, str) else "\n".join(cell.source)
        header = src.strip().split("\n")[0].lower()
        if re.search(r"\bstep\s*\d+\b.*\bsummary\b", header):
            continue  # "## Step N summary - ..." introduces a step, it doesn't conclude one
        if "summary" in header or "finding" in header or "conclusion" in header:
            return src.strip()[:500]
    return ""


class ClaudeJupyterExecutor(CellVoyagerClaudeRunner):
    """
    Adapter for agent_v2: accepts IdeaExecutor-style kwargs and adapts
    execute_idea to return past_analyses string instead of notebook path.
    """

    def __init__(self, *, logger, output_dir, h5ad_path, adata_summary, paper_summary,
                 coding_guidelines, analysis_name, anthropic_api_key=None,
                 max_iterations=8, max_turns=None, interactive_mode=False, intervene_every=1,
                 execution_model=None, execution_base_url=None, utility_model=None, **kwargs):
        # The agent's streamed log gets its own file; the main log stays readable.
        log_file = str(Path(output_dir) / "claude_execution.log")
        super().__init__(
            output_dir=output_dir,
            h5ad_path=h5ad_path,
            log_file=log_file,
            anthropic_api_key=anthropic_api_key,
            adata_summary=adata_summary or "",
            paper_summary=paper_summary or "",
            coding_guidelines=coding_guidelines or "",
            max_turns=max_turns,
            max_iterations=max_iterations,
            analysis_name=analysis_name,
            interactive_mode=interactive_mode,
            intervene_every=intervene_every,
            execution_model=execution_model,
            execution_base_url=execution_base_url,
            utility_model=utility_model,
        )
        if hasattr(logger, "log_response"):
            logger.log_response(f"Claude agent stream log: {log_file}", "claude_execution_log")

    def execute_idea(self, analysis: dict[str, Any], past_analyses: str = "",
                    analysis_idx: int = 0, seeded: bool = False) -> str:
        """Returns updated past_analyses string for agent_v2 compatibility."""
        notebook_path = super().execute_idea(analysis, analysis_idx)
        # Build a rich summary so the next analysis can be distinct
        hypothesis = analysis.get("hypothesis", "")
        plan = analysis.get("analysis_plan", [])
        plan_str = "\n".join(f"  - {step}" for step in plan) if plan else ""
        # Extract key findings from the notebook's final summary
        findings = ""
        try:
            findings = _findings_from_notebook(nbf.read(notebook_path, as_version=4))
        except Exception:
            pass
        summary = f"Analysis {analysis_idx + 1}:\n  Hypothesis: {hypothesis}\n  Plan:\n{plan_str}\n"
        if self.last_run_error:
            summary += "  Note: the agent stopped early with an error; the notebook is incomplete.\n"
        if findings:
            summary += f"  Key findings:\n  {findings}\n"
        return f"{past_analyses}{summary}\n"

    def resume_from_notebook(self, notebook_path: str, analysis_idx: int = 0, user_feedback: str | None = None, extend: bool = False) -> None:
        """Resume a completed analysis: restore kernel state by executing cells, then pause or extend.
        An agent error ends the session early (logged and printed) instead of raising."""
        nb_path = Path(notebook_path).resolve()
        gui = os.environ.get("CELLVOYAGER_GUI_INTERACTIVE") == "1"
        prompt = self._build_resume_prompt(nb_path, user_feedback=user_feedback, extend=extend, gui=gui)

        print("Agent running (streaming output below)...", flush=True)
        self.logger.log("resume_start", str(nb_path))
        self.logger.log("model", self.execution_spec.id)
        self.logger.log("prompt", prompt)

        # Restoring kernel state re-runs every code cell, which costs turns of its own.
        max_turns = self.max_turns
        if not self.max_turns_explicit:
            try:
                n_code = sum(1 for c in nbf.read(nb_path, as_version=4).cells if c.cell_type == "code")
            except Exception:
                n_code = 0
            max_turns += 3 * n_code

        options = self._agent_options(
            self._mcp_config(interactive=True, gui=gui),
            self._allowed_tools(interactive=True),
            max_turns=max_turns,
        )

        interactive_watcher = None if gui else _start_interactive_watcher(self.output_dir)
        try:
            self.last_run_error = self._run_agent(prompt, options, nb_path)
        finally:
            if interactive_watcher is not None:
                interactive_watcher.stop()
        self.logger.log("resume_incomplete" if self.last_run_error else "resume_complete", str(nb_path))

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "mcp-server":
        # Run as a script by Claude Code from the output dir: make `import cellvoyager` work.
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        run_mcp_server()
    else:
        print(
            "This file is meant to be imported and used as a library.\n"
            "It also runs the MCP server when invoked as:\n"
            f"  python {Path(__file__).name} mcp-server"
        )