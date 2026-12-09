"""Offline regression tests for the Streamlit GUI (gui/app.py, gui/pages/analysis.py, gui/common.py).

Pages are rendered headlessly with streamlit.testing.v1.AppTest. Nothing here starts a real
analysis or calls a model API: subprocess.Popen is replaced wherever the GUI could launch a run,
and "live runs" are stand-in sleep processes.
"""
import io
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

import nbformat as nbf
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("nh3")
pytest.importorskip("psutil")

import psutil  # noqa: E402
import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import gui.common as gc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "gui" / "app.py")
ANALYSIS = str(ROOT / "gui" / "pages" / "analysis.py")
TIMEOUT = 60

XSS_HTML = (
    '<b>html output</b><img src="x" onerror="window.__xss=1">'
    '<iframe srcdoc="<script>parent.__xss=1</script>"></iframe>'
    '<script>window.__xss=1</script><object data="x"></object><embed src="x">'
    '<form action="https://evil"><input name="q"></form>'
    '<a href="javascript:alert(1)">js</a><a href="data:text/html,<script>alert(1)</script>">data</a>'
    '<div style="position:fixed;top:0;color:red">overlay</div>'
    '<style>body{display:none}</style>'
    '<table border="1" class="dataframe"><tr><th>gene</th><td>CD3E</td></tr></table>'
)
XSS_SVG = '<svg xmlns="http://www.w3.org/2000/svg" onload="window.__xss=1"><script>window.__xss=1</script></svg>'
_REAL_POPEN = subprocess.Popen  # gui_dirs replaces subprocess.Popen; stand-in runs need the real one
XSS_MARKERS = ("onerror", "onload", "<iframe", "<script", "<object", "<embed", "<form", "javascript:",
               "data:text/html", "position:fixed", "<svg")


# ---------------------------------------------------------------- helpers / fixtures


def _write_notebook(path: Path, outputs=None) -> str:
    nb = nbf.v4.new_notebook()
    code = nbf.v4.new_code_cell("print('hi')")
    code.outputs = outputs or [nbf.v4.new_output("stream", name="stdout", text="hi\n")]
    nb.cells = [nbf.v4.new_markdown_cell("# Analysis"), code, nbf.v4.new_code_cell("x = 1")]
    path.write_text(nbf.writes(nb), encoding="utf-8")
    return str(path)


@pytest.fixture
def gui_dirs(monkeypatch, tmp_path):
    """Point the GUI's uploads/outputs at tmp_path; never launch a real run."""
    uploads, outputs = tmp_path / "gui_uploads", tmp_path / "outputs"
    monkeypatch.setattr(gc, "UPLOADS_DIR", uploads)
    monkeypatch.setattr(gc, "OUTPUTS_BASE", outputs)
    monkeypatch.setattr(gc, "_LAST_RUN_FILE", outputs / ".last_run")
    launched = []

    class FakeProc:
        pid = 2 ** 22 + 1  # above macOS/Linux default pid_max: never a live process
        returncode = 0

        def __init__(self, cmd, **kwargs):
            self.cmd, self.kwargs = cmd, kwargs
            self.stdout = io.StringIO("")
            launched.append(self)

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            return self.returncode

    monkeypatch.setattr(subprocess, "Popen", FakeProc)
    st.cache_data.clear()  # _validate_models results depend on the (patched) environment
    return {"uploads": uploads, "outputs": outputs, "launched": launched, "tmp": tmp_path}


@pytest.fixture
def run_dir(tmp_path):
    """A finished two-analysis GUI run directory."""
    d = tmp_path / "run"
    d.mkdir()
    for i in (1, 2):
        _write_notebook(d / f"x_analysis_{i}.ipynb")
    (d / gc._RUN_CONFIG_FILE).write_text(json.dumps({
        "analysis_name": "x", "num_analyses": 2, "interactive_mode": False, "intervene_every": 1,
    }), encoding="utf-8")
    return d


@pytest.fixture
def live_run():
    """A stand-in live run: its command line names run_cellvoyager.py, like a GUI-launched run."""
    procs = []

    def start():
        p = _REAL_POPEN([sys.executable, "-c", "import time; time.sleep(60)", "run_cellvoyager.py"],
                        start_new_session=True)
        procs.append(p)
        return p

    yield start
    for p in procs:
        p.kill()
        p.wait()


@pytest.fixture
def deprecations():
    """Collect Streamlit deprecation warnings (they are logged by streamlit.deprecation_util)."""
    records = []

    class Handler(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    logger = logging.getLogger("streamlit.deprecation_util")
    handler = Handler(level=logging.WARNING)
    logger.addHandler(handler)
    yield records
    logger.removeHandler(handler)


def _analysis(run_dir, **state):
    at = AppTest.from_file(ANALYSIS, default_timeout=TIMEOUT)
    at.session_state["run_output_dir"] = str(run_dir)
    at.session_state["run_num_analyses"] = 2
    for k, v in state.items():
        at.session_state[k] = v
    return at


def _errors(at):
    return [str(e.value) for e in at.exception]


# ---------------------------------------------------------------- 1. per-session defaults


def test_second_session_gets_defaults(gui_dirs, run_dir):
    first = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    second = AppTest.from_file(APP, default_timeout=TIMEOUT).run()  # another browser session / reload
    assert not _errors(first) and not _errors(second)
    for at in (first, second):
        assert at.text_input(key="home_analysis_name").value == "covid19"
        assert at.number_input(key="home_max_iterations").value == 5
        assert at.checkbox(key="home_interactive_mode").value is True
        assert at.session_state["run_started"] is False

    # Reloading the analysis page starts a new session too
    at = AppTest.from_file(ANALYSIS, default_timeout=TIMEOUT)
    at.session_state["run_output_dir"] = str(run_dir)
    at.run()
    assert not _errors(at)
    assert any("Analysis Complete" in str(i.value) for i in at.info)


# ---------------------------------------------------------------- 11/12. uploads, names, context


def test_upload_dest_keeps_only_base_name(gui_dirs):
    uploads = gui_dirs["uploads"]
    for name, base in [("../../evil.h5ad", "evil.h5ad"), ("/etc/passwd", "passwd"), ("..", "upload"),
                       ("C:\\data\\win.h5ad", "win.h5ad"), ("", "upload")]:
        dest = gc._upload_dest(name)
        assert dest.name == base
        assert dest.parent.parent == uploads  # one fresh folder per upload, inside gui_uploads
    assert gc._upload_dest("same.h5ad") != gc._upload_dest("same.h5ad")


def test_h5ad_upload_is_sanitized(gui_dirs):
    target = gui_dirs["tmp"] / "escaped.h5ad"
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.file_uploader(key="home_h5ad_upload").set_value((str(target), b"not really h5ad", "application/octet-stream"))
    at.run()
    assert not _errors(at)
    saved = Path(at.session_state["home_h5ad_path"])
    assert not target.exists()
    assert saved.name == "escaped.h5ad" and saved.parent.parent == gui_dirs["uploads"]
    assert saved.read_bytes() == b"not really h5ad"


def test_analysis_name_validation(gui_dirs, monkeypatch, tmp_path):
    for ok in ("covid19", "run-2.b_c"):
        assert gc._valid_analysis_name(ok)
    for bad in ("", "a/b", "../x", "a b", "x\\y", "/abs"):
        assert not gc._valid_analysis_name(bad)

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")  # presence check only, no API call
    h5ad = tmp_path / "data.h5ad"
    h5ad.write_bytes(b"x")
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["home_h5ad_path"] = str(h5ad)
    at.session_state["home_dataset_summary"] = "PBMC data"
    at.run()
    at.text_input(key="home_analysis_name").set_value("../escape").run()
    assert any("Analysis name may only contain" in e.value for e in at.sidebar.error)
    at.button(key="run_btn_main").click().run()
    assert any("Analysis name may only contain" in e.value for e in at.main.error)
    assert gui_dirs["launched"] == []
    assert not gui_dirs["outputs"].exists() or not any(gui_dirs["outputs"].iterdir())


def test_uploaded_context_is_required_and_decoded(gui_dirs, monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    h5ad = tmp_path / "data.h5ad"
    h5ad.write_bytes(b"x")
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["home_h5ad_path"] = str(h5ad)
    at.session_state["home_context_source"] = "Upload summary file"
    at.run()
    # No file uploaded: the (always non-empty) context template must not count as context
    at.button(key="run_btn_main_upload").click().run()
    assert any("Provide context" in e.value for e in at.main.error)
    assert gui_dirs["launched"] == []

    # Non-UTF-8 file: decoded with replacement characters instead of crashing
    at.file_uploader(key="home_context_upload").set_value(
        ("notes.txt", "café – study".encode("cp1252"), "text/plain"))
    at.run()
    assert not _errors(at)
    assert at.session_state["home_paper_text"].startswith("caf")

    # Removing the file drops its text again
    at.file_uploader(key="home_context_upload").set_value(None)
    at.run()
    assert at.session_state["home_paper_text"] == ""


def test_run_launch_env_and_context_location(gui_dirs, monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    h5ad = tmp_path / "data.h5ad"
    h5ad.write_bytes(b"x")
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["home_h5ad_path"] = str(h5ad)
    at.session_state["home_dataset_summary"] = "PBMC data"
    at.run()
    at.checkbox(key="home_interactive_mode").uncheck().run()
    at.button(key="run_btn_main").click().run()
    assert not _errors(at)
    [proc] = gui_dirs["launched"]
    assert proc.kwargs["env"]["CELLVOYAGER_PAUSE_BETWEEN_ANALYSES"] == "0"
    assert proc.kwargs["start_new_session"] is True
    paper = Path(proc.cmd[proc.cmd.index("--paper-path") + 1])
    out_dir = Path(proc.cmd[proc.cmd.index("--output-dir") + 1])
    assert paper.parent == out_dir and "PBMC data" in paper.read_text(encoding="utf-8")
    assert json.loads((out_dir / gc._RUN_CONFIG_FILE).read_text())["interactive_mode"] is False
    assert not (out_dir / ".run_interactive").exists()
    assert not list(gui_dirs["uploads"].glob("*_paper.txt"))


# ---------------------------------------------------------------- 2. XSS


def test_sanitize_html_strips_active_content():
    clean = gc._sanitize_html(XSS_HTML)
    for marker in XSS_MARKERS:
        assert marker not in clean, marker
    assert "<table" in clean and "CD3E" in clean and "<b>html output</b>" in clean
    assert 'style="color:red"' in clean  # formatting styles survive, positioning doesn't
    assert '<img src="data:image/png;base64,AAAA">' in gc._sanitize_html('<img src="data:image/png;base64,AAAA">')


def _render_outputs_app(nb_path):
    import nbformat as nbf
    import gui.common as g
    cell = nbf.read(nb_path, as_version=4).cells[1]
    g._render_cell_outputs(cell)


def test_notebook_outputs_are_sanitized(tmp_path):
    outputs = [
        nbf.v4.new_output("display_data", data={"text/html": XSS_HTML}),
        nbf.v4.new_output("display_data", data={"image/svg+xml": XSS_SVG}),
        nbf.from_dict({"output_type": "execute_result", "metadata": {}, "execution_count": None,
                       "data": {"text/html": XSS_HTML, "image/png": 'AAAA" onerror="window.__xss=1'}}),
    ]
    nb_path = _write_notebook(tmp_path / "t_analysis_1.ipynb", outputs)
    at = AppTest.from_function(_render_outputs_app, kwargs={"nb_path": nb_path}, default_timeout=TIMEOUT).run()
    assert not _errors(at)
    body = "\n".join(m.value for m in at.markdown)
    assert "cv-cell-output" in body
    for marker in XSS_MARKERS:
        assert marker not in body, marker
    assert 'src="data:image/svg+xml;base64,' in body  # SVG shown as an image, never inline
    assert "[Image output]" in body  # malformed PNG payload is not embedded


def _chat_app(out_dir):
    import gui.common as g
    g._render_chat_box(out_dir, analysis_idx=1)


def test_chat_reply_is_sanitized(tmp_path):
    out = str(tmp_path)
    reply = "Results:\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n" + XSS_HTML
    at = AppTest.from_function(_chat_app, kwargs={"out_dir": out}, default_timeout=TIMEOUT)
    at.session_state[f"agent_chat_{out}_analysis_1"] = [
        {"role": "user", "content": "<img src=x onerror=alert(1)>"},
        {"role": "assistant", "content": reply},
    ]
    at.run()
    assert not _errors(at)
    agent = [m.value for m in at.markdown if 'class="cv-agent-bubble"' in m.value]
    user = [m.value for m in at.markdown if 'class="cv-user-bubble"' in m.value]
    assert agent and "<table>" in agent[0]
    for marker in XSS_MARKERS:
        assert marker not in agent[0], marker
    assert "&lt;img" in user[0]


def test_chat_does_not_wait_for_agent_file_handshake(gui_dirs, run_dir, monkeypatch):
    monkeypatch.setattr(gc, "_chat_via_api", lambda messages, output_dir, analysis_idx=None: "direct answer")
    key = f"agent_chat_{run_dir}_analysis_1"
    at = _analysis(run_dir, **{key: [{"role": "user", "content": "What did you find?"}],
                               f"agent_chat_pending_reply_{run_dir}_analysis_1": True})
    t0 = time.monotonic()
    at.run()
    assert not _errors(at)
    assert time.monotonic() - t0 < 5
    assert at.session_state[key][-1] == {"role": "assistant", "content": "direct answer"}
    assert not (run_dir / ".cellvoyager_chat_request").exists()


# ---------------------------------------------------------------- 4. process checks / kill


def test_process_alive_requires_a_live_run_process():
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    run = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "run_cellvoyager.py"])
    zombie = subprocess.Popen([sys.executable, "-c", "pass", "run_cellvoyager.py"])
    try:
        assert gc._process_alive(run.pid)
        assert not gc._process_alive(other.pid)  # e.g. a reused PID from a stale .run_pid
        deadline = time.time() + 10
        while psutil.Process(zombie.pid).status() != psutil.STATUS_ZOMBIE and time.time() < deadline:
            time.sleep(0.05)  # exited but not reaped yet
        assert psutil.Process(zombie.pid).status() == psutil.STATUS_ZOMBIE
        assert not gc._process_alive(zombie.pid)
    finally:
        for p in (other, run, zombie):
            p.kill()
            p.wait()
    assert not gc._process_alive(zombie.pid)
    assert not gc._process_alive("not a pid")


def _kill_app(pid):
    import streamlit as st
    import gui.common as g
    st.session_state.run_pid = pid
    st.session_state.run_proc = None
    g._kill_analysis(show_interactive_edit=False)


def test_kill_analysis_spares_unrelated_process():
    stranger = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        at = AppTest.from_function(_kill_app, kwargs={"pid": stranger.pid}, default_timeout=TIMEOUT).run()
        assert not _errors(at)
        time.sleep(0.2)
        assert stranger.poll() is None
    finally:
        stranger.kill()
        stranger.wait()


# ---------------------------------------------------------------- protocol helpers


def test_pause_request_parsing(tmp_path):
    p = tmp_path / gc._PAUSE_REQUEST_FILE
    assert gc._read_pause_request(p) is None
    for kind in ("step", "forced", "between"):
        p.write_text(json.dumps({"nb_path": "/r/x_analysis_1.ipynb", "kind": kind}))
        assert gc._read_pause_request(p) == ("/r/x_analysis_1.ipynb", kind)
    p.write_text(json.dumps({"nb_path": "/r/x.ipynb", "kind": "bogus"}))
    assert gc._read_pause_request(p) == ("/r/x.ipynb", "step")
    p.write_text("/r/x_analysis_2.ipynb\n")  # legacy plain-text format
    assert gc._read_pause_request(p) == ("/r/x_analysis_2.ipynb", "step")
    p.write_text('{"nb_path": "/r/x')  # partially written
    assert gc._read_pause_request(p) is None


def test_pause_summary_prefers_agent_summary(tmp_path):
    assert gc._read_pause_summary(tmp_path) == ""
    (tmp_path / gc._GUI_SUMMARY_FILE).write_text("gui summary")
    assert gc._read_pause_summary(tmp_path) == "gui summary"
    (tmp_path / gc._AGENT_SUMMARY_FILE).write_text("agent summary")
    assert gc._read_pause_summary(tmp_path) == "agent summary"


def test_running_cell_and_kill_match_notebook(tmp_path):
    nb1, nb2 = (_write_notebook(tmp_path / f"x_analysis_{i}.ipynb") for i in (1, 2))
    running = tmp_path / gc._RUNNING_CELL_FILE
    kill = tmp_path / gc._KILL_CELL_FILE
    running.write_text(json.dumps({"cell_index": 1, "started_at": 0}))  # legacy: no nb_path
    assert gc._read_running_cell(nb1) is None
    running.write_text(json.dumps({"cell_index": 1, "nb_path": nb1, "started_at": time.time()}))
    assert gc._read_running_cell(nb1)["cell_index"] == 1
    assert gc._read_running_cell(nb2) is None
    assert not gc._request_kill_cell(nb2, 1) and not kill.exists()
    assert not gc._request_kill_cell(nb1, 2) and not kill.exists()
    assert gc._request_kill_cell(nb1, 1)
    req = json.loads(kill.read_text())
    assert req["cell_index"] == 1 and req["nb_path"] == nb1 and "requested_at" in req
    kill.unlink()
    running.unlink()
    assert not gc._request_kill_cell(nb1, 1) and not kill.exists()  # nothing running: no leftover request


def test_running_indicator_only_in_matching_tab(run_dir, live_run):
    proc = live_run()
    nb1 = str(run_dir / "x_analysis_1.ipynb")
    (run_dir / gc._RUNNING_CELL_FILE).write_text(json.dumps({"cell_index": 1, "nb_path": nb1, "started_at": time.time()}))
    at = _analysis(run_dir, run_pid=proc.pid, run_started=True).run()
    assert not _errors(at)
    assert len([i for i in at.info if "Running..." in str(i.value)]) == 1
    kills = [b.key for b in at.button if b.key and b.key.startswith("kill_cell_agent_")]
    assert kills == [f"kill_cell_agent_{nb1}_1"]


def test_execute_request_completion_needs_matching_id(tmp_path):
    rid = gc._request_execute_cell(tmp_path, "/r/x_analysis_1.ipynb", 3)
    req = json.loads((tmp_path / gc._EXECUTE_REQUEST_FILE).read_text())
    assert req == {"cell_index": 3, "nb_path": "/r/x_analysis_1.ipynb", "request_id": rid}
    done = tmp_path / gc._EXECUTE_DONE_FILE
    done.write_text(json.dumps({"request_id": "older", "ok": True, "error": None}))
    assert gc._take_execute_done(tmp_path, rid) is None and done.exists()
    done.write_text(json.dumps({"request_id": rid, "ok": False, "error": "kernel died"}))
    assert gc._take_execute_done(tmp_path, rid)["error"] == "kernel died"
    assert not done.exists()


# ---------------------------------------------------------------- 5. run status


def test_run_status_decides_completed_vs_crashed(tmp_path):
    status = tmp_path / gc._RUN_STATUS_FILE
    assert "without reporting" in gc._finished_run_error(tmp_path)
    assert gc._saved_run_error(tmp_path) is None
    status.write_text(json.dumps({"exit_code": 0, "error": None, "finished_at": 1.0}))
    assert gc._finished_run_error(tmp_path) is None and gc._saved_run_error(tmp_path) is None
    status.write_text(json.dumps({"exit_code": 1, "error": "boom", "finished_at": 1.0}))
    assert gc._finished_run_error(tmp_path) == "boom" == gc._saved_run_error(tmp_path)


def test_crash_without_popen_is_reported(run_dir, live_run):
    proc = live_run()
    at = _analysis(run_dir, run_pid=proc.pid, run_started=True).run()
    assert not _errors(at)
    proc.kill()
    proc.wait()
    (run_dir / gc._RUN_STATUS_FILE).write_text(json.dumps({"exit_code": 2, "error": "out of memory", "finished_at": 1.0}))
    at.run()
    assert not _errors(at)
    assert any("Analysis crashed" in e.value and "out of memory" in e.value for e in at.error)
    assert (run_dir / gc._RUN_ERROR_FILE).read_text() == "out of memory"


def _resume_app(out_dir):
    import streamlit as st
    import gui.common as g
    st.session_state["run_error"] = "old crash"
    g._launch_resume(out_dir, 2)


def test_launch_resume_clears_stale_state(gui_dirs, run_dir):
    for name in (gc._RUN_STATUS_FILE, gc._RUN_ERROR_FILE, gc._EXECUTE_REQUEST_FILE, gc._EXECUTE_DONE_FILE,
                 gc._KILL_CELL_FILE, gc._PAUSE_REQUEST_FILE, gc._GUI_SUMMARY_FILE):
        (run_dir / name).write_text("stale")
    at = AppTest.from_function(_resume_app, kwargs={"out_dir": str(run_dir)}, default_timeout=TIMEOUT).run()
    assert not _errors(at)
    for name in (gc._RUN_STATUS_FILE, gc._RUN_ERROR_FILE, gc._EXECUTE_REQUEST_FILE, gc._EXECUTE_DONE_FILE,
                 gc._KILL_CELL_FILE, gc._PAUSE_REQUEST_FILE, gc._GUI_SUMMARY_FILE):
        assert not (run_dir / name).exists(), name
    assert "run_error" not in at.session_state
    assert at.session_state["_active_run_tab"] == 1  # analysis 2's tab
    [proc] = gui_dirs["launched"]
    assert "--resume-intervene-every" not in proc.cmd
    assert proc.kwargs["env"]["CELLVOYAGER_PAUSE_BETWEEN_ANALYSES"] == "0"  # run config: interactive off
    assert "intervene_every_restore" not in json.loads((run_dir / gc._RUN_CONFIG_FILE).read_text())


# ---------------------------------------------------------------- 9/10. pause kinds in the UI


def _pause(run_dir, kind, analysis=1):
    nb = str(run_dir / f"x_analysis_{analysis}.ipynb")
    (run_dir / gc._PAUSE_REQUEST_FILE).write_text(json.dumps({"nb_path": nb, "kind": kind}))


def _sidebar_labels(at):
    return [b.label for b in at.sidebar.button]


def test_between_pause_ui_and_continue(run_dir, live_run):
    proc = live_run()
    _pause(run_dir, "between")
    (run_dir / gc._AGENT_SUMMARY_FILE).write_text("Analysis 1 complete.")
    at = _analysis(run_dir, run_pid=proc.pid, run_started=True).run()
    assert not _errors(at)
    labels = _sidebar_labels(at)
    assert "Continue to Next Analysis" in labels and "Edit Analysis" not in labels
    assert not [b for b in at.button if b.label == "▶ Run Code Cell"]
    next(b for b in at.sidebar.button if b.label == "Continue Analysis").click().run()
    assert (run_dir / gc._PAUSE_RESPONSE_FILE).read_text() == "__CONTINUE_CURRENT__"


def test_step_pause_never_sends_continue_current(run_dir, live_run):
    proc = live_run()
    _pause(run_dir, "step")
    (run_dir / gc._AGENT_SUMMARY_FILE).write_text("✅ looks like the old between-pause marker")
    (run_dir / gc._EXECUTE_REQUEST_FILE).write_text("{}")
    at = _analysis(run_dir, run_pid=proc.pid, run_started=True).run()
    assert not _errors(at)
    labels = _sidebar_labels(at)
    assert "Edit Analysis" in labels and "Continue to Next Analysis" not in labels
    at.sidebar.text_area[0].set_value("look at cluster 3")
    next(b for b in at.sidebar.button if b.label == "Continue Analysis").click().run()
    assert (run_dir / gc._PAUSE_RESPONSE_FILE).read_text() == "look at cluster 3"
    assert not (run_dir / gc._EXECUTE_REQUEST_FILE).exists()  # stale cell-run request dropped


def test_run_code_cell_writes_request_and_waits_for_done(run_dir, live_run):
    proc = live_run()
    _pause(run_dir, "step")
    at = _analysis(run_dir, run_pid=proc.pid, run_started=True).run()
    next(b for b in at.sidebar.button if b.label == "Edit Analysis").click().run()
    runs = [b for b in at.button if b.label == "▶ Run Code Cell"]
    assert runs
    # Answer the request the way the agent does: done file first, then remove the request
    req_path = run_dir / gc._EXECUTE_REQUEST_FILE

    def agent_answers():
        req = json.loads(req_path.read_text())
        assert req["nb_path"] == str(run_dir / "x_analysis_1.ipynb") and req["request_id"]
        gc._write_json_atomic(run_dir / gc._EXECUTE_DONE_FILE, {"request_id": req["request_id"], "ok": True, "error": None})
        req_path.unlink()

    import threading
    timer = threading.Timer(1.0, agent_answers)
    timer.start()
    runs[0].click().run()
    timer.join()
    assert not _errors(at)
    assert "_cell_run_monitor" not in at.session_state
    assert at.session_state["_cell_run_success"]["cell_index"] == 1
    assert not (run_dir / gc._EXECUTE_DONE_FILE).exists()


# ---------------------------------------------------------------- 14. deprecations


def _deprecated_call_app():
    import streamlit.components.v1 as components
    components.html("<p>x</p>", height=0)


def test_pages_render_without_deprecation_warnings(gui_dirs, run_dir, live_run, deprecations):
    # The capture works: a deprecated call is recorded
    AppTest.from_function(_deprecated_call_app, default_timeout=TIMEOUT).run()
    assert deprecations
    deprecations.clear()

    home = AppTest.from_file(APP, default_timeout=TIMEOUT)
    home.session_state["home_h5ad_path"] = str(run_dir / "x_analysis_1.ipynb")  # shows Replace/Remove
    home.run()
    home.session_state["home_replacing_h5ad"] = True
    home.run()
    home.session_state["home_context_source"] = "Upload summary file"
    home.run()
    done = _analysis(run_dir).run()  # completed view with chat
    proc = live_run()
    (run_dir / gc._RUNNING_CELL_FILE).write_text(json.dumps({
        "cell_index": 1, "nb_path": str(run_dir / "x_analysis_2.ipynb"), "started_at": time.time()}))
    running = _analysis(run_dir, run_pid=proc.pid, run_started=True, _active_run_tab=1).run()
    _pause(run_dir, "step", analysis=2)
    paused = _analysis(run_dir, run_pid=proc.pid, run_started=True, run_num_analyses=2).run()
    next(b for b in paused.sidebar.button if b.label == "Edit Analysis").click().run()
    for at in (home, done, running, paused):
        assert not _errors(at)
    assert deprecations == []


def test_default_models_come_from_env(gui_dirs, monkeypatch):
    monkeypatch.setenv("CELLVOYAGER_MODEL", "ollama/deepseek-v4.1-flash:cloud")
    monkeypatch.setenv("CELLVOYAGER_EXECUTION_MODEL", "ollama/glm-5.3-flash:cloud")
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not at.exception
    assert at.session_state["home_model_name"] == "ollama/deepseek-v4.1-flash:cloud"
    assert at.session_state["home_execution_model"] == "ollama/glm-5.3-flash:cloud"


def test_launch_env_drops_default_model_vars(monkeypatch):
    # The GUI passes its model choices as flags; the .env defaults must not override them.
    monkeypatch.setenv("CELLVOYAGER_MODEL", "ollama/x")
    monkeypatch.setenv("CELLVOYAGER_EXECUTION_MODEL", "ollama/y")
    env = gc._run_env(True)
    assert "CELLVOYAGER_MODEL" not in env and "CELLVOYAGER_EXECUTION_MODEL" not in env


def test_run_phase_from_log():
    assert gc._run_phase("") == "Starting the run…"
    head = "🚀 Starting CellVoyager Analysis Agent (v2)\n   Self-critique: ✅\n"
    assert "metadata" in gc._run_phase(head + "Loading h5ad metadata for summarization (no full AnnData load)...\n")
    assert "DeepResearch" in gc._run_phase(head + "Loading h5ad metadata...\nRunning DeepResearch with OpenAI...\n")
    plan = gc._run_phase(head + "Loading h5ad metadata...\n🔬 Running analyses...\n🧠 Generating new analysis idea...\n")
    assert "analysis plan for Analysis 1" in plan and "self-critique" in plan
    no_critique = gc._run_phase(head.replace("✅", "❌") + "🧠 Generating new analysis idea...\n")
    assert "self-critique" not in no_critique
    ready = gc._run_phase(head + "🧠 Generating new analysis idea...\n🚀 Generated Initial Analysis Plan for Analysis 1\n")
    assert "Starting the notebook for Analysis 1" in ready
    second = gc._run_phase(head + "🚀 Generated Initial Analysis Plan for Analysis 1\n✅ Completed Analysis 1\n🧠 Generating new analysis idea...\n")
    assert "Analysis 2" in second
    assert "since the run started" in gc._run_phase(head, started_at=time.time() - 75)
    assert "1m 15s" in gc._run_phase(head, started_at=time.time() - 75)


def test_home_asks_before_stopping_a_live_run(run_dir, live_run):
    proc = live_run()
    at = _analysis(run_dir, run_pid=proc.pid, run_started=True).run()
    next(b for b in at.sidebar.button if b.label == "← Home").click().run()
    assert any("Going Home stops it" in w.value for w in at.sidebar.warning)
    assert proc.poll() is None  # nothing stopped yet
    next(b for b in at.sidebar.button if b.label == "Keep running").click().run()
    assert not any("Going Home stops it" in w.value for w in at.sidebar.warning)
    assert proc.poll() is None
    next(b for b in at.sidebar.button if b.label == "← Home").click().run()
    next(b for b in at.sidebar.button if b.label == "Stop and go Home").click().run()
    proc.wait(timeout=10)  # the run was stopped


@pytest.mark.parametrize("num_analyses", [1, 2])
def test_running_view_shows_planning_phase(run_dir, live_run, num_analyses):
    for nb in run_dir.glob("*.ipynb"):
        nb.unlink()  # planning: no notebook yet
    proc = live_run()
    (run_dir / ".run_log").write_text(
        "🚀 Starting CellVoyager Analysis Agent (v2)\n   Self-critique: ✅\n"
        "Loading h5ad metadata for summarization (no full AnnData load)...\n🧠 Generating new analysis idea...\n"
    )
    at = _analysis(run_dir, run_pid=proc.pid, run_started=True, run_num_analyses=num_analyses).run()
    assert not _errors(at)
    assert any("Generating the analysis plan for Analysis 1" in i.value for i in at.info)
