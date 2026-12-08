"""Execution engine and CLI: kernels, GUI control files, agent errors, run status (offline, no LLM)."""
import asyncio
import importlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import nbformat as nbf
import pytest

REPO = Path(__file__).resolve().parents[1]


def _user_matplotlib_cache():
    try:
        import matplotlib

        return Path(matplotlib.get_cachedir())  # resolved now, before conftest swaps HOME per test
    except Exception:
        return None


_USER_MPL_CACHE = _user_matplotlib_cache()


@pytest.fixture(scope="session")
def _mpl_dir(tmp_path_factory):
    if _USER_MPL_CACHE and _USER_MPL_CACHE.is_dir() and os.access(_USER_MPL_CACHE, os.W_OK):
        return str(_USER_MPL_CACHE)
    return str(tmp_path_factory.mktemp("matplotlib"))


@pytest.fixture
def kernel_env(monkeypatch, _mpl_dir):
    """conftest gives every test a fresh HOME; share one matplotlib cache so kernels don't
    each spend ~10 s rebuilding the font cache for %matplotlib inline."""
    monkeypatch.setenv("MPLCONFIGDIR", _mpl_dir)


def _wait_for(predicate, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def _write_notebook(path, setup_source="adata = 'ADATA'\nprint('setup ran')"):
    nb = nbf.v4.new_notebook()
    nb.cells.append(nbf.v4.new_markdown_cell("# Analysis\n\n**Hypothesis**: H"))
    nb.cells.append(nbf.v4.new_code_cell(setup_source))
    nb.metadata["cellvoyager_initial_plan"] = ["step a", "step b"]
    nb.metadata["cellvoyager_plan_inserted"] = False
    nbf.write(nb, str(path))
    return path


@pytest.fixture
def session(tmp_path, kernel_env):
    """A NotebookSession with a real (small) kernel; skipped where no kernel can start."""
    from cellvoyager.execution.claude import NotebookSession

    nb_path = _write_notebook(tmp_path / "t_analysis_1.ipynb")
    try:
        s = NotebookSession(str(nb_path))
    except Exception as e:  # no ipykernel / kernelspec in this environment
        pytest.skip(f"Jupyter kernel unavailable: {e}")
    yield s
    s.shutdown()


def _add_cell(s, source):
    return s.insert_cell(None, "code", source)["cell_index"]


def _stub_logger():
    return SimpleNamespace(log_response=lambda *a, **k: None, log_prompt=lambda *a, **k: None)


def _executor(tmp_path, **kw):
    from cellvoyager.execution.claude import ClaudeJupyterExecutor

    return ClaudeJupyterExecutor(
        logger=_stub_logger(), output_dir=str(tmp_path), h5ad_path=str(tmp_path / "x.h5ad"),
        adata_summary="", paper_summary="", coding_guidelines="", analysis_name="t",
        execution_model="ollama/test-model", **kw,
    )


# ----- NotebookSession: kernel death, kill file, stale control files ------------------------------


def test_kernel_death_returns_error_instead_of_hanging(session):
    idx = _add_cell(session, "import os\nos._exit(1)")
    start = time.time()
    result = session.execute_cell(idx)
    assert time.time() - start < 10
    assert result["ok"] is False and result["kernel_died"] is True
    assert "restart_kernel" in result["error"]
    assert session.nb.cells[idx].outputs[-1]["ename"] == "DeadKernelError"
    # A later cell fails fast too, and restart_kernel re-runs the setup cell so adata exists again.
    assert session.execute_cell(_add_cell(session, "print(1)"))["kernel_died"] is True
    assert session.restart_kernel()["ok"] is True
    after = session.execute_cell(_add_cell(session, "print(adata)"))
    assert after["ok"] and after["output_preview"] == "ADATA"


def test_kill_file_for_this_cell_interrupts_a_chatty_cell(session):
    kill = session.path.parent / ".cellvoyager_kill_cell"
    idx = _add_cell(session, "import time\nfor i in range(100):\n    print(i, flush=True); time.sleep(0.05)")

    def request_kill():
        _wait_for((session.path.parent / ".cellvoyager_running_cell").exists)
        running = json.loads((session.path.parent / ".cellvoyager_running_cell").read_text())
        assert running["nb_path"] == str(session.path) and running["cell_index"] == idx
        time.sleep(0.5)
        kill.write_text(json.dumps({"cell_index": idx, "nb_path": str(session.path), "requested_at": time.time()}))

    threading.Thread(target=request_kill, daemon=True).start()
    start = time.time()
    result = session.execute_cell(idx)
    assert time.time() - start < 4  # the cell alone would run 5 s
    assert result["ok"] is False and "interrupted" in result["error"]
    assert not kill.exists()
    assert not (session.path.parent / ".cellvoyager_running_cell").exists()


@pytest.mark.parametrize("target", ["other_notebook", "other_cell"])
def test_kill_file_for_another_notebook_or_cell_is_ignored(session, target):
    kill = session.path.parent / ".cellvoyager_kill_cell"
    idx = _add_cell(session, "import time\ntime.sleep(1)\nprint('done')")
    request = {"cell_index": idx, "nb_path": str(session.path)}
    if target == "other_notebook":
        request["nb_path"] = str(session.path.parent / "t_analysis_2.ipynb")
    else:
        request["cell_index"] = idx + 5

    def write_kill():
        time.sleep(0.2)
        kill.write_text(json.dumps(request))

    threading.Thread(target=write_kill, daemon=True).start()
    result = session.execute_cell(idx)
    assert result["ok"] is True and result["output_preview"] == "done"
    assert kill.exists()  # not ours to act on; removed when the next cell starts


def test_stale_kill_file_is_deleted_at_cell_start(session):
    kill = session.path.parent / ".cellvoyager_kill_cell"
    kill.write_text("1")  # legacy format, no fields: would be honored if it were still there
    result = session.execute_cell(_add_cell(session, "import time\ntime.sleep(0.6)\nprint('hi')"))
    assert result["ok"] is True and result["output_preview"] == "hi"
    assert not kill.exists()


def test_stale_control_files_are_cleared_at_session_start(tmp_path, kernel_env):
    from cellvoyager.execution.claude import NotebookSession

    nb_path = _write_notebook(tmp_path / "t_analysis_1.ipynb")
    stale = [".cellvoyager_kill_cell", ".cellvoyager_execute_request", ".cellvoyager_execute_done",
             ".cellvoyager_running_cell"]
    for name in stale:
        (tmp_path / name).write_text("{}")
    (tmp_path / ".cellvoyager_stop_request").write_text("1")  # a Stop click is not stale
    try:
        s = NotebookSession(str(nb_path))
    except Exception as e:
        pytest.skip(f"Jupyter kernel unavailable: {e}")
    s.shutdown()
    assert [n for n in stale if (tmp_path / n).exists()] == []
    assert (tmp_path / ".cellvoyager_stop_request").exists()


# ----- Execute requests (no kernel needed) -------------------------------------------------------


class FakeSession:
    def __init__(self, path):
        self.path = Path(path).resolve()
        _write_notebook(self.path)
        self.nb = nbf.read(str(self.path), as_version=4)
        self.executed = []

    def reload_from_disk(self):
        self.nb = nbf.read(str(self.path), as_version=4)

    def execute_cell(self, index):
        self.executed.append(index)
        return {"ok": True, "error": None}


def test_execute_request_for_another_notebook_is_ignored_and_deleted(tmp_path):
    from cellvoyager.execution.claude import _handle_execute_request

    s = FakeSession(tmp_path / "t_analysis_2.ipynb")
    req = tmp_path / ".cellvoyager_execute_request"
    req.write_text(json.dumps({"cell_index": 1, "nb_path": str(tmp_path / "t_analysis_1.ipynb"), "request_id": "a"}))
    _handle_execute_request(tmp_path, s)
    assert s.executed == [] and not req.exists()
    assert not (tmp_path / ".cellvoyager_execute_done").exists()


def test_execute_request_for_this_notebook_writes_done_then_deletes(tmp_path):
    from cellvoyager.execution.claude import _handle_execute_request

    s = FakeSession(tmp_path / "t_analysis_1.ipynb")
    req = tmp_path / ".cellvoyager_execute_request"
    req.write_text(json.dumps({"cell_index": 1, "nb_path": str(s.path), "request_id": "r1"}))
    _handle_execute_request(tmp_path, s)
    assert s.executed == [1] and not req.exists()
    done = json.loads((tmp_path / ".cellvoyager_execute_done").read_text())
    assert done == {"request_id": "r1", "ok": True, "error": None}

    req.write_text(json.dumps({"cell_index": 0, "nb_path": str(s.path), "request_id": "r2"}))  # markdown
    _handle_execute_request(tmp_path, s)
    done = json.loads((tmp_path / ".cellvoyager_execute_done").read_text())
    assert done["request_id"] == "r2" and done["ok"] is False and "not a code cell" in done["error"]
    assert s.executed == [1]


# ----- Between-analyses pause ------------------------------------------------------------------


def test_inter_analysis_pause_skipped_when_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("CELLVOYAGER_GUI_INTERACTIVE", "1")
    monkeypatch.setenv("CELLVOYAGER_PAUSE_BETWEEN_ANALYSES", "0")
    ex = _executor(tmp_path, interactive_mode=True)
    (tmp_path / ".cellvoyager_execute_request").write_text(
        json.dumps({"cell_index": 1, "nb_path": str(tmp_path / "t_analysis_1.ipynb"), "request_id": "x"})
    )
    start = time.time()
    assert ex.inter_analysis_pause(str(tmp_path / "t_analysis_1.ipynb"), 0) == ""
    assert time.time() - start < 1
    assert not (tmp_path / ".cellvoyager_pause_request").exists()
    # No kernel runs between analyses: the request is answered as not run and removed.
    assert not (tmp_path / ".cellvoyager_execute_request").exists()
    done = json.loads((tmp_path / ".cellvoyager_execute_done").read_text())
    assert done["request_id"] == "x" and done["ok"] is False


def test_inter_analysis_pause_gui_writes_between_kind(tmp_path, monkeypatch):
    monkeypatch.setenv("CELLVOYAGER_GUI_INTERACTIVE", "1")
    monkeypatch.delenv("CELLVOYAGER_PAUSE_BETWEEN_ANALYSES", raising=False)
    ex = _executor(tmp_path, interactive_mode=True)
    request = tmp_path / ".cellvoyager_pause_request"
    seen = {}

    def gui():
        assert _wait_for(request.exists)
        seen.update(json.loads(request.read_text()))
        (tmp_path / ".cellvoyager_pause_response").write_text("look at B cells")

    threading.Thread(target=gui, daemon=True).start()
    assert ex.inter_analysis_pause(str(tmp_path / "t_analysis_1.ipynb"), 0) == "look at B cells"
    assert seen == {"nb_path": str((tmp_path / "t_analysis_1.ipynb").resolve()), "kind": "between"}
    assert not request.exists()


# ----- Agent errors, turn limits, findings ---------------------------------------------------------


def test_agent_error_keeps_partial_notebook_and_continues(tmp_path, monkeypatch, capsys):
    import claude_agent_sdk

    async def failing_query(prompt, options):
        raise claude_agent_sdk.ResultError(
            "Claude Code returned an error result: max turns",
            data={"subtype": "error_max_turns", "terminal_reason": "max_turns"},
            exit_code=1,
        )
        yield  # pragma: no cover

    monkeypatch.setattr(claude_agent_sdk, "query", failing_query)
    ex = _executor(tmp_path, max_iterations=2)
    analysis = {"hypothesis": "H1", "analysis_plan": ["a"], "first_step_code": "print(1)"}
    past = ex.execute_idea(analysis, "", analysis_idx=0)
    assert "Analysis 1:" in past and "stopped early" in past
    assert (tmp_path / "t_analysis_1.ipynb").exists()
    assert "error_max_turns" in ex.last_run_error and "--max-turns" in ex.last_run_error
    assert "error_max_turns" in capsys.readouterr().out
    log = (tmp_path / "claude_execution.log").read_text()
    assert "[agent_error]" in log


def test_max_turns_default_scales_with_iterations(tmp_path):
    assert _executor(tmp_path, max_iterations=8).max_turns == 240
    assert _executor(tmp_path, max_iterations=1).max_turns == 60
    ex = _executor(tmp_path, max_iterations=8, max_turns=77)
    assert ex.max_turns == 77
    assert ex._agent_options({"command": "python", "args": []}, []).max_turns == 77


def test_findings_come_from_the_final_summary_only():
    from cellvoyager.execution.claude import _findings_from_notebook

    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    nb = nbf.v4.new_notebook(cells=[
        md("## Step 1 summary - QC"), code("x"), md("## Step 1 — Interpretation: fine"),
        md("## Step 2 summary - Clustering\n\nmotivation"),
    ])
    assert _findings_from_notebook(nb) == ""  # cut off before step 2's code: no conclusion yet
    nb.cells.append(md("## Final summary of findings\n\nB cells expand."))
    assert _findings_from_notebook(nb).endswith("B cells expand.")


# ----- MCP server: Stop handling inside tool calls -------------------------------------------------


def test_mcp_forced_pause_semantics(tmp_path, kernel_env):
    """Stop before use_notebook: setup + plan run first, then one pause; a mutating tool during
    a Stop is not performed; pause_for_user_review right after does not pause again."""
    pytest.importorskip("jupyter_client")
    try:
        from mcp import ClientSession
        from mcp.client.stdio import StdioServerParameters, stdio_client
    except ImportError:
        pytest.skip("mcp client unavailable")

    nb_path = _write_notebook(tmp_path / "t_analysis_1.ipynb").resolve()
    request = tmp_path / ".cellvoyager_pause_request"
    stop = tmp_path / ".cellvoyager_stop_request"
    kinds = []

    def gui_answers(answer):
        def run():
            if _wait_for(request.exists):
                kinds.append(json.loads(request.read_text())["kind"])
                (tmp_path / ".cellvoyager_pause_response").write_text(answer)
        threading.Thread(target=run, daemon=True).start()

    env = dict(os.environ, CELLVOYAGER_INTERACTIVE_MODE="1", CELLVOYAGER_GUI_INTERACTIVE="1",
               CELLVOYAGER_INTERACTIVE_OUTPUT_DIR=str(tmp_path), CELLVOYAGER_INTERVENE_EVERY="1")
    env.pop("CELLVOYAGER_UTILITY_MODEL", None)
    params = StdioServerParameters(
        command=sys.executable, args=[str(REPO / "cellvoyager/execution/claude.py"), "mcp-server"],
        env=env, cwd=str(tmp_path),
    )

    async def scenario():
        errlog = open(tmp_path / "mcp_server.log", "w")  # pytest's captured stderr has no fileno
        async with stdio_client(params, errlog=errlog) as (read, write):
            async with ClientSession(read, write) as client:
                await client.initialize()

                async def call(name, **kw):
                    res = await asyncio.wait_for(client.call_tool(name, kw), timeout=60)
                    assert not getattr(res, "is_error", getattr(res, "isError", False)), res
                    return json.loads(res.content[0].text)

                stop.write_text("1")
                gui_answers("__FINISH__")
                first = await call("use_notebook", notebook_path=str(nb_path))
                cells = nbf.read(str(nb_path), as_version=4).cells
                again = await call("pause_for_user_review")
                stop.write_text("1")
                gui_answers("use UMAP")
                insert = await call("insert_cell", index=None, cell_type="markdown", source="## new")
                return first, cells, again, insert

    try:
        first, cells, again, insert = asyncio.run(scenario())
    except Exception as e:
        if "kernel" in str(e).lower():
            pytest.skip(f"Jupyter kernel unavailable: {e}")
        raise
    assert first["ok"] and first["setup_ok"] and first["resumed_after_pause"]
    assert first["user_feedback"] == "__FINISH__"
    assert cells[1].outputs and cells[2].source.startswith("# Analysis Plan")  # setup + plan before pausing
    assert again["already_reviewed"] and again["user_feedback"] == "__FINISH__"
    assert insert["ok"] is False and insert["not_performed"] and insert["user_feedback"] == "use UMAP"
    assert len(nbf.read(str(nb_path), as_version=4).cells) == len(cells)
    assert kinds == ["forced", "forced"]


# ----- Legacy executor ----------------------------------------------------------------------------


def _legacy_executor(tmp_path):
    from cellvoyager.execution.legacy import IdeaExecutor

    llm = SimpleNamespace(spec=SimpleNamespace(id="ollama/fake", supports_image_input=False))
    return IdeaExecutor(
        hypothesis_generator=None, llm=llm, model_name=None, prompt_dir=str(REPO / "cellvoyager/prompts"),
        coding_guidelines="", coding_system_prompt="", adata_summary="", paper_summary="",
        logger=_stub_logger(), h5ad_path="x.h5ad", output_dir=str(tmp_path), analysis_name="t",
    )


def test_legacy_long_silent_cell_then_failing_cell(tmp_path):
    ex = _legacy_executor(tmp_path)
    if not ex.start_persistent_kernel():
        pytest.skip("Jupyter kernel unavailable")
    ex.IOPUB_POLL_SECONDS = 0.3  # the silent cell outlasts several polls
    try:
        nb = nbf.v4.new_notebook()
        nb.cells.append(nbf.v4.new_code_cell("import time\ntime.sleep(1.5)\nprint('first done')"))
        ok, err, nb = ex.run_last_cell(nb)
        assert ok and err is None
        assert nb.cells[-1].outputs[0]["text"].strip() == "first done"

        nb.cells.append(nbf.v4.new_code_cell("print('second')\n1/0"))
        ok, err, nb = ex.run_last_cell(nb)
        assert ok is False and err.startswith("ZeroDivisionError")
        assert [o["output_type"] for o in nb.cells[-1].outputs] == ["stream", "error"]
    finally:
        ex.stop_persistent_kernel()


def test_legacy_execute_idea_saves_notebook_and_stops_kernel_on_error(tmp_path, monkeypatch):
    ex = _legacy_executor(tmp_path)
    started = {}
    real_start = ex.start_persistent_kernel

    def start():
        ok = real_start()
        started["km"] = ex.kernel_manager
        return ok

    def boom(*a, **k):
        raise RuntimeError("model refused")

    monkeypatch.setattr(ex, "start_persistent_kernel", start)
    monkeypatch.setattr(ex, "interpret_results", boom)
    monkeypatch.setattr(
        ex, "create_initial_notebook",
        lambda h: nbf.v4.new_notebook(cells=[nbf.v4.new_markdown_cell(h), nbf.v4.new_code_cell("x = 1")]),
    )
    analysis = {"hypothesis": "H", "analysis_plan": ["s1"], "first_step_code": "print(1)", "code_description": "d"}
    raised = None
    try:
        ex.execute_idea(analysis, "", 0)
    except RuntimeError as e:
        raised = e
    if started.get("km") is None:
        pytest.skip("Jupyter kernel unavailable")
    assert raised is not None and "model refused" in str(raised)
    assert ex.kernel_manager is None and not started["km"].is_alive()
    saved = nbf.read(str(tmp_path / "t_analysis_1.ipynb"), as_version=4)
    assert saved.cells[-1].source == "print(1)" and saved.cells[-1].outputs


# ----- CLI ---------------------------------------------------------------------------------------


@pytest.fixture
def cli(monkeypatch):
    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    return importlib.import_module("run_cellvoyager")


@pytest.mark.parametrize("flag", ["--num-analyses", "--max-iterations", "--max-fix-attempts",
                                  "--intervene-every", "--max-turns"])
@pytest.mark.parametrize("value", ["0", "-2", "abc"])
def test_cli_rejects_non_positive_ints(cli, flag, value, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main([flag, value])
    assert exc.value.code == 2
    assert flag in capsys.readouterr().err


def test_cli_accepts_legacy_jupyter_flags_but_hides_them(cli):
    parser = cli.build_parser()
    args = parser.parse_args(["--jupyter-port", "8888", "--no-auto-start-jupyter", "--max-turns", "5"])
    assert args.max_turns == 5
    help_text = parser.format_help()
    assert "--jupyter-port" not in help_text and "--no-auto-start-jupyter" not in help_text


def test_cli_writes_run_status_on_failure(cli, tmp_path):
    out = tmp_path / "run"
    assert cli.main(["--h5ad-path", str(tmp_path / "missing.h5ad"), "--output-dir", str(out)]) == 1
    status = json.loads((out / ".run_status.json").read_text())
    assert status["exit_code"] == 1 and "H5AD file not found" in status["error"]
    assert isinstance(status["finished_at"], float)

    resume_dir = tmp_path / "old_run"
    resume_dir.mkdir()
    assert cli.main(["--resume", "--resume-output-dir", str(resume_dir)]) == 1
    status = json.loads((resume_dir / ".run_status.json").read_text())
    assert status["exit_code"] == 1 and "run config" in status["error"]
