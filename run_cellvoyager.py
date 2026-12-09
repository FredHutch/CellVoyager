"""
CLI entry point for CellVoyager analysis.
"""
import json
import os
import argparse
import time
from pathlib import Path
from dotenv import load_dotenv
from cellvoyager.llm import DEFAULT_MODEL, LLMConfigError, check_credentials, describe, parse_model_spec
from cellvoyager.llm.spec import (
    default_execution_model,
    default_model,
    describe_aws_auth,
    resolve_execution_spec,
    resolve_research_spec,
)

load_dotenv()

RUN_STATUS_FILE = ".run_status.json"


def positive_int(value: str) -> int:
    """argparse type: an integer >= 1."""
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer (>= 1), got {number}")
    return number


def write_run_status(output_dir, exit_code: int, error) -> None:
    """Write <output_dir>/.run_status.json so the GUI can tell a finished run from a crash."""
    if not output_dir:
        return
    try:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        tmp = out / (RUN_STATUS_FILE + ".tmp")
        tmp.write_text(
            json.dumps({"exit_code": int(exit_code), "error": error, "finished_at": time.time()}),
            encoding="utf-8",
        )
        os.replace(tmp, out / RUN_STATUS_FILE)
    except Exception as e:
        print(f"⚠️  Could not write {RUN_STATUS_FILE} in {output_dir}: {e}")


def _check_models(args, cfg=None) -> int:
    """Validate every model role's spec and credentials before any work starts.
    Returns 0 if usable, 1 after printing the problems."""
    cfg = cfg or {}
    mode = cfg.get("execution_mode", args.execution_mode)
    problems = []
    try:
        hyp = parse_model_spec(cfg.get("model_name") or args.model_name, cfg.get("base_url") or args.base_url)
        roles = {"hypothesis": hyp}
        roles["execution"] = resolve_execution_spec(
            args.execution_model or cfg.get("execution_model"),
            args.execution_base_url or cfg.get("execution_base_url"),
            hyp,
            mode,
        )
        if mode == "claude":
            from cellvoyager.llm.claude_code import claude_code_settings

            claude_code_settings(roles["execution"])
        utility = args.utility_model or cfg.get("utility_model")
        if utility:
            roles["utility"] = parse_model_spec(utility)
        if args.deepresearch or cfg.get("use_deepresearch"):
            research = resolve_research_spec(args.research_model, hyp)
            if research is None:
                print("⚠️  --deepresearch: no OpenAI or Anthropic API model available; the step will be skipped")
            else:
                roles["research"] = research
    except LLMConfigError as e:
        print(f"❌ Error: {e}")
        return 1
    for role, spec in roles.items():
        if role == "execution" and spec.provider == "anthropic" and args.anthropic_api_key:
            continue
        problem = check_credentials(spec, verify=True)
        if problem:
            problems.append(f"{role} model: {problem}")
    if problems:
        for p in problems:
            print(f"❌ Error: {p}")
        return 1
    for role, spec in roles.items():
        print(f"   {role.capitalize()} model: {describe(spec)}")
    if any(spec.provider == "bedrock" for spec in roles.values()):
        print(f"   AWS credentials: {describe_aws_auth()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run CellVoyager analysis agent (v2 with modular execution)")

    # REQUIRED arguments
    parser.add_argument(
        "--h5ad-path",
        default=os.path.join(os.getcwd(), "example/covid19.h5ad"),
        help="Path to the .h5ad file (default: example/covid19.h5ad)",
    )
    parser.add_argument(
        "--paper-path",
        default=os.path.join(os.getcwd(), "example/covid19_summary.txt"),
        help="Path to context summary text file (dataset summary, prior analyses, focus directions, bio background).",
    )
    parser.add_argument(
        "--analysis-name",
        default="covid19",
        help="Name for the analysis (default: covid19)",
    )

    # Execution module selection
    parser.add_argument(
        "--execution-mode",
        choices=["legacy", "claude"],
        default="claude",
        help="Execution module: 'legacy' = IdeaExecutor (programmatic kernel), "
        "'claude' = ClaudeJupyterExecutor (Claude Agent SDK editing a live notebook) (default: claude)",
    )
    parser.add_argument(
        "--anthropic-api-key",
        default=None,
        help="Anthropic API key for the Claude execution agent (default: ANTHROPIC_API_KEY env)",
    )

    # Former Jupyter server options. The claude executor runs its own kernel, so these do
    # nothing; still accepted so existing scripts keep working.
    parser.add_argument("--jupyter-port", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--jupyter-token", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--no-auto-start-jupyter", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--stop-jupyter-on-complete", action="store_true", help=argparse.SUPPRESS)

    # Optional arguments with defaults
    parser.add_argument(
        "--model-name",
        default=default_model(),
        help=(
            "Hypothesis-generation model as provider/model: openai/..., anthropic/..., "
            "bedrock/<Bedrock model ID>, ollama/..., moonshot/..., openai-compatible/... "
            "Bare names like claude-sonnet-5-5 or gpt-6.2-astra also work. "
            f"Default: $CELLVOYAGER_MODEL if set, else {DEFAULT_MODEL} (currently: {default_model()})"
        ),
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Endpoint override for --model-name (e.g. http://localhost:8000/v1 for vLLM, or a gateway URL)",
    )
    parser.add_argument(
        "--execution-model",
        default=default_execution_model(),
        help=(
            "Model for code execution ($CELLVOYAGER_EXECUTION_MODEL if set). "
            "Claude mode needs an Anthropic-compatible endpoint: "
            "anthropic/<model>, bedrock/<Claude model ID>, or ollama/<model>. Legacy mode takes any "
            "provider. Default: --model-name (always in legacy mode; in claude mode when it can drive "
            "the agent). Otherwise Claude Sonnet 5.5 on the same provider (Bedrock) when the hypothesis "
            f"model is on Bedrock, else {DEFAULT_MODEL}"
        ),
    )
    parser.add_argument(
        "--execution-base-url",
        default=None,
        help="Endpoint override for --execution-model (e.g. an Anthropic-compatible gateway)",
    )
    parser.add_argument(
        "--research-model",
        default=None,
        help=(
            "Model for --deepresearch (needs the OpenAI or Anthropic API for web search). "
            "Default: $DEEP_RESEARCH_MODEL if set; else the hypothesis model if it is on the "
            "Anthropic API; else openai/gpt-6.2-astra if the hypothesis model is on the OpenAI API "
            "or OPENAI_API_KEY is set; else anthropic/claude-sonnet-5-5 if ANTHROPIC_API_KEY is set"
        ),
    )
    parser.add_argument(
        "--utility-model",
        default=None,
        help="Model for short progress summaries and notebook chat (default: --model-name)",
    )
    parser.add_argument(
        "--num-analyses",
        type=positive_int,
        default=1,
        help="Number of analyses to run (default: 1)",
    )
    parser.add_argument(
        "--max-iterations",
        type=positive_int,
        default=8,
        help="Maximum iterations (steps) per analysis (default: 8)",
    )
    parser.add_argument(
        "--max-fix-attempts",
        type=positive_int,
        default=3,
        help="Maximum fix attempts per step (default: 3)",
    )
    parser.add_argument(
        "--max-turns",
        type=positive_int,
        default=None,
        metavar="N",
        help="Claude mode: maximum agent turns per analysis "
        "(default: max(60, 30 x --max-iterations); interactive runs use about 10 turns per step)",
    )
    parser.add_argument(
        "--output-home",
        default=".",
        help="Home directory for outputs (default: current directory)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Exact output directory (overrides output-home + timestamp). Used by GUI to track a specific run.",
    )
    parser.add_argument(
        "--log-home",
        default=".",
        help="Home directory for logs (default: current directory)",
    )
    parser.add_argument(
        "--prompt-dir",
        default=None,
        help="Directory containing prompt templates (default: built-in)",
    )

    # Boolean flags
    parser.add_argument(
        "--no-self-critique",
        action="store_true",
        help="Disable self-critique functionality",
    )
    parser.add_argument(
        "--no-vlm",
        action="store_true",
        help="Disable Vision Language Model functionality",
    )
    parser.add_argument(
        "--no-documentation",
        action="store_true",
        help="Disable documentation functionality",
    )
    parser.add_argument(
        "--log-prompts",
        action="store_true",
        help="Enable prompt logging",
    )
    parser.add_argument(
        "--deepresearch",
        action="store_true",
        help="Enable DeepResearch background generation (off by default)",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Interactive mode: agent pauses after each interpretation step. Edit the notebook in Jupyter, then press Enter and optionally type feedback for the agent.",
    )
    parser.add_argument(
        "--intervene-every",
        type=positive_int,
        default=1,
        metavar="N",
        help="When interactive: show edit screen every N steps (default 1 = every step).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume mode: re-run a completed analysis to restore kernel state, then enter interactive mode.",
    )
    parser.add_argument(
        "--resume-output-dir",
        default=None,
        help="Output dir for resume (required when --resume).",
    )
    parser.add_argument(
        "--resume-analysis-idx",
        type=positive_int,
        default=1,
        help="Analysis index (1-based) to resume (default 1).",
    )
    parser.add_argument(
        "--resume-intervene-every",
        type=positive_int,
        default=None,
        help="Override intervene_every for resume (e.g. 999 to run to completion without pausing).",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    # Known output dir for .run_status.json; `status` collects the error and, once the agent
    # exists, its output dir (when --output-dir wasn't given).
    status = {"error": None, "output_dir": args.resume_output_dir if args.resume else args.output_dir}
    exit_code = 1
    try:
        exit_code = _run(args, status)
        return exit_code
    except BaseException as e:
        status["error"] = status["error"] or f"{type(e).__name__}: {e}"
        raise
    finally:
        if exit_code != 0 and not status["error"]:
            status["error"] = f"exited with code {exit_code}"
        write_run_status(status["output_dir"], exit_code, status["error"] if exit_code != 0 else None)


def _fail(status, message: str) -> int:
    print(f"❌ Error: {message}")
    status["error"] = message
    return 1


def _run(args, status) -> int:
    openai_api_key = os.getenv("OPENAI_API_KEY")  # only used by older DeepResearch callers

    # Resume mode: handle separately before normal validation
    if args.resume:
        if not args.resume_output_dir:
            return _fail(status, "--resume-output-dir required when using --resume")
        out_dir = Path(args.resume_output_dir)
        config_path = out_dir / ".run_config.json"
        if not config_path.exists():
            return _fail(status, "No run config found. Run config is created when starting from the GUI.")
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        notebook_path = out_dir / f"{cfg['analysis_name']}_analysis_{args.resume_analysis_idx}.ipynb"
        if not notebook_path.exists():
            return _fail(status, f"Notebook not found: {notebook_path}")
        exec_mode = cfg.get("execution_mode", "claude")
        if exec_mode != "claude":
            return _fail(status, "Resume only supports execution_mode=claude")
        cfg["use_deepresearch"] = False  # resume never re-runs the research step
        if _check_models(args, cfg):
            status["error"] = "Model configuration or credentials check failed (see output above)"
            return 1
        intervene = args.resume_intervene_every if args.resume_intervene_every is not None else cfg.get("intervene_every", 1)
        print("🔄 Resume mode: restoring kernel state, then entering interactive mode...")
        resume_exec_kwargs = {
            "interactive_mode": True,
            "intervene_every": intervene,
            "max_turns": args.max_turns,
        }
        from cellvoyager.agent import AnalysisAgentV2

        agent = AnalysisAgentV2(
            h5ad_path=cfg["h5ad_path"],
            paper_summary_path=cfg["paper_path"],
            openai_api_key=openai_api_key,
            model_name=cfg.get("model_name", args.model_name),
            base_url=cfg.get("base_url") or args.base_url,
            execution_model=args.execution_model or cfg.get("execution_model"),
            execution_base_url=args.execution_base_url or cfg.get("execution_base_url"),
            utility_model=args.utility_model or cfg.get("utility_model"),
            analysis_name=cfg["analysis_name"],
            num_analyses=1,
            max_iterations=cfg.get("max_iterations", args.max_iterations),
            prompt_dir=args.prompt_dir,
            output_home=args.output_home,
            output_dir=str(out_dir),
            log_home=args.log_home,
            use_self_critique=not args.no_self_critique,
            use_VLM=not args.no_vlm,
            use_documentation=not args.no_documentation,
            log_prompts=args.log_prompts,
            max_fix_attempts=args.max_fix_attempts,
            use_deepresearch_background=False,
            execution_mode=exec_mode,
            anthropic_api_key=args.anthropic_api_key,
            **resume_exec_kwargs,
        )
        try:
            agent.run_resume(str(notebook_path), args.resume_analysis_idx - 1)
            print("\n✅ Resume session complete!")
            return 0
        except KeyboardInterrupt:
            print("\n⚠️ Resume interrupted by user")
            status["error"] = "Resume interrupted by user"
            return 1
        except Exception as e:
            print(f"❌ Error during resume: {e}")
            status["error"] = f"Error during resume: {e}"
            return 1

    # Check if required files exist
    if not os.path.exists(args.h5ad_path):
        return _fail(status, f"H5AD file not found: {args.h5ad_path}")

    if not os.path.exists(args.paper_path):
        return _fail(status, f"Paper summary file not found: {args.paper_path}")

    print("🚀 Starting CellVoyager Analysis Agent (v2)")
    print(f"   H5AD file: {args.h5ad_path}")
    print(f"   Paper summary: {args.paper_path}")
    print(f"   Analysis name: {args.analysis_name}")
    if _check_models(args):
        status["error"] = "Model configuration or credentials check failed (see output above)"
        return 1
    print(f"   Number of analyses: {args.num_analyses}")
    print(f"   Max iterations: {args.max_iterations}")
    print(f"   Execution mode: {args.execution_mode}")
    print(f"   Self-critique: {'❌' if args.no_self_critique else '✅'}")
    print(f"   VLM: {'❌' if args.no_vlm else '✅'}")
    print(f"   Documentation: {'❌' if args.no_documentation else '✅'}")
    if args.execution_mode == "claude":
        from cellvoyager.execution.claude import default_max_turns

        print(f"   Interactive mode: {'✅' if args.interactive else '❌'}")
        print(f"   Max agent turns per analysis: {args.max_turns or default_max_turns(args.max_iterations)}")
    print()

    # Execution kwargs for Claude mode
    execution_kwargs = {}
    if args.execution_mode == "claude":
        execution_kwargs = {
            "interactive_mode": args.interactive,
            "intervene_every": args.intervene_every,
            "max_turns": args.max_turns,
        }

    from cellvoyager.agent import AnalysisAgentV2

    agent = AnalysisAgentV2(
        h5ad_path=args.h5ad_path,
        paper_summary_path=args.paper_path,
        openai_api_key=openai_api_key,
        model_name=args.model_name,
        base_url=args.base_url,
        execution_model=args.execution_model,
        execution_base_url=args.execution_base_url,
        research_model=args.research_model,
        utility_model=args.utility_model,
        analysis_name=args.analysis_name,
        num_analyses=args.num_analyses,
        max_iterations=args.max_iterations,
        prompt_dir=args.prompt_dir,
        output_home=args.output_home,
        output_dir=args.output_dir,
        log_home=args.log_home,
        use_self_critique=not args.no_self_critique,
        use_VLM=not args.no_vlm,
        use_documentation=not args.no_documentation,
        log_prompts=args.log_prompts,
        max_fix_attempts=args.max_fix_attempts,
        use_deepresearch_background=args.deepresearch,
        execution_mode=args.execution_mode,
        anthropic_api_key=args.anthropic_api_key,
        **execution_kwargs,
    )
    status["output_dir"] = status["output_dir"] or agent.output_dir

    try:
        print("🔬 Running analyses...")
        agent.run()
        print("\n✅ Analysis complete!")
        return 0
    except KeyboardInterrupt:
        print("\n⚠️ Analysis interrupted by user")
        status["error"] = "Analysis interrupted by user"
        return 1
    except Exception as e:
        print(f"❌ Error during analysis: {e}")
        status["error"] = f"Error during analysis: {e}"
        return 1


if __name__ == "__main__":
    exit(main())
