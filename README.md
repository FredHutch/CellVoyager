<div align="center">
<img src="gui/assets/logo.jpeg" alt="CellVoyager Logo" width="700">
</div>

CellVoyager is an AI agent that explores single-cell RNA-seq datasets. Given an AnnData (`.h5ad`) file and a summary of the study behind it, it proposes hypotheses and new analyses, runs them step by step as Jupyter notebooks, and interprets the results. You can steer it interactively as it goes.

This is a fork of [zou-group/CellVoyager](https://github.com/zou-group/CellVoyager) with multi-provider LLM support (OpenAI, Anthropic, AWS Bedrock, Ollama and compatible endpoints).

New to CellVoyager? The [tutorial](docs/tutorial.md) walks through a complete run on the example COVID-19 dataset: installing, setting up a model, downloading the data, what to enter in each field, and steering the agent.

# Installation

CellVoyager needs Python 3.12 or later. Install it with uv (recommended), conda or pip.

**uv** ([install uv](https://docs.astral.sh/uv/getting-started/installation/)):

```bash
git clone https://github.com/FredHutch/CellVoyager.git
cd CellVoyager
uv sync
```

`uv sync` creates `.venv` with Python 3.12 and the exact versions in `uv.lock`. Run the commands in this README through it by prefixing them with `uv run` (for example `uv run streamlit run gui/app.py`), or activate it first with `source .venv/bin/activate` and run them as written.

**conda** (Python 3.12, from conda-forge):

```bash
git clone https://github.com/FredHutch/CellVoyager.git
cd CellVoyager
conda env create -f environment.yml
conda activate CellVoyager
```

**pip**, in a Python 3.12+ virtual environment: `pip install -r requirements.txt` installs the same pinned versions as `uv.lock`.

The dependencies are declared in `pyproject.toml` (uv and pip) and `environment.yml` (conda), and a test checks that the two match. After changing them, run `uv lock` and `uv export --format requirements-txt --no-hashes --no-dev -o requirements.txt`.

The Claude execution agent runs through the Claude Agent SDK, which the environment installs and which bundles the Claude Code CLI, so there's nothing else to install.

## Credentials

CellVoyager can use OpenAI, Anthropic, AWS Bedrock, Ollama, Moonshot and any OpenAI- or Anthropic-compatible server (see [Models and providers](#models-and-providers)). Set credentials only for the providers you use, either in your shell or in a `.env` file in the project root. The CLI and the GUI load `.env` automatically, and it is git-ignored.

With no model options, CellVoyager uses `anthropic/claude-sonnet-5-5` for everything, so the default setup only needs `ANTHROPIC_API_KEY`. To use a different default model, set `CELLVOYAGER_MODEL` (and optionally `CELLVOYAGER_EXECUTION_MODEL`); the CLI uses them when you don't pass `--model-name` / `--execution-model`, and the GUI preselects them. This `.env` lists the settings for every provider; uncomment the ones you need:

```dotenv
# Default models (optional; any provider/model string)
# CELLVOYAGER_MODEL=ollama/deepseek-v4.1-flash:cloud
# CELLVOYAGER_EXECUTION_MODEL=ollama/glm-5.3-flash:cloud

# Anthropic API (the default models)
ANTHROPIC_API_KEY=sk-ant-...

# OpenAI API
# OPENAI_API_KEY=sk-...

# AWS Bedrock: choose one way to authenticate (details in "AWS credentials for Bedrock")
# 1. a named profile: SSO (run `aws sso login --profile NAME` first) or keys in ~/.aws/credentials
# AWS_PROFILE=my-bedrock-profile
# AWS_REGION=us-west-2
# 2. a Bedrock API key
# AWS_BEARER_TOKEN_BEDROCK=...
# 3. access keys; add AWS_SESSION_TOKEN for temporary keys
# AWS_ACCESS_KEY_ID=...
# AWS_SECRET_ACCESS_KEY=...
# AWS_SESSION_TOKEN=...

# Ollama: no key needed for a local server
# OLLAMA_HOST=http://localhost:11434
# OLLAMA_API_KEY=...   (only when OLLAMA_HOST points at https://ollama.com)

# Moonshot / Kimi
# MOONSHOT_API_KEY=...

# Any OpenAI-compatible server (vLLM, LM Studio, llama.cpp, LiteLLM proxy, OpenRouter, Azure OpenAI v1, ...)
# OPENAI_COMPATIBLE_BASE_URL=http://localhost:8000/v1
# OPENAI_COMPATIBLE_API_KEY=...

# Gateways or proxies in front of the OpenAI or Anthropic API
# OPENAI_BASE_URL=https://gateway.example.com/v1
# ANTHROPIC_BASE_URL=https://gateway.example.com
# ANTHROPIC_AUTH_TOKEN=...   (bearer token, if your gateway uses one instead of an API key)
```

Before a run starts, the CLI and the GUI check that every model the run will use has credentials, and show which provider and endpoint each one will use. For Bedrock they also verify the AWS credentials and say which ones will be used. A missing key or an expired login is reported with the fix instead of failing partway through a run.

To run the test suite (it doesn't call any model APIs, so no keys are needed):

```bash
uv run pytest tests
```

With conda or pip, run `pytest tests` in the activated environment.

# Models and providers

CellVoyager uses a model for several roles. Each one is set with a `provider/model` string:

| Role | CLI flag | Default |
|---|---|---|
| Hypothesis generation and critique | `--model-name` (`--base-url`) | `anthropic/claude-sonnet-5-5` |
| Code execution | `--execution-model` (`--execution-base-url`) | the hypothesis model if it can drive the execution agent (always, with `--execution-mode legacy`); otherwise Claude Sonnet 5.5: on Bedrock (`bedrock/<prefix>.anthropic.claude-sonnet-5-5`, with the hypothesis model's region prefix, or one derived from `AWS_REGION`) for a Bedrock hypothesis model, else `anthropic/claude-sonnet-5-5` |
| DeepResearch background (`--deepresearch`) | `--research-model` | `$DEEP_RESEARCH_MODEL` if set; else the hypothesis model if it's on the Anthropic API; else `openai/gpt-6.2-astra` if the hypothesis model is on the OpenAI API or `OPENAI_API_KEY` is set; else `anthropic/claude-sonnet-5-5` if an Anthropic key is set; otherwise the step is skipped |
| Progress summaries and notebook chat in the GUI | `--utility-model` | the hypothesis model |

| Provider prefix | What it talks to | Configuration |
|---|---|---|
| `anthropic/` | Claude API (Messages API), or any Anthropic-compatible server | `ANTHROPIC_API_KEY` (or `ANTHROPIC_AUTH_TOKEN`), optional `ANTHROPIC_BASE_URL` |
| `openai/` | OpenAI API (Responses API) | `OPENAI_API_KEY`, optional `OPENAI_BASE_URL` |
| `bedrock/` | Amazon Bedrock. `anthropic.claude-*` IDs use Claude in Amazon Bedrock (bedrock-mantle). Every other ID, such as the `us.`/`global.` inference profiles for Claude and Amazon Ergo, or an ARN, uses the Converse API | Standard AWS credentials (`AWS_PROFILE`, SSO, access keys, instance roles) or `AWS_BEARER_TOKEN_BEDROCK`; `AWS_REGION` |
| `ollama/` | Ollama (local or Ollama cloud models) | `OLLAMA_HOST` (default `http://localhost:11434`), optional `OLLAMA_API_KEY` (for ollama.com) |
| `moonshot/` | Moonshot / Kimi | `MOONSHOT_API_KEY`, optional `MOONSHOT_BASE_URL` |
| `openai-compatible/` | Any OpenAI-compatible server: vLLM, LM Studio, llama.cpp, LiteLLM proxy, OpenRouter, Azure OpenAI v1, ... | `OPENAI_COMPATIBLE_BASE_URL`, optional `OPENAI_COMPATIBLE_API_KEY` |

Bare names still work: `claude-*` → anthropic, `gpt-*`/`chatgpt-*`/`o1*`/`o3*`/`o4*` → openai, `kimi-*`/`moonshot-*` → moonshot, Bedrock model IDs → bedrock.

### AWS credentials for Bedrock

Bedrock calls use the standard AWS credential chain, so any of these work (set them in your shell or in `.env`):

| Method | How |
|---|---|
| Bedrock API key | `AWS_BEARER_TOKEN_BEDROCK=...` |
| Access keys in environment variables | `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, plus `AWS_SESSION_TOKEN` for temporary session keys |
| SSO (IAM Identity Center) profile | `aws sso login --profile NAME`, then `AWS_PROFILE=NAME` |
| Profile with keys in `~/.aws/credentials` | `AWS_PROFILE=NAME`; long-term keys, or temporary keys with `aws_session_token` |
| Other profiles | assume-role (`role_arn` / `source_profile`) and `credential_process` profiles, via `AWS_PROFILE=NAME` |
| No configuration | the `default` profile, or a container or EC2 instance role |

If more than one is set, the first match in the table wins: an API key beats environment keys, and environment keys beat `AWS_PROFILE`. This order is the same for all three Bedrock paths: the Converse API, the Mantle endpoint, and the execution agent. The region comes from `AWS_REGION`, then `AWS_DEFAULT_REGION`, then the profile's `region`. `AWS_SHARED_CREDENTIALS_FILE` and `AWS_CONFIG_FILE` are honored.

Before a run starts, CellVoyager prints which credentials it will use and checks them with a free STS `GetCallerIdentity` call. An expired SSO login, expired temporary keys, revoked keys or a missing profile are reported with the fix instead of failing mid-run. API keys can only be used against Bedrock itself, so they are checked by the first model call. SSO and assumed-role credentials are refreshed automatically during long runs. Temporary keys in environment variables or `~/.aws/credentials` can't be refreshed, so make sure they outlast the run.

The execution agent (the default `claude` execution mode) runs on the Claude Agent SDK, so it needs an endpoint that speaks the Anthropic Messages API: `anthropic/...` (including an Anthropic-compatible server via `--execution-base-url`), `bedrock/<Claude model ID>`, or `ollama/<model>` (Ollama 0.14 or later). For models that only speak the OpenAI API, use `--execution-mode legacy` (CLI only; the GUI always uses the Claude execution agent), which works with every provider. Its plot interpretation step sends images to the execution model; with a text-only model such as Amazon Ergo it interprets the text output instead.

The execution agent needs a model that handles tool calls well. With Ollama and other local servers, use a capable tool-calling model.

The DeepResearch step uses the provider's built-in web search tool, so it needs the OpenAI or Anthropic API. On other providers it is skipped with a warning.

Structured output uses each provider's native JSON-schema mode. If an endpoint doesn't support it (some local servers), CellVoyager asks for JSON in the prompt, validates it, and retries.

Optional environment settings:

| Variable | Effect |
|---|---|
| `CELLVOYAGER_MODEL` | Default hypothesis model (and, through it, the default for the other roles) when `--model-name` isn't given; the GUI preselects it |
| `CELLVOYAGER_EXECUTION_MODEL` | Default execution model when `--execution-model` isn't given; the GUI preselects it |
| `CELLVOYAGER_MAX_OUTPUT_TOKENS` | Output token limit per model call. Default: 64000 for models on the Anthropic Messages API (including Claude on Bedrock) and for Amazon Ergo; other models use the provider's default, which on the OpenAI API is the model's maximum. These requests are streamed, so a long reply doesn't run into the request timeout, and you only pay for the tokens actually generated (thinking included). If a model's own output limit is lower (some older Claude models), CellVoyager uses that limit instead. This setting doesn't apply to the execution agent, which manages its own limits |
| `CELLVOYAGER_REASONING_EFFORT` | Reasoning effort, e.g. `low`, `medium`, `high`, for models that support it |
| `CELLVOYAGER_LLM_TIMEOUT` | Request timeout in seconds (default 600). For streamed requests (Anthropic API, Claude on Bedrock, Converse) it applies to each wait for the next chunk rather than to the whole reply |
| `DEEP_RESEARCH_MODEL` | Model for the DeepResearch step when `--research-model` isn't given |
| `CELLVOYAGER_RESEARCH_EFFORT` | Reasoning effort for the DeepResearch step on OpenAI reasoning models (default `high`) |
| `CELLVOYAGER_OPENAI_API` | `responses` or `chat`: which API to use with OpenAI-style endpoints (default: the Responses API on the public OpenAI API, Chat Completions on other servers) |
| `CELLVOYAGER_CLAUDE_SETTING_SOURCES` | The execution agent ignores your personal Claude Code settings unless this is set, e.g. `user,project` |
| `CELLVOYAGER_ANTHROPIC_FALLBACKS` | Set to `0` to turn off refusal fallbacks (below) |

On the Claude API, refusal fallbacks are on for Opus 5.5, Opus 5, Sonnet 5.5 and the Fable 5.1/5.2 models: the API retries a declined request on a fallback model.

## Examples

Anthropic API (the default):

```bash
python run_cellvoyager.py --h5ad-path data.h5ad --paper-path summary.txt
```

Amazon Bedrock, using Claude for everything (a `us.` cross-region inference profile; `anthropic.claude-sonnet-5-5` would use the Mantle endpoint instead, where your account has access to it):

```bash
export AWS_PROFILE=my-bedrock-profile AWS_REGION=us-west-2
python run_cellvoyager.py --model-name bedrock/us.anthropic.claude-sonnet-5-5 --h5ad-path data.h5ad --paper-path summary.txt
```

Amazon Ergo on Bedrock for hypotheses. Ergo has no Anthropic Messages API, so it can't run the Claude execution agent; execution defaults to Claude Sonnet 5.5 on Bedrock with the same region prefix (`us.` here):

```bash
python run_cellvoyager.py --model-name bedrock/us.amazon.ergo-1.0 --h5ad-path data.h5ad --paper-path summary.txt
```

Ergo for everything, using the legacy executor. Ergo takes text only, so results are interpreted from text output rather than plots:

```bash
python run_cellvoyager.py --execution-mode legacy --model-name bedrock/us.amazon.ergo-1.0 \
    --h5ad-path data.h5ad --paper-path summary.txt
```

Ergo is called only through its inference profiles: `us.amazon.ergo-1.0` keeps requests in US regions, and `global.amazon.ergo-1.0` can route to any commercial region. Ergo always reasons; set `CELLVOYAGER_REASONING_EFFORT` (`low` to `max`) to control how much.

Bedrock serves each model on its own set of endpoints, and model access varies by account and region. If an `anthropic.` (Mantle) ID returns "model does not exist", try the model's `us.`/`global.` inference profile ID, which goes through the Converse API (`aws bedrock list-inference-profiles` lists them).

Ollama (local models or Ollama cloud models), for both roles:

```bash
python run_cellvoyager.py --model-name ollama/qwen3-coder --h5ad-path data.h5ad --paper-path summary.txt
```

Pull the model first (`ollama pull qwen3-coder`). Cloud models (names ending in `cloud`, such as `deepseek-v4.1-flash:cloud`) run on ollama.com through your local Ollama server: run `ollama signin` once, then `ollama pull` the model. The [tutorial](docs/tutorial.md) runs the example dataset this way.

vLLM, LM Studio, or a company gateway that speaks the OpenAI API, with the legacy executor:

```bash
python run_cellvoyager.py --execution-mode legacy \
    --model-name openai-compatible/Qwen/Qwen3-32B --base-url http://localhost:8000/v1 \
    --h5ad-path data.h5ad --paper-path summary.txt
```

An Anthropic-compatible gateway for the execution agent:

```bash
python run_cellvoyager.py --execution-model anthropic/claude-sonnet-5-5 \
    --execution-base-url https://llm-gateway.example.com --h5ad-path data.h5ad --paper-path summary.txt
```

# Usage

## GUI (Recommended)

```bash
uv run streamlit run gui/app.py
```

(or `streamlit run gui/app.py` in an activated conda or pip environment). This opens a browser-based interface where you can upload datasets, configure settings, and monitor analyses in real time.

It also simultaneously builds a Jupyter notebook in your `outputs/` folder. Uploaded datasets are saved under `gui_uploads/` (one folder per upload; delete old ones when you no longer need them). Notebook HTML output and chat replies are sanitized before display, so scripts, iframes and `<style>` blocks in them are not rendered.

The GUI always uses the Claude execution agent, so the execution model needs an Anthropic-compatible endpoint (see [Models and providers](#models-and-providers)). To use a model that only speaks the OpenAI API, run the CLI with `--execution-mode legacy`.

### GUI Home Screen

<img width="1881" height="906" alt="image" src="https://github.com/user-attachments/assets/bb78208d-fe36-4b5b-a8f1-4f9eff1fb34e" />


| Input | Description |
|---|---|
| Dataset | Drag and drop a `.h5ad` AnnData file from your computer |
| Context | How you give the agent its context: enter the fields below, or upload one `.txt`/`.md` file holding the dataset summary, past analyses, focus directions and background |
| Dataset Summary | A summary for the dataset you are inputting (e.g. which diseases, tissues, etc. are in the dataset). Required when you enter the fields |
| Past Analyses Tried | Any analyses that you've already conducted and want the agent to build on top of |
| Directions to Focus On | Guides the agent on which general topics you want to explore (e.g. IL-17 pathway genes) |
| Additional Biological Background | Any biological background you think would benefit the agent |
| Analysis Name | The name under which your analysis will be saved in the `outputs/` folder (letters, digits, `.`, `_` and `-` only) |
| Analyses | How many analyses you want the agent to conduct |
| Max steps per analysis | Maximum number of steps for each analysis (can always extend during the analysis if needed) |
| Interactive mode | Pauses every N steps (set with "Intervene every N steps" below the checkbox) for your feedback; recommended to have on. When it's off, the run doesn't pause at all, not even between analyses; the Stop Analysis button still pauses it |
| Notify when ready for feedback | Plays a notification sound when the agent pauses for your feedback. Shown only when Interactive mode is on |
| DeepResearch | Runs a web-search research step (OpenAI or Anthropic API) for extra biological background before idea generation |
| Hypothesis generation model | Model for hypothesis generation and critique. Pick a preset or enter any `provider/model` string (see [Models and providers](#models-and-providers)) |
| Execution model | Model that runs the analysis in the notebook. "Same as hypothesis model" by default (Claude Sonnet 5.5 when the hypothesis model can't drive the execution agent). Needs an Anthropic-compatible endpoint (`anthropic/`, `bedrock/` Claude, `ollama/`); for OpenAI-only models use the CLI with `--execution-mode legacy` |
| Endpoints and extra models | Optional base URLs for the hypothesis and execution models, and the DeepResearch model |

### GUI Interactive Screen

<img width="2982" height="1422" alt="image" src="https://github.com/user-attachments/assets/ece22db1-dcb9-4779-a5ac-51b0301afb51" />


| Input | Description |
|---|---|
| Stop Analysis | Shown while the agent is running. Pauses the analysis at the next safe point so you can give feedback, edit or finish it, then continue from there |
| Feedback for the agent | Any feedback you want to give the agent for its next N steps |
| Continue Analysis | Continues the analysis with any provided feedback |
| Continue to Next Analysis | Shown when the run pauses between analyses. Starts the next analysis (Continue Analysis keeps extending the current one instead) |
| Edit Analysis | Lets you edit, insert, and run code cells while the agent is paused. Run Code Cell runs the cell in the agent's kernel, and Kill stops a running cell. Ideal for manually extending/exploring an agent's analysis. Not offered between analyses |
| Finish Analysis | Instructs the agent to wrap up the analysis and summarize its findings |
| Chat with Agent | Ask questions about an analysis (one chat per analysis). Answers come from the run's utility model (the hypothesis model unless `--utility-model` is set), based on the notebook's contents |


## Terminal

```bash
python run_cellvoyager.py --h5ad-path PATH_TO_H5AD_DATASET \
                          --paper-path PATH_TO_PAPER_SUMMARY \
                          --analysis-name RUN_NAME
```

| Argument | Description |
|---|---|
| `--h5ad-path` | Path to the anndata `.h5ad` file (default: `example/covid19.h5ad`) |
| `--paper-path` | Path to a `.txt` file containing a summary of the paper / biological context (default: `example/covid19_summary.txt`; see [Example](#example) for how to write one) |
| `--analysis-name` | Name for the analysis output directory |
| `--execution-mode` | `claude` (default; the Claude execution agent) or `legacy` (works with every provider) |
| `--model-name` | Hypothesis-generation model as `provider/model` (default: `anthropic/claude-sonnet-5-5`) |
| `--execution-model` | Execution model (default: the hypothesis model when it qualifies) |
| `--base-url`, `--execution-base-url` | Endpoint overrides for the hypothesis and execution models |
| `--research-model`, `--utility-model` | Models for DeepResearch and for GUI summaries/chat |
| `--num-analyses` | Number of analyses to run (default: 1) |
| `--max-iterations` | Max iterations (steps) per analysis (default: 8) |
| `--max-turns N` | Maximum Claude agent turns per analysis (default: derived from `--max-iterations`) |
| `--max-fix-attempts` | Maximum attempts to fix a step that fails (default: 3; legacy execution mode) |
| `--deepresearch` | Run the DeepResearch web-search step (OpenAI or Anthropic API) for extra biological background before generating ideas |
| `--no-self-critique` | Skip the critique-and-revise step for analysis plans |
| `--no-vlm` | Don't use figures: analyses print text results only, and are interpreted from text |
| `--output-home`, `--output-dir` | Where runs are written: `<output-home>/outputs/<name>_<timestamp>/` (default: the current directory), or exactly `--output-dir` |
| `--prompt-dir` | Use your own copy of the prompt templates in `cellvoyager/prompts/` |
| `--no-documentation` | Don't add scanpy function documentation to the critique and fix prompts |
| `--interactive` | Pause every N steps (`--intervene-every N`) for feedback in the terminal; you can edit the notebook in `outputs/<run>/` between steps. It also pauses between analyses: press Enter (optionally with feedback) to continue, `/extend [note]` to keep working on the current analysis, or `/stop` to end the run. Claude execution mode only. |
| `--intervene-every N` | With `--interactive`, how many steps between pauses (default: 1; Claude execution mode only) |
| `--resume --resume-output-dir DIR` | Re-open a finished GUI run: re-run notebook `--resume-analysis-idx N` (default 1) to restore its kernel state, then continue interactively. Claude execution mode only |

Run `python run_cellvoyager.py --help` for the full list of options.

The agent builds a Jupyter notebook in `outputs/<run>/` and updates it as each step runs. The execution agent's full transcript is written to `outputs/<run>/claude_execution.log`, `outputs/<run>/.run_status.json` records the exit status, and the run's prompt and response log goes to `logs/` (set with `--log-home`). If one analysis fails (for example by reaching `--max-turns`), its partial notebook is kept and the run continues with the next analysis.

# Example

We use the COVID-19 case study from [Wilk et al. 2020](https://www.nature.com/articles/s41591-020-0944-y).

Download the `.h5ad` object (about 1.7 GB):

```bash
curl -o example/covid19.h5ad "https://hosted-matrices-prod.s3-us-west-2.amazonaws.com/Single_cell_atlas_of_peripheral_immune_response_to_SARS_CoV_2_infection-25/Single_cell_atlas_of_peripheral_immune_response_to_SARS_CoV_2_infection.h5ad"
```

Then either run the GUI and drag the dataset into it, or run `python run_cellvoyager.py` from the repository root; with no arguments it uses `example/covid19.h5ad` and `example/covid19_summary.txt`. The [tutorial](docs/tutorial.md) covers this run step by step, including the context to enter in the GUI and feedback to try at each pause.

To write a context file (`--paper-path`) for your own dataset from a paper, use [`cellvoyager/prompts/summarization.txt`](cellvoyager/prompts/summarization.txt) as a template: replace `{paper_txt}` with the paper's text and give it to an LLM. It asks for a six-paragraph summary with "Biological background", "Paper's computational analyses" and "Paper's dataset description" sections; `example/covid19_summary.txt` follows that format.

# CellBench

CellBench is the benchmark from the CellVoyager paper: given the background of a published single-cell study, propose the analyses the paper most likely ran; an LLM judge then counts how many match the paper's actual analyses. `CellBench/data/cellbench_50.csv` holds the 50 papers.

The scripts call the OpenAI API directly, so they need `OPENAI_API_KEY` (in your shell or `.env`). The paper used `gpt-4o` and `o3-mini`. `o3-mini` was retired on 2026-10-23, and `gpt-4o` (also the judge model) is scheduled to shut down on 2027-01-14, so exact reproduction of the paper's numbers depends on models that are retired or about to be. Other models can be passed with the arguments below, but the results are then a new measurement rather than a reproduction.

To run base LLMs 3x on CellBench and judge them:

```
cd CellBench
python run_base_llm.py
python run_llm_judge.py
```

To run the agent 3x on CellBench:

```
cd CellBench
python run_agent.py gpt-4o
```

| Script | Arguments |
|---|---|
| `run_base_llm.py` | `--models M [M ...]`: OpenAI models to run (default: `gpt-4o o3-mini`) |
| `run_llm_judge.py` | `--models M [M ...]`: models whose responses to judge (default: `gpt-4o o3-mini`); `--judge-model` (default: `gpt-4o`) |
| `run_agent.py` | `MODEL` (required): OpenAI model for the agent, e.g. `gpt-4o`; `--data-files F [F ...]`: CellBench CSV files with `context` and `analyses_full` columns (default: `data/cellbench_50.csv`); `--judge-model` (default: `gpt-4o`) |

Metrics are printed to stdout and saved in the `responses` and `judged` dirs (results from a non-default judge model get their own file names). `run_agent.py` uses a frozen copy of the agent's analysis overview prompt, `CellBench/prompts/DeepResearch_Analyses.txt`, so later prompt changes don't change the benchmark. Note that the metric printed as "micro average" is the mean of per-paper match rates (usually called a macro-average) and "macro average" is total matches / total analyses (usually called a micro-average); the names are kept for consistency with the paper.
