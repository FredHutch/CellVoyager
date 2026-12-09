# Tutorial: explore a COVID-19 dataset with CellVoyager

This tutorial runs CellVoyager on the COVID-19 dataset from [Wilk et al. 2020](https://www.nature.com/articles/s41591-020-0944-y), the paper's own case study. You'll install CellVoyager, set up a model, download the data, launch the web interface, enter the dataset's context, and steer the agent while it builds an analysis notebook.

It uses Claude Sonnet 5.5 on Amazon Bedrock for both of CellVoyager's jobs: planning the analysis and running it in the notebook. [Other providers](#other-providers) shows what to change for the Anthropic API or Ollama. Allow about 30 minutes: most of it is the 1.7 GB download and the agent's run.

## What you need

- macOS or Linux, with `git` and `curl`
- About 16 GB of RAM: the notebook kernel uses about 7 GB once the dataset is loaded
- About 2 GB of free disk space for the dataset
- [uv](https://docs.astral.sh/uv/), or conda (see the [README](../README.md#installation))
- An AWS account where Amazon Bedrock can use Claude Sonnet 5.5, and credentials for it (see [step 2](#2-set-up-amazon-bedrock)). Bedrock bills the model calls to that account.

## 1. Install CellVoyager

If you don't have uv yet, install it (or use `brew install uv`):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then clone the repository and install its dependencies:

```bash
git clone https://github.com/FredHutch/CellVoyager.git
cd CellVoyager
uv sync
```

`uv sync` creates a `.venv` folder with Python 3.12 and the exact package versions in `uv.lock`. You don't need to activate it: `uv run <command>` runs a command inside it. The rest of this tutorial runs from the `CellVoyager` folder.

## 2. Set up Amazon Bedrock

CellVoyager calls Claude Sonnet 5.5 through its US cross-region inference profile, `us.anthropic.claude-sonnet-5-5`, which lets Bedrock serve each request from whichever US region has capacity. If your account can't use the model yet, ask your AWS administrator for access to it.

### Choose how to authenticate

CellVoyager uses the standard AWS credential chain, so any of these works. Use the one your organization uses:

| Method | What to put in `.env` |
|---|---|
| An AWS CLI profile: IAM Identity Center (SSO), or access keys in `~/.aws/credentials` | `AWS_PROFILE=my-bedrock-profile` |
| A Bedrock API key | `AWS_BEARER_TOKEN_BEDROCK=...` |
| Access keys (add `AWS_SESSION_TOKEN` for temporary keys) | `AWS_ACCESS_KEY_ID=...` and `AWS_SECRET_ACCESS_KEY=...` |

For an SSO profile, sign in first, and again whenever the session expires:

```bash
aws sso login --profile my-bedrock-profile
```

The README's [AWS credentials for Bedrock](../README.md#aws-credentials-for-bedrock) section covers each method in more detail, including instance and container roles.

### Create `.env`

Create a file named `.env` in the `CellVoyager` folder. With an AWS CLI profile it holds three lines; replace `my-bedrock-profile` with your profile's name and `us-west-2` with the region you use for Bedrock:

```dotenv
CELLVOYAGER_MODEL=bedrock/us.anthropic.claude-sonnet-5-5
AWS_PROFILE=my-bedrock-profile
AWS_REGION=us-west-2
```

With a Bedrock API key or access keys, replace the `AWS_PROFILE` line with the lines from the table above.

CellVoyager reads `.env` at startup. `CELLVOYAGER_MODEL` becomes the default model for both jobs. `.env` is git-ignored, so your credentials never end up in a commit.

### Check that the model answers

```bash
uv run --env-file .env python -c "import boto3; r = boto3.client('bedrock-runtime').converse(modelId='us.anthropic.claude-sonnet-5-5', messages=[{'role': 'user', 'content': [{'text': 'Reply with one word: ready'}]}]); print(r['output']['message']['content'][0]['text'])"
```

It prints `Ready` after a few seconds. If it prints an error instead, see [Troubleshooting](#troubleshooting).

### Other providers

To run the tutorial on another provider, use one of these `.env` files instead. Everything else stays the same.

| Provider | `.env` |
|---|---|
| Anthropic API | `ANTHROPIC_API_KEY=sk-ant-...` (the default model is Claude Sonnet 5.5, so nothing else is needed) |
| Another Bedrock model | `CELLVOYAGER_MODEL=bedrock/<model ID>`, for example `bedrock/us.anthropic.claude-opus-5-5`, plus the same AWS settings |
| Ollama | `CELLVOYAGER_MODEL=ollama/<model>` and `OLLAMA_HOST=http://localhost:11434`, after `ollama pull <model>` (for Ollama cloud models, run `ollama signin` first) |

The model that runs the analysis drives a coding agent through tool calls, so it needs to be a strong model with tool-calling support; small local models may struggle with it. The README's [Models and providers](../README.md#models-and-providers) section lists every option, including OpenAI and OpenAI-compatible servers.

## 3. Download the dataset

```bash
curl -o example/covid19.h5ad "https://hosted-matrices-prod.s3-us-west-2.amazonaws.com/Single_cell_atlas_of_peripheral_immune_response_to_SARS_CoV_2_infection-25/Single_cell_atlas_of_peripheral_immune_response_to_SARS_CoV_2_infection.h5ad"
```

The file is 1.7 GB (1,680,490,384 bytes). Check that it opens:

```bash
uv run python -c "import anndata; print(anndata.read_h5ad('example/covid19.h5ad', backed='r'))"
```

It should print `AnnData object with n_obs × n_vars = 44721 × 26361` followed by the metadata columns.

### About the dataset

Seq-Well single-cell RNA-seq of peripheral blood mononuclear cells (PBMCs): 44,721 cells from 8 blood samples of 7 hospitalized COVID-19 patients and 6 healthy controls. Two samples (`C1 A` and `C1 B`) come from the same patient. Among the COVID-19 samples, 4 are from patients on mechanical ventilation and 4 are not.

The columns the agent uses most are in `adata.obs`:

| Column | Contents |
|---|---|
| `Status` | `COVID` or `Healthy` |
| `Ventilated` | `Vent`, `NonVent` or `Healthy` |
| `Admission` | `ICU`, `Floor` or `N/A` |
| `Donor_full` | Sample ID (14 samples) |
| `Sex`, `DPS`, `DTF` | Sex and clinical timing |
| `cell_type_coarse` | 13 cell types, e.g. `CD14 Monocyte`, `CD4 T`, `CD8 T`, `B`, `NK`, `PB` (plasmablasts) |
| `cell_type_fine` | 20 subtypes |
| `seurat_clusters`, `singler` | Clusters and automated SingleR labels |
| `nCount_RNA`, `nFeature_RNA`, `percent_mt` | Quality-control metrics |
| `IFN1`, `HLA1` | Per-cell module scores |

## 4. Start the web interface

```bash
uv run streamlit run gui/app.py
```

Your browser opens at http://localhost:8501 (open it yourself if it doesn't). Leave this terminal running; press Ctrl+C in it when you're done to stop the app.

## 5. Fill in the home screen

### Sidebar

1. **Dataset**: drag `example/covid19.h5ad` onto the uploader, or click it and pick the file. The 1.7 GB upload takes a moment. The app copies it into `gui_uploads/`; delete old uploads there when you no longer need them.
2. **Context**: leave **Structured fields** selected to type the context into the main area (Option A below), or choose **Upload summary file** to use a ready-made file (Option B).
3. **Run Configuration**:
   - **Analysis name**: `covid19` (the default). Results go to `outputs/covid19_gui_<date>_<time>/`.
   - **Analyses**: `1`.
   - **Max steps per analysis**: `3` for a quick first run (the default is 5). You can extend an analysis later.
4. **Agent Behavior**: keep **Interactive mode** on with **Intervene every N steps** at `1`, so the agent pauses after each step for your feedback. Turn on **Notify when ready for feedback** if you want a sound at each pause.
5. **Models**: **Hypothesis generation model** shows `bedrock/us.anthropic.claude-sonnet-5-5`, taken from your `.env`. Leave **Execution model** at **Same as hypothesis model**. Below the models, the sidebar shows what it will use and checks your AWS credentials:

   ```text
   Hypothesis: Amazon Bedrock (Converse) · us.anthropic.claude-sonnet-5-5
   Execution: Amazon Bedrock (Converse) · us.anthropic.claude-sonnet-5-5
   AWS credentials: IAM Identity Center (SSO), profile 'my-bedrock-profile'
   ```

   A red error here means the credentials don't work yet; it says how to fix it (see also [Troubleshooting](#troubleshooting)).

### Option A: structured fields

Paste these into the fields in the main area. Only the Dataset Summary is required.

**Dataset Summary**

```text
PBMCs profiled by Seq-Well single-cell RNA-seq (Wilk et al. 2020, Nature Medicine): 44,721 cells x 26,361 genes from 8 blood samples of 7 hospitalized COVID-19 patients (some ventilated / in the ICU) and 6 healthy controls. Key adata.obs columns: Status (COVID / Healthy), Donor_full (sample ID), Ventilated (Vent / NonVent / Healthy), Admission (ICU / Floor / N/A), Sex, DPS and DTF (clinical timing), cell_type_coarse (13 types, e.g. CD14 Monocyte, CD4 T, CD8 T, B, NK, plasmablasts, RBC), cell_type_fine (20 subtypes), seurat_clusters, singler labels, QC metrics (nCount_RNA, nFeature_RNA, percent_mt), and per-cell IFN1 and HLA1 scores.
```

**Past analyses tried** (tells the agent what the paper already found, so it looks for something new)

```text
The paper already reported: loss of several innate immune subsets (gamma-delta T cells, pDCs, cDCs, CD16 monocytes, NK cells) and more plasmablasts in COVID-19; a developing-neutrophil population in ventilated patients; HLA class II downregulation in monocytes; little TNF/IL6/IL1B expression by peripheral immune cells; and cell-type-specific interferon-stimulated gene signatures.
```

**Directions to focus on**

```text
Compare ventilated vs non-ventilated patients within each cell type, and look for biology beyond the paper's findings.
```

**Additional biological background**: leave it empty, or add anything you know that the agent should consider.

### Option B: upload the summary file

Choose **Upload summary file** under **Context** and upload `example/covid19_summary.txt`. It summarizes the paper's biological background, its analyses and the dataset, in the format described in [`cellvoyager/prompts/summarization.txt`](../cellvoyager/prompts/summarization.txt). The command line uses the same file by default.

Its last two paragraphs propose hypotheses about inflammatory signaling between monocytes and T cells (TNF, IL1B and IL6 and their receptors), so they steer the agent toward that topic. Use Option A if you'd rather let the agent choose.

### Run

When the sidebar shows **✅ Ready to run**, click **▶ Run analysis**.

## 6. Watch it run

The analysis page opens. Before the first notebook appears, a ⏳ status line shows what the agent is doing and how long the run has taken:

1. Reading the dataset's metadata: a few seconds.
2. Generating the analysis plan: the model drafts a hypothesis and a step-by-step plan, critiques it, and revises it. This takes a few minutes, and nothing else changes on the page meanwhile.
3. Starting the notebook: the agent starts a Jupyter kernel and loads the dataset into it, which takes about a minute.

Expand **📋 Output log** at the top of the page to see the run's log as it goes.

The notebook then appears and grows as the agent works. It starts with the hypothesis and the analysis plan. Each step adds a short summary of what the step does, the code, its output and figures, and the agent's interpretation, including whether it changes the rest of the plan.

While a step runs, the sidebar shows **⏹ Stop Analysis**, which pauses the agent at the next safe point. Don't use **← Home** to pause: going Home stops the run, so the app asks you to confirm first.

## 7. Steer the agent at each pause

After each step the agent pauses, and the sidebar shows a **💬 Feedback for the agent** box with three actions:

- **Continue Analysis** sends your feedback (or nothing) and runs the next step.
- **Edit Analysis** lets you edit the notebook and run your own code before continuing.
- **Finish Analysis** tells the agent to write a final summary in the next step and stop.

### Feedback to try

Read the step's interpretation, then type feedback like this and click **Continue Analysis**:

```text
C1 A and C1 B are two samples from the same patient. For donor-level statistics, average them into one patient so the Vent-vs-NonVent comparison isn't pseudo-replicated.
```

```text
With only 4 vs 4 patients, report effect sizes with confidence intervals alongside p-values, and say clearly which results are exploratory.
```

```text
Seq-Well data is sparse: before scoring a gene set, show how many cells detect each gene per cell type, and drop genes detected in under 1% of cells.
```

```text
Check whether days since symptom onset (DPS) or sex differ between ventilated and non-ventilated patients, since that could confound the comparison.
```

Adapt them to what the agent actually did: feedback works best when it refers to the step you just read.

### Chat with the agent

The **💬 Chat with Agent** panel answers questions about the notebook without changing the run. For example:

- "Why did you choose this hypothesis?"
- "Which findings so far are new, and which repeat Wilk et al.?"
- "What would you need to see in the next step to support the hypothesis?"

### Run your own code

Click **Edit Analysis**. Under the last cell, click **Insert Code Below**, enter this, and click **▶ Run Code Cell**:

```python
adata.obs.groupby(["Donor_full", "Status", "Ventilated"], observed=True).size()
```

It prints the number of cells per sample and group. Your code runs in the same kernel as the agent's, so it can use the agent's variables (`adata` here), and the agent sees your cells when it continues. Click **Continue Analysis** when you're done.

## 8. Results

When the analysis reaches its last step, or after you click **Finish Analysis**, the agent writes a **Final summary of findings** cell, and the page says the analysis is complete.

Everything is in `outputs/covid19_gui_<date>_<time>/`:

| File | Contents |
|---|---|
| `covid19_analysis_1.ipynb` | The notebook, with code, outputs, figures and interpretations |
| `claude_execution.log` | The execution agent's full transcript |
| `covid19_paper.txt` | The context you entered |
| `.run_status.json` | How the run ended (`"exit_code": 0` when it succeeded) |

To open the notebook in JupyterLab with the project's packages (so you can re-run cells):

```bash
uv run --with jupyterlab jupyter lab outputs/
```

To come back to an analysis later, use **Past Runs** on the home screen: **View / Continue →** reopens a run, restores its kernel by re-running the notebook, and lets you keep extending it.

### An example run

Each run is different, because the agent chooses its own hypothesis. In one 2-step run with the Option A context:

- Hypothesis: ventilated patients show T-cell exhaustion and reduced cytotoxic function, beyond the interferon and innate immune changes the paper described.
- Step 1 compared cell-type proportions per sample across healthy, non-ventilated and ventilated groups. No cell type differed between ventilated and non-ventilated patients after multiple-testing correction; the COVID-vs-healthy differences matched the paper's. The agent concluded the comparison was underpowered and chose CD8 T cells as the main compartment, keeping NK cells as a secondary one after feedback.
- Step 2 scored exhaustion and cytotoxicity gene sets and found no difference between ventilated and non-ventilated patients in any compartment, so the final summary reported the hypothesis as not supported.

## 9. The same run from the command line

The command line uses `example/covid19.h5ad` and `example/covid19_summary.txt` by default (Option B's context), and the model from your `.env`:

```bash
uv run python run_cellvoyager.py --num-analyses 1 --max-iterations 3 --interactive
```

With `--interactive`, the run pauses after each step and prints the notebook's path. You can open and edit the notebook, then type feedback at the `>` prompt, or press Enter to continue without feedback. Between analyses it also accepts `/extend [note]` to keep working on the current analysis and `/stop` to end the run. `uv run python run_cellvoyager.py --help` lists every option.

## Troubleshooting

**The page shows only the ⏳ status for several minutes.** That's the planning phase, which makes three model calls before the notebook exists. Expand **📋 Output log** to confirm the run is still going; "🚀 Generated Initial Analysis Plan" means planning is done.

**The sidebar or the run reports that the AWS SSO login has expired.** Run `aws sso login --profile my-bedrock-profile` (with your profile's name), then reload the page. SSO sessions expire, so you'll need this again from time to time.

**The sidebar says a profile could not be found.** `AWS_PROFILE` in `.env` must match a profile name in `~/.aws/config` or `~/.aws/credentials`; `aws configure list-profiles` lists them.

**The check in step 2 or the run fails with `AccessDeniedException`.** Your credentials work, but the account or role isn't allowed to use Claude Sonnet 5.5 on Bedrock. Ask your AWS administrator for access to the model and its `us.anthropic.claude-sonnet-5-5` inference profile.

**Requests fail with `ThrottlingException`.** Bedrock limits how many requests and tokens an account can use per minute. Wait a few minutes and try again; if it keeps happening, ask your AWS administrator about the account's Bedrock quotas for the model.

**The kernel dies while loading the dataset.** The machine ran out of memory: the dataset needs about 7 GB once loaded. Close other applications or use a machine with more RAM.

**A run stops with an error partway through.** Check `claude_execution.log` and the output log for the cause. The partial notebook is kept, and **View / Continue →** under **Past Runs** can resume it.
