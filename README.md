# MLPipelineHolder

**MLPipelineHolder is a straightforward framework for reproducible machine-learning experimentation in Jupyter notebooks. It helps you progressively turn mature parts of an exploratory workflow into stable pipeline stages, while keeping configurations, hyperparameters, and pipeline structure flexible and easy to change and inspect.**

I originally developed MLPipelineHolder for my own quantitative investing experiments because I found that the available alternatives were either more complex than I needed or not quite flexible enough for active experimentation.

If you have similar concerns to mine, however, MLPipelineHolder may be worth trying. It is designed to be adopted at almost any stage of experimentation without requiring you to rebuild your workflow from scratch. In many cases, an existing notebook can be converted into a pipeline-managed structure in less than 30 minutes while keeping most of its original organisation and logic.

The idea is not to force an exploratory notebook into a rigid workflow, but to let you progressively turn the parts that have become mature into stable pipeline stages while keeping configurations, hyperparameters, functions, and pipeline structure easy to experiment with and change.

To support this flexibility, the built-in inspection feature (v0.4.1+) makes MLPipelineHolder easy to verify: users can examine how each node resolves its inputs, validate its execution, and confirm its behaviour conveniently.

## Installation

Install from [PyPI](https://pypi.org/project/mlpipelineholder/):

```bash
pip install mlpipelineholder
```

Install optional integrations as needed:

```bash
pip install "mlpipelineholder[dataframe]"
pip install "mlpipelineholder[torch]"
pip install "mlpipelineholder[rich]"
pip install "mlpipelineholder[memory]"
pip install "mlpipelineholder[optuna]"
pip install "mlpipelineholder[all]"
```

Extras can be combined in a single install. For example, to add DataFrame
and PyTorch support together:

```bash
pip install "mlpipelineholder[dataframe,torch]"
```

Each extra adds:

- `dataframe`: pandas, PyArrow, and Dask DataFrame support
- `torch`: PyTorch model, tensor, and optimiser persistence
- `rich`: Rich-rendered console tracebacks (console tracebacks fall back to plain stdlib text when Rich is not installed)
- `memory`: `psutil`-based memory profiling logs (useful when you utilise disk-backed features)
- `optuna`: support SQLite-backed Optuna `Study` artifacts and pickle-backed `BaseSampler` artifacts
- `all`: all optional features listed above (**recommended**)

The core package requires Python 3.11 or later and includes `termcolor` and NumPy.

## At a glance

### Key features

MLPipelineHolder organises workflows into explicit execution blocks and nested child pipelines while keeping their runtime structure easy to inspect and modify. It helps you:

- Organise data flows and manage variables, configurations, outputs, and dependencies through clearly defined scopes. (use `strict_mode` to make it even safer)
- Build a pipeline around your existing Jupyter notebook in a straightforward way while retaining most of its original structure and logic.
- Reduce RAM usage by storing large artifacts on disk without sacrificing pipeline usability. Enable `memory_saving_mode` to release objects that are no longer needed (more effective when used together with `save_to_disk`).
- Store arbitrary experiment objects in pipeline-managed storage, with logs and results recorded through the built-in logger and persisted alongside the pipeline.
- Run a registered function or expression with temporary input overrides, inspect its resolved arguments, and explore alternative scenarios without committing the results or invalidating the pipeline.
- Explore a read-only, interactive function graph with `show_graph("block_name")`, or use `graph_model("block_name")` for source-only provenance data without running functions, gates, or loading disk artifacts. Add plain-text node descriptions to blocks and atoms, and navigate the root execution order with Previous/Next node buttons.
- Use a root-level random seed to control randomness across NumPy, PyTorch, and other supported frameworks, while automatic and manual snapshots help ensure consistent, reproducible pipeline execution.

### Example notebook

Please refer to the [example notebook](https://githubtocolab.com/XiaokaiCui/MLPipelineHolder/blob/master/examples/comprehensive_pipeline.ipynb) to see the details.

## Fastest way to start: Convert Your Existing Notebook with AI

You can use an AI coding assistant to convert an existing Jupyter notebook into an MLPipelineHolder-managed workflow. You do not need to learn the entire MLPipelineHolder API beforehand.

**How to get started:**

1. Copy the prompt below into your preferred AI assistant.
2. Attach your `.ipynb` or `.py` file, or provide an accessible notebook URL.
3. Answer the workflow-specific questions raised by the AI.
4. Review the proposed pipeline structure and converted code.

**Recommended:** Upload your notebook directly as an `.ipynb` or `.py` file for the most reliable results.

Google Colab and other hosted notebook links are also supported when your AI assistant has the necessary access capabilities.

If your AI assistant cannot retrieve the conversion guide, download [PIPELINE_CREATOR_SKILL.md](https://raw.githubusercontent.com/XiaokaiCui/MLPipelineHolder/master/PIPELINE_CREATOR_SKILL.md) and attach it directly to your conversation.

### Low-pressure onboarding workflow

You do not need a perfect prompt or complete answers. Responses such as "not sure", "suggest for me", or "use sensible defaults" are fine.

The agent will inspect your code, propose a scope plan and likely disk-backed outputs, and ask only a short batch of blocking or high-impact questions.

### Recommended prompt template

Copy and paste this prompt, filling in what you can:

```text
I have a Jupyter notebook for data modelling or analysis that I want to convert into a pipeline-managed notebook using MLPipelineHolder.

**Repository:**
https://github.com/XiaokaiCui/MLPipelineHolder

**Conversion guide:**
https://raw.githubusercontent.com/XiaokaiCui/MLPipelineHolder/master/PIPELINE_CREATOR_SKILL.md

Please read the full conversion guide first, consult the repository and API documentation as needed, and follow the guide to convert my notebook.

If your initial retrieval method fails, try other available methods before concluding that a source is inaccessible. Note that `.ipynb` files are JSON documents and can be downloaded and parsed directly if the document reader does not support them.

If you still cannot access the required materials, ask me to upload them rather than proceeding based on assumptions.

## Workflow Details and Conversion

I may provide additional requirements or preferences. Where unspecified, use your judgement and choose sensible defaults.

Inspect my notebook first and determine:

- Pipeline structure, including whether to create a new pipeline or extend an existing one.
- Shared and local configurations, values and prefixes.
- Large objects, disk-backed storage and memory settings.
- Save/reload requirements, callable definitions and external dependencies.

Infer what you can from the notebook. Ask only necessary questions whose answers would materially affect the conversion and cannot be reliably inferred.

When asking questions, assume I have no prior knowledge of MLPipelineHolder. Use plain language, briefly explain relevant library concepts or design choices where necessary, and recommend suitable defaults. Group necessary questions into one short batch.

If everything is sufficiently clear, proceed directly without presenting a preliminary plan or asking for approval.

Preserve the original notebook's behaviour and modelling logic unless otherwise requested. Verify API usage against the repository documentation or implementation.

## Expected Output

1. **Converted Code:** Complete, usable code in one code block or a single downloadable `.py` or `.ipynb` file.
2. **Pipeline Structure:** A concise overview of the hierarchy, main stages and important configuration and data-flow decisions.
3. **Important Notes:** Significant assumptions, changes, limitations and memory or persistence considerations, where relevant.
4. **Usage and Verification:** Brief instructions for running and verifying the pipeline. Clearly state what has and has not been tested.

Keep the output focused on what is useful for understanding, running and maintaining the converted pipeline. Avoid unnecessary details, exhaustive manifests and repetition.

I will now provide my notebook/code.
```

## API reference

The full public API is documented in a standalone reference page:

- [docs/api_reference.html](https://mlpipelineholder.readthedocs.io/en/latest/api_reference.html) — complete documentation of every public class, function, decorator, exception, and data model in the package. It is a local, self-contained HTML file (no external dependencies) and can be opened directly in any browser.
  
It covers:

- main classes: `PipelineHolder` (the legacy `PipelineHandler` name is an alias for the same class), `ExecutionBlock`, `GateBlock`, `PipelineLogger`
- functions and decorators: `pipeline_resolving`, `rename_args`
- exceptions: `PipelineError`, `RegistrationError`, `ResolutionError`, `ExecutionError`, `PersistenceError`
- data models in `mlpipelineholder.core.models` (e.g. `ArtifactRecord`, `RunRecord`, function/expression/block registrations, runtime value and callable references)
