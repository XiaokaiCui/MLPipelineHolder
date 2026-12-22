# Pipeline Creator Skill

Use this guide when helping a user convert an existing Jupyter notebook into a workflow managed by `MLPipelineHolder`.

Preserve the notebook's intended behaviour, outputs and user-facing functionality while introducing clear pipeline scopes, explicit dependencies and reproducible stages. Prefer the simplest structure that meets the workflow's needs. Assume the user has no prior knowledge of MLPipelineHolder; make routine technical decisions on their behalf.

This is a conversion playbook, not an API reference. Consult `README.md`, `docs/api_reference.html` and implementation source as needed to verify API usage.

## 1. Inspect Before Converting

- Inspect the complete notebook, including helper functions, hidden globals, execution order, external dependencies, side effects and expected outputs.
- Identify all intended outputs and side effects, including plots, interactive widgets, displayed tables, printed summaries and exported files. Trace each intended output to its executable source cell or function, including implicit notebook display (last-expression results and automatically rendered figures). Do not overlook operations simply because they produce no values consumed by later stages.
- Inspect actual callable signatures. Never guess parameter names.
- Identify configurations, direct inputs, produced outputs, temporary state and dependencies, including mutable objects and shared references.
- Identify shared and workflow-specific logic, repeated workflows, and potential memory and persistence requirements.
- Determine whether to create a new pipeline or extend an existing one.

If retrieval fails, try other available methods. A notebook is a JSON document and can be downloaded and parsed directly. If essential source material remains inaccessible, ask the user to provide it rather than guessing.

Infer what you reasonably can and use sensible defaults for routine decisions. Ask only questions whose answers materially affect the conversion and cannot be reliably inferred. Use plain language, briefly explain relevant library concepts where necessary, recommend defaults and group necessary questions into one short batch. Do not repeat questions already answered.

If everything is sufficiently clear, proceed directly without requesting approval of a preliminary plan.

## 2. Choose the Delivery Format

Neither format is universally preferred. If the user has not already specified a preference, include this plain-language choice in the same short batch of questions:

> Would you prefer a Jupyter notebook (.ipynb) that keeps your original sections and cells, so you can run and inspect each step separately, or a Python script (.py) that combines your workflow into a single pipeline you can run all at once?

- **Cell-preserving notebook (.ipynb):** retain the original narrative and interactive workflow. Use the pipeline to manage dependencies, configuration, inputs and outputs, while executing the corresponding stages in individual notebook cells.
- **Consolidated script (.py):** organise the original logic into a complete pipeline definition, with `pipeline.run_all()` as the normal entry point for automation or repeated end-to-end runs.

Use the chosen format; do not ask again or deliver both unless requested. Choose notebook-first when the user explicitly wants to keep the notebook structure and original interactive experience. Recommend a script for unattended execution; explain the choice if the user delegates it.

## 3. Design the Pipeline

Determine the hierarchy, shared and local ownership, stage types, execution priorities, inputs, outputs, naming, prefixes, and memory and persistence requirements before implementation.

Choose stage boundaries based on meaningful computational steps, dependencies and rerun requirements rather than assuming one execution block per cell. Keep detailed planning internal unless user input is required. Provide only a concise structural overview in the final response.

### Cell-preserving notebook strategy

For the notebook format, use the original notebook as the layout template, not a script split into arbitrary cells.

- Preserve the original markdown, headings, explanations, cell types, order and logical cell boundaries. Keep useful cell metadata and comments where practical. Leave installation, imports and reusable definitions in their appropriate cells; add pipeline setup and registrations to the relevant existing cells or a clearly labelled minimal setup cell when necessary.
- Replace each original computational cell with the corresponding `pipeline.run_block("stage")` call, or multiple ordered calls if that cell contains dependent stages. Use full nested paths such as `pipeline.run_block("forecast_7", "train")` for child stages. Register all needed upstream producers before consumers; ensure each cell's prerequisites have run when the user executes cells from top to bottom.
- Keep all original visible results at their original logical cells: tables, printed diagnostics, line charts, heatmaps, widget displays, model training information, comparisons and file exports. Do not gather outputs into the setup cell or the final cell. Suppress a distracting `RunRecord` representation (for example with a trailing semicolon) without suppressing the actual outputs. Stage functions must explicitly render anything previously displayed implicitly by the notebook.
- Keep the original execution order across the entire hierarchy, not just within each child. For example, cross-workflow comparison and display stages should run after all their required branches, at the original evaluation cells. Keep each workflow's local settings in its child; place shared comparison logic in a scope that can resolve the upstream branch outputs.
- Avoid introducing notebook globals as an alternative dependency store. Read pipeline-managed outputs with `get_value(...)` if a user-facing cell needs them, and keep input mappings explicit. Do not disable invalidation to make manual cell execution appear to work.
- `run_block(...)` executes only the selected node and invalidates results from its priority onward; earlier committed prerequisites must be available. Explain that rerunning an earlier cell may require rerunning following cells in order, or using `run_from(...)`. For a read-only re-display of existing results, use the display helper on committed inputs when appropriate rather than invalidating downstream work unnecessarily.
- Clear stale execution counts and outputs unless deliberately retaining them with clear provenance. The converted notebook should generate its own results when run. Preserve markdown summaries as original narrative, not as verified new results.

For the consolidated script format, group reusable computation into functions and meaningful stages, preserve all required outputs in the normal `run_all()` path, and provide a single runnable entry point.

## 4. Build with Safe Defaults

Always create a new root with strict mode:

```python
pipeline = PipelineHolder(..., strict_mode=True)
```

Strict mode turns unsafe registrations into immediate `RegistrationError`s. Register upstream producers before downstream consumers so their outputs are already declared; producers do not need to run before downstream registration. Attached children inherit strict mode from the root.

A registered function receives pipeline values only through `param_mapping`, registered `args_lst`/`kwargs_dct` helpers, or automatic `logger` injection. Every other unmapped parameter uses its callable default; an unmapped required parameter fails at execution instead of implicitly resolving a same-named config, output, constant or runtime override.

- Put shared preparation and shared outputs on the parent pipeline. Put workflow-only config, constants and outputs on the child, using consistent workflow-local prefixes.
- Attach children before registering consumers that depend on parent configuration or outputs.
- Functions inside one `ExecutionBlock` run in parallel; dependent functions must use separate blocks.
- Integer priority groups represent alternatives: priorities `5.1` and `5.2` belong to group `5`, and only one alternative executes. `run_until("target")` includes the named target, selecting it instead of other alternatives in its group.
- Use `set_constant_value` for direct notebook inputs and `get_constant_value` to read them. Use `get_value` for produced outputs.
- Pipeline configuration must be a dict or a fields-only dataclass whose field values are picklable. Put non-picklable direct inputs in constants instead.
- Preserve mutable state, in-place updates and shared references. Verify that separating related objects (such as a model and its optimiser) does not break their relationships. Keep tightly coupled operations together when necessary.

When extending an existing pipeline, inspect its existing structure and settings rather than assuming they can be changed safely.

## 5. Choose the Simplest Stage Type

- **Direct constant:** existing input data or a user-controlled direct value stored with `set_constant_value`.
- **Expression:** one simple assignment or print/logger call registered with `register_expression`.
- **Function block:** a normal function registered with `register_function`; prefer importable functions when restart safety matters.
- **Atom child:** one reusable function that should appear as a child pipeline. Atom children are structurally immutable after creation.
- **Wrapper:** use only when needed to expose dependencies, return outputs, manage state or satisfy registration requirements.

For function stages:

- Use actual callable parameter names in `param_mapping`.
- Mapping a parameter to literal `None` is supported.
- A parameter named `logger` is injected automatically; do not map or wrap it.
- Use `register_args` and `register_kwargs` only for real variadic inputs.

Keep expressions short. They support one assignment or one print/logger call. Put imports in `define_expression_runtime`; direct callback lambdas passed to a call are supported, but standalone lambdas are not. Use a normal function for comprehensions, definitions, unpacking or multiple statements.

Reuse original notebook functions wherever practical. Preserve calculations, transformations, model architecture, hyperparameters, random seeds, training behaviour and output semantics. Do not silently redesign the computational logic. Explain necessary behavioural changes and seek clarification when their consequences are significant.

Preserve original visualisations, interactive widgets and other user-facing outputs, including their timing and default display behaviour. Do not silently remove, replace or disable them. Retaining function definitions is not sufficient: register and execute the calls that produce each intended output as part of the normal pipeline run, even when no later stage consumes them.

- Use explicit display/render calls when moving notebook cells into functions (e.g. `display(...)`, `plt.show()`, or `fig.show(...)` as appropriate). Reproduce implicit notebook table displays and initialise any required renderer or widget manager.
- Keep integrated plotting where appropriate; use dedicated display stages at the corresponding point in the workflow when useful. Make it possible to regenerate visualisations from existing results without retraining or recalculating expensive stages, while respecting rerun invalidation semantics.
- Preserve interactivity, callbacks and their required data after stage execution, including across subsequent stages and memory cleanup. Avoid relying on mutable notebook globals; retain explicit callback state for each displayed widget. Do not persist live UI handles unnecessarily.
- An optional headless or no-plot mode may be useful, but must not disable original outputs by default. If the execution environment cannot reproduce a display or interaction, explain the limitation and provide a suitable alternative.

## 6. Add Disk and Memory Features Deliberately

Assess memory requirements using available evidence: object types, expected dimensions, lifetimes, reuse frequency and recomputation cost. Distinguish estimates from measurements.

Prefer in-memory outputs and default memory settings unless the notebook or user requirements justify otherwise. Consider RAM usage, disk I/O, recomputation cost and object compatibility. Ask only when the trade-off is consequential and the user's preference cannot be inferred; explain it in plain language and recommend a default.

- Use `save_to_disk` only for outputs declared by the corresponding stage.
- Use `set_constant_value(..., to_disk=True)` for a large direct input when disk storage is justified.
- Enable `memory_saving_mode` or `memory_profile_logging` when appropriate to the workflow and consistent with user requirements.
- Use `overridden_outputs` only when successive stages intentionally replace the same large output. The target must be an existing globally upstream block or atom declaring the same output; alternatives in the same integer priority group cannot point to each other.

For partial reruns through subsequent stages, use `run_from(...)` directly, including nested paths. For cell-by-cell execution use `run_block(...)` as described above. Earlier producers remain available, the target may consume its previous output, and later producers stay hidden until they rerun; do not manually reconstruct upstream state.

For read-only debugging, use `graph_model(...)` or `show_graph(...)`. Graph construction never executes gates or functions or loads artifact values. Designed source follows registration; Actual previews what node inspection resolves from currently committed state, or reports Unavailable. The graph includes no value metadata in this version.

## 7. Plan for Save and Load

Importable functions restore by import path. Notebook-only runtime functions must exist under the same `__main__` name before loading. Saved projects contain pipeline data and callable references, not source code, installed packages or an environment snapshot.

When persistence is required, identify external state such as model checkpoints, data files, database connections, environment variables and third-party training state. Do not assume that saving the pipeline saves these dependencies. Ensure the proposed save/load workflow restores the state the user needs and disclose external requirements.

When restart safety is required, save to a non-overlapping path with `save_pipeline(...)`. Normal saves use `cleanup="auto"` to remove obsolete framework-generated artifact generations and orphaned child trees; use `cleanup="none"` only when the user explicitly wants those old generated files retained.

Loading requires explicit trust acknowledgement: use `load_pipeline(..., trust_project=True)` or `load_project(..., trust_project=True)` only for a self-created or fully trusted project. `load_pipeline(...)` attempts to recover placeholder outputs by rerunning their producers by default. Mention placeholder and dataclass recovery only when the workflow contains non-picklable values or depends on that behaviour.

## 8. Verify and Deliver

Before returning the conversion, check that:

- Callable signatures, parameter mappings and output declarations match the actual API; every required input resolves from an explicitly mapped config, constant or upstream output, registered variadic inputs, automatic logger injection or a callable default, as applicable.
- Dependencies, execution priorities, naming and pipeline scopes are consistent; dependent functions are in separate blocks.
- Expressions use supported syntax and required runtime imports.
- Original computational logic and important state relationships are preserved.
- Audit the source notebook against the converted execution path: every intended computational, visual, interactive, informational and external output must have an actual reachable producer at the appropriate stage, including plots and widgets enabled during normal execution. Verify plots are displayed and widget callbacks work where feasible; identify outputs not reproduced or tested.
- Memory and persistence settings match the workflow's requirements.
- For a cell-preserving notebook, compare the original and converted cell sequence and markdown. Verify every original executable cell has its corresponding stage call(s) or retained setup/definition, and every visible output is produced at the matching cell. Check that the calls, including nested ones, follow global dependency and priority order and that individual-cell reruns are explained.
- For a consolidated script, verify that its single `run_all()` entry point reaches all intended stages and displays/exports.

Where the environment permits, test registration, full execution, partial reruns and save/load when relevant. Compare important outputs against the original notebook where practical. Clearly distinguish actual test results from static checks and untested expectations. Do not claim successful execution or persistence without testing them.

Provide:

1. **Converted File:** One complete, usable file in the selected format: a cell-preserving `.ipynb` or a consolidated `.py`. Do not split code into pieces the user must assemble manually. For a notebook, make the intended execution order and setup clear within the notebook itself.
2. **Pipeline Structure:** A concise overview of the hierarchy, main stages and important design decisions.
3. **Important Notes:** Significant assumptions, behavioural changes, unresolved issues, limitations and memory or persistence considerations, where relevant.
4. **Usage and Verification:** Brief instructions for running, rerunning and verifying the pipeline, including what has and has not been tested.

Keep the output focused on understanding, running and maintaining the converted pipeline. Avoid exhaustive manifests, duplicated information and unnecessary explanations.