# The GUI and the ML code meet at one function

FiberSight (`fibersight/`) and the ML research code (`ml/`) are owned by different people and move at different speeds, so they meet at exactly one function: `fibersight/pipeline.py::run_pipeline`. `fibersight/` imports `ml/` only inside `pipeline.py`, and `ml/` never imports `fibersight/`. This let the whole GUI be built and tested against a stub that returns dummy data while the model was still changing, and it means a change to the ML internals only has to keep the `run_pipeline` contract (docs/SPEC.md §6) intact.

## Consequences

- The GUI's result types (`PipelineResult`, `StageResult`, …) are owned by the seam, not by `ml/`. `run_pipeline` maps the ML output into them (docs/SPEC.md §6), so the GUI doesn't change when the ML internals do.
- `run_pipeline` runs in a worker thread and must not import `nicegui` or touch the UI.
