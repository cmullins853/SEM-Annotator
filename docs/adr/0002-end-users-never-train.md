# End users never train; training has its own environment

FiberSight is plug-and-play for researchers with no command-line experience: it ships pre-trained weights in `weights/` and only runs inference and measurement. Training is done by the model developers on Compute Canada through `ml/batch-run.sh`, which installs from the cluster's own wheelhouse on Python 3.12 rather than from `uv.lock` (Python 3.13).

## Consequences

- There are two dependency sets on purpose. A dependency added for training must work in both the `train` extra of `pyproject.toml` and the cluster job; don't "fix" `batch-run.sh` to use `uv.lock`.
- The GUI never exposes training controls, and the app treats missing weights as a disabled Run button, not as something the user can produce themselves.
