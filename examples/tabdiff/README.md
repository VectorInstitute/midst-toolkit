# TabDiff examples

Runnable reference flows for TabDiff in the MIDST toolkit. Run commands from the repository root.

| Example | What it shows |
| --- | --- |
| [`magic/`](magic/README.md) | Train TabDiff on the UCI Magic gamma telescope table, write synthetic samples, and optionally score them with naive alpha precision, beta coverage, and authenticity. |

The vendored package at `src/midst_toolkit/models/tabdiff/` keeps its own dataset workflow (`download_dataset.py`, the `Info` metadata files, and the environment files) for the other datasets. These examples are the reference for how a run is configured, checkpointed, and recorded.
