# Results

Local runs create new directories; hardware batches resume existing checkpoints.

Local: `config.json`, `graph.json`, `parameters.json` (reusable angles), `history.json`, `history.csv`, `circuit.qasm`, `counts.json`, `metrics.json`.
Remote: `job.json`, `circuit.qasm`, provider job identifier, `provider_result.json`, `raw_counts.json`, normalized `counts.json`, `metrics.json`, and compiled circuit/resource data where the provider exposes them. Quantum Inspire also stores a serialized job for later retrieval.

Use `plot` after evaluation to create figures. Only publish actual completed runs, with appropriate provider/device provenance. Do not publish account credentials or private job metadata without checking it first.

Batch: `benchmark.json`, `plan.json` and `summary.csv` in the batch root; each graph/depth/seed subdirectory contains the usual local run artifacts. Summary rows are written after each completed run. A failure is recorded before the batch exits. Use `plot --run` on an individual run to generate figures.

Hardware batch: `batch.json`, `summary.csv`, `aggregate.csv` and `jobs/` with a checkpoint for every circuit.
