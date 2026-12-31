# Inputs

JSON format: `{"name":"my_graph","n":3,"edges":[[0,1,2],[1,2,1]]}`. Node labels are integers 0 through n−1. Weights are positive finite numbers; missing edges have zero weight. This example illustrates the format, not an additional experimental dataset.

TXT format: first line `n m`, then `u v weight` (or `u v` for unit weights). The current minimal loader accepts blank edge lines but expects comment-free inputs; ensure the header and edge list agree. Both JSON and TXT use explicit `index_base`: 0 for zero-based labels (default), or 1 for one-based labels. All loaded graphs use zero-based labels internally. Set `index_base` in a training or benchmark configuration. Use separate batches if source files use different indexing conventions. Duplicate edges and self-loops are rejected. The small project intentionally excludes signed-weight instances.
