# QAOA for Weighted Max-Cut

**Gate-level implementation · PennyLane & Qiskit · Quafu-SQC & Quantum Inspire**

A small, reproducible quantum optimization project. It implements the Quantum Approximate Optimization Algorithm (QAOA) for positive-weight graph partitioning, using explicit cost and mixer gates, classical optimization, finite-shot measurement, and exact classical validation for small graphs. The project supports two independent training workflows: local simulation and hardware-in-the-loop QAOA. The legacy frozen-parameter measurement workflow remains available as a separate experiment.

**Status:** implementation provided; classical/offline checks are documented in `docs/verification.md`. No quantum experiment or remote job was executed when packaging this repository. No result files or claims of quantum advantage are included.

## 1. Project design

```mermaid
flowchart TD
    A[Graph input] --> C[Custom QAOA circuit]
    C --> D[PennyLane Lightning]
    C --> E[Qiskit Aer]
    D --> F[Adagrad or QNG]
    E --> G[Adam or p=1 grid search]
    F --> H[Frozen parameters]
    G --> H
    H --> I[Local finite-shot simulation]
    C --> Q[Independent hardware SPSA]
    Q --> J[Quafu-SQC OpenQASM 2]
    Q --> K[Quantum Inspire Qiskit provider]
    J --> Q
    K --> Q
    I --> L[Canonical measurement counts]
    J --> L
    K --> L
    L --> M[Exact reference and evaluation]
```

| Layer | Module |
|---|---|
| Problem formulation | `problem.py`: graph input, weighted cut, brute force |
| Ansatz | `circuit.py`: PennyLane gates, Qiskit gates, portable measured OpenQASM 2 |
| Local optimization | `backends/pennylane.py`, `backends/qiskit.py` |
| Remote execution | `backends/quafu_sqc.py`, `backends/quantum_inspire.py`, `hardware.py` |
| Independent QPU optimization | `qpu_train.py` (SPSA, measured objective, durable task IDs) |
| CI-QuBe selection | `ciqube.py`, `configs/ciqube/experiment.json` |
| Evaluation | `metrics.py`, `plotting.py` |
| Reproducibility and orchestration | `workflow.py`, `benchmark.py`, `io.py`, `cli.py`, `configs/` |

The quantum engines are SDK-provided. There is **no custom NumPy quantum simulator**; NumPy is used only for classical numerical processing and optimization. Use `qpu-train` for independent hardware-in-the-loop optimization. The original `hardware-benchmark` command is retained for frozen-parameter evaluation only; it is not part of the independent QPU training pipeline. See [independent QPU experiments](docs/independent_qpu.md).

## 2. Mathematical Formulation

### 2.1. Max-Cut and Hamiltonian Mapping

Given an undirected weighted graph $G=(V,E)$ with $n=|V|$,
the Max-Cut problem is formulated as

$$
x^*=\arg\max_{x\in\{0,1\}^n}C(x),
$$

where

$$
C(x)=\sum_{(i,j)\in E}w_{ij}(x_i+x_j-2x_ix_j).
$$

The equivalent QUBO formulation is

$$
C(x)=x^TQx,\qquad Q=D-W,
$$

where $W$ is the weighted adjacency matrix and
$D=\operatorname{diag}(W\mathbf{1})$ is the degree matrix.

Under the transformation $x_i=(1-z_i)/2$,
the objective becomes

$$
C(z)=\frac{1}{2}\sum_{(i,j)\in E}w_{ij}(1-z_iz_j).
$$

Replacing $z_i$ with the Pauli-Z operator gives
the cost Hamiltonian

$$
H_C=\frac{1}{2}\sum_{(i,j)\in E}w_{ij}(I-Z_iZ_j).
$$

### 2.2. QAOA

The mixer Hamiltonian is defined as

$$
H_M=\sum_{i=1}^{n}X_i.
$$

Starting from the uniform superposition, the QAOA
ansatz is constructed using $p$ alternating layers:

$$
|\psi(\gamma,\beta)\rangle=
\prod_{k=p}^{1}
e^{-i\beta_kH_M}
e^{-i\gamma_kH_C}
|+\rangle^{\otimes n}.
$$

Up to a global phase, the corresponding unitaries are

$$
U_C(\gamma)=
\prod_{(i,j)\in E}R_{ZZ}(-\gamma w_{ij}),
$$

$$
U_M(\beta)=\prod_{i=1}^{n}R_X(2\beta).
$$

The variational parameters are optimized by minimizing

$$
\mathcal{L}(\gamma,\beta)=
-\langle\psi(\gamma,\beta)|H_C|\psi(\gamma,\beta)\rangle.
$$

The optimized circuit is measured in the computational
basis to obtain candidate Max-Cut solutions.

## 3. Install

Use Python **3.12** as the recommended common environment; run commands from the repository root. Separate virtual environments are recommended for the two hardware SDKs to prevent dependency conflicts. The version ranges express API targets, not an environment lock verified here.

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m qaoa_wmaxcut --help
```

The package can also be installed with individual extras: `pip install -e ".[pennylane,plots]"` or `pip install -e ".[qiskit,plots]"`. Use `python -m pip check` after installing. See [hardware instructions](docs/hardware.md) for provider-specific environments and login.

## 4. Local execution

### Validate the implementations

```bash
python -m pytest -q
python -m qaoa_wmaxcut validate --graph data/notebook6.json --p 1
```

`validate` compares the complete analytic distributions and expected cuts from the two SDKs at identical parameters. It is a correctness check, not a performance benchmark.

### Train and sample

```bash
python -m qaoa_wmaxcut train --config configs/pennylane.json --out results/pl_demo
python -m qaoa_wmaxcut train --config configs/qiskit.json --out results/aer_demo
python -m qaoa_wmaxcut plot --run results/pl_demo
```

The `configs/` folder also contains QNG and p=1 grid-search configurations. Edit `graph`, `index_base`, `p`, `steps`, `seed`, `learning_rate`, `training_shots` and final `shots` as needed. `training_shots: null` uses the analytic simulator expectation; set an integer for finite-shot training. Analytic training is the recommended default for central finite difference because finite-shot noise can dominate a small epsilon. The original optimizers and initialization options are retained; the current PennyLane Adagrad configuration uses `p=4`; the other starter configurations use `p=1`.

Each run saves a parameter checkpoint with the graph and exact angle convention, history, counts, metrics and OpenQASM. A new output directory is required. To change depth, copy/edit a configuration rather than changing source code.

### Batch benchmark

The notebooks demonstrate one graph at a time. To evaluate multiple input files, use the same `train()` workflow through the benchmark CLI. Edit `configs/benchmark.json`:

```json
{
  "base_config": "configs/pennylane.json",
  "data_dir": "data",
  "pattern": "*.json",
  "index_base": 0,
  "depths": [1, 2, 3, 4],
  "seeds": [42, 43, 44]
}
```

`base_config` supplies the framework, optimizer, initialization, training settings and shot budget. The benchmark overrides only the graph, index base, depth and seed. Paths are relative to the repository root. For a batch of one-based TXT graphs, use `"pattern": "*.txt"` and `"index_base": 1`. Files selected in a batch must share the same indexing convention. Select `configs/qiskit.json` instead for Qiskit; grid search requires `depths: [1]`.

```bash
# Check the plan without training or creating an output directory.
python -m qaoa_wmaxcut benchmark --config configs/benchmark.json --out results/batch_pl --dry-run

# Run the planned local experiments sequentially.
python -m qaoa_wmaxcut benchmark --config configs/benchmark.json --out results/batch_pl
```

The example plans 2 graphs × 4 depths × 3 seeds = 24 independent runs. This is a suggested configuration, not a completed experiment. Change the lists to control the workload.

```text
results/batch_pl/
├── benchmark.json
├── plan.json
├── summary.csv
├── atlas49/
│   └── p_1/
│       └── seed_42/
│           ├── config.json
│           ├── parameters.json
│           ├── metrics.json
│           └── ...
└── ...
```

Each run saves the same artifacts as single-graph training. `summary.csv` records graph size, framework, depth, seed, shot counts, exact optimum, cut metrics, success probability, runtime and run directory. Inputs are checked before training; if a run fails, the batch stops and its error plus all previous completed rows are retained in the CSV. Existing output directories are never overwritten. Use a new output directory for a separate batch. The legacy frozen-parameter hardware benchmark can consume these checkpoints. Independent `qpu-train` runs do not consume them. The optional `benchmark --resume` flag preserves completed simulator runs.

### Evaluate a single frozen checkpoint on another simulator

```bash
python -m qaoa_wmaxcut sample --params results/pl_demo/parameters.json --framework qiskit --shots 1024 --seed 43 --out results/aer_frozen
```

This uses the same graph and angles as the PennyLane run. Independent optimizer runs are not equivalent to this controlled backend comparison.

## 5. Hardware execution

Supported paths:

| Provider | Interface | Circuit compilation | Execution |
|---|---|---|---|
| [Quafu-SQC (BAQIS)](https://quafu-sqc.baqis.ac.cn/home) | `quafusqc`, `from quafu import Task` | Provider-side compilation of OpenQASM 2 | Explicit task submit and later retrieve |
| [Quantum Inspire](https://www.quantum-inspire.com/) | `qiskit-quantuminspire` | Qiskit transpile for selected backend | Explicit submit, serialized job, later retrieve |

Run [03_Hardware_Execution.ipynb](notebooks/03_Hardware_Execution.ipynb) for direct notebook execution, or see [the hardware guide](docs/hardware.md) for equivalent CLI commands. Backend names and device availability are discovered from each account, not hard-coded. A target classified as `qpu` must be verified in the provider portal; selecting a remote emulator is not hardware execution. The CLI records the user's target classification, not independent proof of hardware access.

The legacy `hardware-benchmark` uses the same simulator checkpoints on both providers. For full independent QPU optimization, use `qpu-train` instead (see [independent QPU experiments](docs/independent_qpu.md)). The notebook separates Quafu and Quantum Inspire execution; comparison is optional. The CLI uses `hardware-benchmark prepare`, `submit`, `fetch`, and `compare`. Job IDs and results are persisted per circuit; `fetch` polls until completion without a total timeout. `--poll-interval` controls the interval between requests.

The measurement convention is `q[i] -> c[i]`. Qiskit Aer, Quantum Inspire through Qiskit, and Quafu-SQC raw counts use `c[n-1]...c[0]`; the adapters normalize to `x[0]...x[n-1]` before evaluation. PennyLane samples already use wire order. See [hardware instructions](docs/hardware.md).

## 6. Data and evaluation

See [data provenance](data/README.md).

| Quantity | Meaning |
|---|---|
| Expected cut | Shot-weighted mean of the cut function |
| Expected approximation ratio | Expected cut / exact optimal cut |
| Best sampled cut and ratio | Highest cut seen among sampled strings and its ratio |
| Most frequent bitstring | Mode of observed counts, not necessarily the best cut |
| Success probability | Fraction of shots attaining the exact optimum, including tied/complementary optima |
| Resources | Logical qubits, parameters, gate counts; compiled depth and two-qubit gates when available |
| Sampling uncertainty | Standard error of the cut under an IID-shot assumption; not a hardware calibration/drift estimate |

The random-assignment reference is half the total graph weight. Exact enumeration is capped at 20 vertices; the intended demos use very small graphs. Counts are normalized into `x0 x1 ... x(n−1)` before evaluation. The workflow rejects probabilities masquerading as integer counts and flags differing shot budgets during comparison.

After real runs, compare frozen parameters across providers:

```bash
python -m qaoa_wmaxcut compare --runs results/aer_frozen results/quafu_frozen results/qi_frozen --out results/comparison
```

This produces a CSV, JSON and comparison figure. A graph/parameter fingerprint prevents comparing different optimization checkpoints accidentally. `plot` creates partition, measurement histogram and (for training runs) convergence figures.

## 7. Notebooks and scope

- `01_PennyLane_QAOA.ipynb`: formulation, explicit gates, local training and evaluation.
- `02_Qiskit_QAOA.ipynb`: original gate-level workflow, Adam and grid-search options.
- `03_Hardware_Execution.ipynb`: Quafu-SQC batch execution, Quantum Inspire batch execution, and optional comparison.

All notebooks are unexecuted demonstrations using the same package. Each local notebook loads one editable configuration dictionary and passes it to both the circuit preview and training; batch orchestration is separate. The incomplete GraphDLA/barren-plateau exploration is not part of the main pipeline; it is a separate research question. No synthetic noise model is included: it would not be a calibrated representation of either device. Independent QPU optimization is implemented in `qpu_train.py` and requires explicit authorization and an execution budget.

## References

- Farhi, Goldstone & Gutmann, *A Quantum Approximate Optimization Algorithm*, [arXiv:1411.4028](https://arxiv.org/abs/1411.4028).
- [PennyLane Max-Cut tutorial](https://pennylane.ai/qml/demos/tutorial_qaoa_wmaxcut), [QNGOptimizer](https://docs.pennylane.ai/en/stable/code/api/pennylane.QNGOptimizer.html).
- [IBM Quantum QAOA tutorial](https://quantum.cloud.ibm.com/docs/en/tutorials/quantum-approximate-optimization-algorithm), [Qiskit bit ordering](https://quantum.cloud.ibm.com/docs/en/guides/bit-ordering).
- [Quafu-SQC SDK documentation](https://quafu-sqc.readthedocs.io/en/latest/).
- [Quantum Inspire Qiskit plugin: submission and transpilation](https://qutech-delft.github.io/qiskit-quantuminspire/getting_started/submitting.html), [API reference](https://qutech-delft.github.io/qiskit-quantuminspire/api/qiskit_quantuminspire.html).


