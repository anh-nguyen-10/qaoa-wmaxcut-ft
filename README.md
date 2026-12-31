# QAOA for Weighted Max-Cut

**PennyLane · Qiskit · Quafu-SQC · Quantum Inspire**

This project implements gate-level QAOA for weighted Max-Cut. It supports local training, independent optimization on supported quantum backends, and evaluation against exact solutions for small graphs.

**Status:** Source code and offline checks are available. No completed quantum-hardware experiments or claims of quantum advantage are included.

## 1. Workflow

The project provides **two independent QAOA training workflows**. Both start from a weighted graph and a $p$-layer QAOA ansatz, but they optimize their own parameters. Local training is **not** a prerequisite for independent QPU training.

### Local training (`train` and `benchmark`)

```mermaid
flowchart TD
    A[Weighted graph and depth p] --> B[Build QAOA circuit]
    B --> C[Run PennyLane or Qiskit Aer]
    C --> D[Calculate expected cut]
    D --> E[Update angles with classical optimizer]
    E -->|Next iteration| C
    E -->|Training finished| F[Final sampling and evaluation]
```

PennyLane uses Adagrad or QNG; Qiskit Aer uses Adam for the planned $p$ experiments. `benchmark` repeats this local training for selected graphs, depths, and seeds. The legacy two-parameter Grid Search supports only $p=1$ and is not part of these experiments.

### Independent QPU training (`qpu-train`)

```mermaid
flowchart TD
    A[Weighted graph and depth p] --> B[Build QAOA circuit]
    B --> C[Execute on Quafu-SQC or Quantum Inspire]
    C --> D[Estimate cut from measured counts]
    D --> E[Update angles with SPSA]
    E -->|Next iteration| C
    E -->|Training finished| F[Final QPU measurement and evaluation]
```

SPSA evaluates perturbed parameter sets on the selected quantum backend and updates the angles using the measured cut values. This workflow creates its own trained parameters; it does not load local training checkpoints.

**Frozen-parameter hardware evaluation (`hardware-benchmark`) is separate:** load an existing local checkpoint, execute the circuit on a QPU **without updating its angles**, and compare the measurements. It is not an optimization step.

The workflows share `problem.py` (graph and objective), `circuit.py` (QAOA gates), and `metrics.py` (evaluation). They are orchestrated by `workflow.py` / `benchmark.py` for local training, `qpu_train.py` for independent QPU training, and `hardware_benchmark.py` for fixed-parameter hardware evaluation.

## 2. Mathematical formulation

For a weighted undirected graph $G=(V,E)$, maximize

$$
C(x)=\sum_{(i,j)\in E}w_{ij}(x_i+x_j-2x_ix_j),\qquad x_i\in\{0,1\}.
$$

An equivalent quadratic unconstrained binary optimization (QUBO) form is

$$
C(x)=x^{\top}Qx,\qquad Q=D-W,
$$

where $W$ is the weighted adjacency matrix and $D$ is diagonal, with $D_{ii}=\sum_j W_{ij}$.

With $x_i=(1-z_i)/2$, the cost and mixer Hamiltonians are

$$
H_C=\frac{1}{2}\sum_{(i,j)\in E}w_{ij}(I-Z_iZ_j),
$$

$$
H_M=\sum_{i=1}^{n}X_i.
$$

A $p$-layer QAOA state is

$$
|\psi(\gamma,\beta)\rangle=
\left(\prod_{k=p}^{1}e^{-i\beta_kH_M}e^{-i\gamma_kH_C}\right)
|+\rangle^{\otimes n}.
$$

Training maximizes the expected cut (equivalently, minimizes its negative). This README uses **$p\geq 3$** for the planned experiments. Lower depths are mathematically valid, but are not included in this experimental setup.

## 3. Installation

Use Python 3.12 and run commands from the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m qaoa_wmaxcut --help
```

Provider-specific dependencies and authentication are described in [docs/hardware.md](docs/hardware.md).

## 4. Local experiments

### Input graph and depth

Set `graph` in the training config to an existing JSON/TXT file. The graph referenced by the starter configs, `data/notebook6.json`, is **not included** in the distributed archive; supply it before running.

Use $p\geq 3$: `configs/pennylane.json` already uses $p=4$. Set `"p": 3` or higher in `configs/pennylane_qng.json` and `configs/qiskit.json` before training.

**Important:** The current `qiskit_grid.json` Grid Search implements only a one-layer, two-parameter search. It is **not suitable for the $p\geq 3$ experiments**; use Adam for Qiskit instead. Changing its config depth alone will not work.

### Validate and train

```bash
python -m pytest -q
python -m qaoa_wmaxcut validate --graph data/notebook6.json --p 3

python -m qaoa_wmaxcut train --config configs/pennylane.json --out results/pl_demo
python -m qaoa_wmaxcut train --config configs/qiskit.json --out results/aer_demo
python -m qaoa_wmaxcut plot --run results/pl_demo
```

`validate` compares the two SDKs at the same circuit parameters. Training saves optimized angles, a circuit, measurement counts, optimization history, and evaluation metrics.

### Batch benchmark

Edit `configs/benchmark.json` to select the intended depths and seeds. For example:

```json
{
  "base_config": "configs/pennylane.json",
  "data_dir": "data",
  "pattern": "*.json",
  "index_base": 0,
  "depths": [3, 4, 5],
  "seeds": [42, 43, 44]
}
```

```bash
python -m qaoa_wmaxcut benchmark --config configs/benchmark.json --out results/batch_pl --dry-run
python -m qaoa_wmaxcut benchmark --config configs/benchmark.json --out results/batch_pl
```

The batch evaluates every selected graph, depth, and seed. `--dry-run` reports the plan without creating the output folder. To use Qiskit, set `base_config` to `configs/qiskit.json` (Adam).

### Where results are saved

**The distributed repository currently contains only `results/README.md` under `results/`.** The remaining directories appear only after a command successfully runs.

- A single `train --out results/pl_demo` writes `results/pl_demo/` with `config.json`, `graph.json`, `parameters.json`, `history.json`, `history.csv`, `circuit.qasm`, `counts.json`, and `metrics.json`.
- A `benchmark --out results/batch_pl` writes `benchmark.json`, `plan.json`, and `summary.csv` in the batch root. Each completed run uses the generated path `results/batch_pl/<graph_stem>/p_<depth>/seed_<seed>/` and contains the single-run files above.
- `plot --run` adds plots to the selected run directory.

These are output conventions from the code, **not results already present** in the archive. The graph names and directories depend on the input files and commands used.

### Evaluate saved parameters

```bash
python -m qaoa_wmaxcut sample --params results/pl_demo/parameters.json --framework qiskit --shots 1024 --seed 43 --out results/aer_frozen
```

This evaluates a saved circuit without retraining it.

## 5. Quantum hardware

| Provider | Execution interface |
|---|---|
| [Quafu-SQC](https://quafu-sqc.baqis.ac.cn/home) | OpenQASM 2 and Quafu task API |
| [Quantum Inspire](https://www.quantum-inspire.com/) | Qiskit provider |

Use `qpu-train` for independent optimization with hardware feedback; use `hardware-benchmark` only to evaluate parameters previously trained on a simulator. See [docs/independent_qpu.md](docs/independent_qpu.md) and [docs/hardware.md](docs/hardware.md) for the relevant commands. Device availability and task completion must be checked with the provider.

## 6. Evaluation and outputs

The main metrics are expected cut, approximation ratio, best sampled cut, and success probability. The exact optimum is obtained by exhaustive search for graphs of at most 20 vertices. The measurement adapters normalize bit ordering before evaluation.

To compare completed runs with matching graph and parameter checkpoints:

```bash
python -m qaoa_wmaxcut compare --runs results/aer_frozen results/quafu_frozen results/qi_frozen --out results/comparison
```

Only compare directories that were actually created by completed runs.

## 7. Notebooks

- `notebooks/01_PennyLane_QAOA.ipynb`: PennyLane training.
- `notebooks/02_Qiskit_QAOA.ipynb`: Qiskit training.
- `notebooks/03_Hardware_Execution.ipynb`: Remote execution and comparison.

## References

- Farhi, Goldstone & Gutmann, [*A Quantum Approximate Optimization Algorithm*](https://arxiv.org/abs/1411.4028).
- [PennyLane QAOA Max-Cut tutorial](https://pennylane.ai/qml/demos/tutorial_qaoa_wmaxcut).
- [IBM Quantum QAOA tutorial](https://quantum.cloud.ibm.com/docs/en/tutorials/quantum-approximate-optimization-algorithm).
- [Quafu SDK](https://quafu-sqc.readthedocs.io/en/latest/); [Quantum Inspire Qiskit provider](https://qutech-delft.github.io/qiskit-quantuminspire/getting_started/submitting.html).
