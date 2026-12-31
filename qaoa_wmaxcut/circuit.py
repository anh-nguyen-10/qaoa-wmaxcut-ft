import numpy as np

def parameters(theta):
    theta = np.asarray(theta, dtype=float)
    if theta.ndim != 1 or len(theta) == 0 or len(theta) % 2 or not np.isfinite(theta).all():
        raise ValueError('theta must contain p finite gammas followed by p finite betas.')
    return np.split(theta, 2)

def qiskit_circuit(problem, theta, measure=True, decompose=False):
    from qiskit import QuantumCircuit
    gamma, beta = parameters(theta)
    qc = QuantumCircuit(problem.n, problem.n) if measure else QuantumCircuit(problem.n)
    qc.h(range(problem.n))
    for g, b in zip(gamma, beta):
        for u, v, w in problem.edges:
            if decompose:
                qc.cx(u, v)
                qc.rz(-g*w, v)
                qc.cx(u, v)
            else:
                qc.rzz(-g*w, u, v)
        for i in range(problem.n):
            qc.rx(2*b, i)
    if measure:
        qc.measure(range(problem.n), range(problem.n))
    return qc

def pennylane_ansatz(problem, theta):
    import pennylane as qml
    p = len(theta)//2
    for i in range(problem.n):
        qml.Hadamard(wires=i)
    for k in range(p):
        for u, v, w in problem.edges:
            qml.CNOT(wires=[u, v])
            qml.RZ(-theta[k]*w, wires=v)
            qml.CNOT(wires=[u, v])
        for i in range(problem.n):
            qml.RX(2*theta[p+k], wires=i)

def openqasm2(problem, theta):
    """Provider-portable measured circuit: no statevector or custom gates."""
    gamma, beta = parameters(theta)
    n = problem.n
    lines = ['OPENQASM 2.0;', 'include "qelib1.inc";', f'qreg q[{n}];', f'creg c[{n}];']
    lines += [f'h q[{i}];' for i in range(n)]
    for g, b in zip(gamma, beta):
        for u, v, w in problem.edges:
            lines += [f'cx q[{u}],q[{v}];', f'rz({-g*w:.17g}) q[{v}];', f'cx q[{u}],q[{v}];']
        lines += [f'rx({2*b:.17g}) q[{i}];' for i in range(n)]
    lines += [f'measure q[{i}] -> c[{i}];' for i in range(n)]
    return '\n'.join(lines)+'\n'

def logical_resources(problem, p):
    return {'logical_qubits': problem.n, 'qaoa_layers': p,
            'parameters': 2*p, 'cost_rzz_gates': p*len(problem.edges),
            'cost_cnot_decomposed': 2*p*len(problem.edges),
            'mixer_rx_gates': p*problem.n, 'initial_h_gates': problem.n}

def circuit_resources(qc):
    instructions = [entry for entry in qc.data if entry.operation.name not in {'barrier', 'measure', 'delay'}]
    return {'register_qubits': qc.num_qubits,
            'active_qubits': len({qc.find_bit(q).index for entry in instructions for q in entry.qubits}),
            'depth_including_measurement': qc.depth(),
            'two_qubit_gate_count': sum(len(entry.qubits)==2 for entry in instructions),
            'operations': dict(qc.count_ops())}
