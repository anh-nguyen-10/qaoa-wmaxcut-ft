from pathlib import Path
from ..circuit import circuit_resources


BIT_ORDER = 'q0-right'


def provider():
    from qiskit_quantuminspire.qi_provider import QIProvider
    return QIProvider()


def list_backends():
    return [{'name':b.name,'id':b.id,'num_qubits':b.num_qubits,'available':b.available,'max_shots':b.max_shots} for b in provider().backends()]


def compile_circuit(qasm, target, shots, seed):
    from qiskit import qasm2, transpile
    backend=provider().get_backend(name=target)
    if not backend.available: raise RuntimeError(f'{target} is unavailable.')
    if backend.max_shots is not None and shots>backend.max_shots: raise ValueError('Shots exceed backend limit.')
    qc=qasm2.loads(qasm)
    if qc.num_qubits>backend.num_qubits: raise ValueError('Circuit exceeds backend qubit count.')
    compiled=transpile(qc,backend=backend,optimization_level=1,seed_transpiler=seed)
    return backend,compiled,circuit_resources(compiled)


def submit(backend, compiled, shots):
    return backend.run(compiled,shots=shots)


def restore(path):
    from qiskit_quantuminspire.qi_jobs import QIJob
    return QIJob.deserialize(provider(),Path(path))
