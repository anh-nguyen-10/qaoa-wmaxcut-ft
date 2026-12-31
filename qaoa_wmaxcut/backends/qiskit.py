import numpy as np
from ..circuit import qiskit_circuit
from ..metrics import normalize_counts
from qiskit import transpile

class AerBackend:
    def __init__(self, problem, shots=None, seed=42):
        from qiskit_aer import AerSimulator
        self.problem,self.shots,self.seed = problem,shots,seed
        self.backend = AerSimulator()
        self.analytic = AerSimulator(method='statevector')
        self.evaluations = 0
        self.rng = np.random.default_rng(seed)

    def probabilities(self, theta):
        qc = qiskit_circuit(self.problem,theta,measure=False)
        qc.save_probabilities()
        compiled = transpile(qc,self.analytic,seed_transpiler=self.seed)
        probs = self.analytic.run(compiled, shots=1).result().data(0)['probabilities']
        n = self.problem.n
        return np.array([probs[int(format(i,f'0{n}b')[::-1],2)] for i in range(2**n)])

    def sample(self, theta, shots, seed):
        qc = qiskit_circuit(self.problem,theta)
        compiled = transpile(qc,self.backend,seed_transpiler=self.seed)
        result = self.backend.run(compiled,shots=shots,seed_simulator=seed).result()
        return normalize_counts(result.get_counts(),self.problem.n,'q0-right')

    def expected(self,theta):
        self.evaluations += 1
        if self.shots is None:
            probs = self.probabilities(theta)
            return float(sum(p*self.problem.cut(format(i,f'0{self.problem.n}b')) for i,p in enumerate(probs)))
        counts = self.sample(theta,self.shots,int(self.rng.integers(0,2**31-1)))
        return sum(c*self.problem.cut(b) for b,c in counts.items())/sum(counts.values())

    def optimize(self, theta, optimizer, steps, lr, epsilon,
             grid_size, beta_1=None, beta_2=None, noise_factor=None, tol=None):
        theta = np.asarray(theta, dtype=float)
        history = []

        def record(x, value):
            if not np.isfinite(value) or not np.isfinite(x).all():
                raise FloatingPointError("Non-finite training result.")
            history.append({
                "step": len(history),
                "expected_cut": float(value),
                "theta": x.tolist()
            })

        if optimizer == "grid":
            if len(theta) != 2:
                raise ValueError("Grid search only supports p=1.")
            best, best_value = theta.copy(), -np.inf
            for gamma in np.linspace(0, 2*np.pi, grid_size):
                for beta in np.linspace(0, np.pi/2, grid_size):
                    trial = np.array([gamma, beta])
                    value = self.expected(trial)
                    record(trial, value)
                    if value > best_value:
                        best, best_value = trial, value
            return best, history

        if optimizer == "adam":
            from qiskit_algorithms.optimizers import ADAM
            def cost(x):
                return -self.expected(x)
            def gradient(x):
                record(x, self.expected(x))
                return np.array([
                    (cost(x+d) - cost(x-d))/(2*epsilon)
                    for d in epsilon*np.eye(len(x))
                ])
            opt = ADAM(maxiter=steps, lr=lr, beta_1=beta_1, beta_2=beta_2, noise_factor=noise_factor, tol=tol)
            result = opt.minimize(cost, theta, jac=gradient)
            record(result.x, -result.fun)
            return result.x, history
        raise ValueError(f"Unsupported optimizer: {optimizer}")