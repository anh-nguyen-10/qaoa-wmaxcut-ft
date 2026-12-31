from collections import Counter
import numpy as np
import pennylane as qml
from ..circuit import pennylane_ansatz


class PennyLaneBackend:
    def __init__(self, problem, device='lightning.qubit', shots=None, seed=42):
        self.problem, self.device, self.shots, self.seed = problem, device, shots, seed
        dev = qml.device(device, wires=problem.n, shots=shots, seed=seed)
        obs = qml.Hamiltonian([w/2 for _,_,w in problem.edges],
                              [qml.Z(u) @ qml.Z(v) for u,v,_ in problem.edges])
        @qml.qnode(dev, interface='autograd', diff_method='parameter-shift' if shots else 'best')
        def cost(theta):
            pennylane_ansatz(problem, theta)
            return qml.expval(obs)
        self.cost = cost  # negative cut, up to a constant; QNG needs a QNode

    def expected(self, theta):
        return float(self.problem.total_weight/2-self.cost(theta))

    def probabilities(self, theta):
        dev = qml.device(self.device, wires=self.problem.n, seed=self.seed)
        @qml.qnode(dev)
        def circuit():
            pennylane_ansatz(self.problem, theta)
            return qml.probs(wires=range(self.problem.n))
        return np.asarray(circuit(), dtype=float)

    def sample(self, theta, shots, seed):
        dev = qml.device(self.device, wires=self.problem.n, shots=shots, seed=seed)
        @qml.qnode(dev)
        def circuit():
            pennylane_ansatz(self.problem, theta)
            return qml.sample(wires=range(self.problem.n))
        samples = np.asarray(circuit(),dtype=int).reshape(-1,self.problem.n)
        return dict(Counter(''.join(map(str,row)) for row in samples))

    def optimize(self, theta, optimizer, steps, lr, qng_regularization):
        from pennylane import numpy as pnp
        theta = pnp.array(theta,requires_grad=True)
        if optimizer == 'adagrad':
            opt = qml.AdagradOptimizer(stepsize=lr)
        elif optimizer == 'qng':
            opt = qml.QNGOptimizer(stepsize=lr, approx='block-diag', lam=qng_regularization)
        else:
            raise ValueError('PennyLane supports adagrad or qng.')
        history = [{'step':0,'expected_cut':self.expected(theta),'theta':theta.tolist()}]
        for step in range(1,steps+1):
            theta = opt.step(self.cost,theta)
            value = self.expected(theta)
            if not np.isfinite(value) or not np.isfinite(theta).all():
                raise FloatingPointError('Non-finite training result.')
            history.append({'step':step,'expected_cut':value,'theta':theta.tolist()})
        return np.asarray(theta,dtype=float),history
