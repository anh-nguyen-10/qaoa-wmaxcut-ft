from dataclasses import dataclass
from itertools import product
from pathlib import Path
import json
import math
import numpy as np


@dataclass(frozen=True)
class MaxCut:
    n: int
    edges: tuple[tuple[int, int, float], ...]
    name: str = 'graph'

    def __post_init__(self):
        if type(self.n) is not int or self.n < 2:
            raise ValueError('At least two vertices are required.')
        seen = set()
        clean = []
        for u, v, w in self.edges:
            if type(u) is not int or type(v) is not int or not (0 <= u < self.n and 0 <= v < self.n) or u == v:
                raise ValueError(f'Invalid edge: {(u, v)}')
            u, v = sorted((u, v))
            w = float(w)
            if (u, v) in seen or not math.isfinite(w) or w <= 0:
                raise ValueError('Edges must be unique with finite positive weights.')
            seen.add((u, v))
            clean.append((u, v, w))
        if not clean:
            raise ValueError('At least one positive-weight edge is required.')
        object.__setattr__(self, 'edges', tuple(sorted(clean)))

    @property
    def total_weight(self):
        return sum(w for _, _, w in self.edges)

    def cut(self, bits: str) -> float:
        if len(bits) != self.n or any(b not in '01' for b in bits):
            raise ValueError(f'Expected {self.n} bits in vertex order 0..n-1.')
        return sum(w for u, v, w in self.edges if bits[u] != bits[v])

    def exact(self, max_nodes=20):
        """Return optimum and every tied assignment; exponential classical solver."""
        if self.n > max_nodes:
            raise ValueError(f'Exact enumeration limited to {max_nodes} vertices.')
        best = -math.inf
        solutions = []
        for tail in product('01', repeat=self.n - 1):
            bits = '0' + ''.join(tail)
            score = self.cut(bits)
            if score > best and not math.isclose(score, best, rel_tol=1e-12, abs_tol=1e-12):
                best, solutions = score, []
            if math.isclose(score, best, rel_tol=1e-12, abs_tol=1e-12):
                best = max(best, score)
                solutions.extend([bits, ''.join('1' if b == '0' else '0' for b in bits)])
        return best, sorted(solutions)

    def to_dict(self):
        return {'name': self.name, 'n': self.n, 'edges': [list(e) for e in self.edges]}

    @classmethod
    def from_dict(cls, data):
        return cls(data['n'], tuple(tuple(e) for e in data['edges']), data.get('name', 'graph'))


def load_graph(path, index_base=0):
    path = Path(path)
    if path.suffix == ".json":
        data = json.loads(path.read_text())
        n = data["n"]
        edges = data["edges"]
    else:
        with path.open() as f:
            n, m = map(int, f.readline().split())
            edges = [line.split() for line in f if line.strip()]

    edges = tuple(
        (int(e[0]) - index_base,
         int(e[1]) - index_base,
         float(e[2]) if len(e) == 3 else 1.0)
        for e in edges
    )
    return MaxCut(n, edges, path.stem)
