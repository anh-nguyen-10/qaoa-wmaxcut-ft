from collections import Counter
import math
from numbers import Integral


def normalize_counts(raw, n, order):
    if order not in {'q0-left', 'q0-right'}:
        raise ValueError('Invalid bit order.')
    out = Counter()
    for key, value in raw.items():
        if not isinstance(value, Integral) or value < 0:
            raise ValueError('Expected non-negative integer shot counts, not probabilities.')
        key = str(key).replace(' ', '')
        if key.startswith('0x'):
            key = format(int(key, 16), f'0{n}b')
        if len(key) != n or any(bit not in '01' for bit in key):
            raise ValueError(f'Unexpected measurement key: {key!r}; expected {n} bits.')
        if value:
            out[key if order == 'q0-left' else key[::-1]] += int(value)
    if not out:
        raise ValueError('No usable shots returned.')
    return dict(sorted(out.items()))


def evaluate(problem, counts, exact_limit=20):
    counts = normalize_counts(counts, problem.n, 'q0-left')
    shots = sum(counts.values())
    scores = {bits: problem.cut(bits) for bits in counts}
    expected = sum(scores[b]*c for b,c in counts.items())/shots
    best = min(counts, key=lambda b: (-scores[b], -counts[b], b))
    mode = min(counts, key=lambda b: (-counts[b], b))
    var = sum(c*(scores[b]-expected)**2 for b,c in counts.items())/shots
    result = {'shots_observed': shots, 'expected_cut': expected,
              'expected_cut_standard_error_iid': math.sqrt(var/(shots-1)) if shots > 1 else None,
              'best_sampled_bitstring': best, 'best_sampled_cut': scores[best],
              'most_frequent_bitstring': mode, 'most_frequent_cut': scores[mode],
              'partition_a': [i for i,b in enumerate(best) if b=='0'],
              'partition_b': [i for i,b in enumerate(best) if b=='1'],
              'random_expected_cut': problem.total_weight/2}
    if problem.n <= exact_limit:
        optimum, solutions = problem.exact(max_nodes=exact_limit)
        result.update(exact_optimum=optimum, exact_degeneracy=len(solutions),
                      expected_approximation_ratio=expected/optimum,
                      best_sampled_ratio=scores[best]/optimum,
                      success_probability=sum(c for b,c in counts.items() if math.isclose(scores[b],optimum,rel_tol=1e-12,abs_tol=1e-12))/shots)
    else:
        result.update(exact_optimum=None, expected_approximation_ratio=None, best_sampled_ratio=None, success_probability=None)
    return result
