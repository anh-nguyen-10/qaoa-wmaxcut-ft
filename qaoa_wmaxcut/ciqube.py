"""Reproducible CI-QuBe selection and shared simulator/QPU configurations.

Run from the repository root. No simulator or hardware SDK is required.
The source is read as bytes to tolerate non-UTF-8 comments, without altering
numeric data. This module neither trains nor submits any quantum jobs.
"""
import csv
import hashlib
import math
import random
import subprocess
from pathlib import Path

from .io import read_json, write_json
from .problem import MaxCut


def select_graphs(repo, cfg):
    repo = Path(repo)
    library = repo / 'instanceLibrary'
    if not library.is_dir():
        raise FileNotFoundError(library)
    commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    candidates = {n: {} for n in cfg['sizes']}
    for path in sorted(library.rglob('*.txt')):
        raw = path.read_bytes()
        lines = [line.split(b'#', 1)[0].strip()
                 for line in raw.removeprefix(b'\xef\xbb\xbf').splitlines()]
        lines = [line for line in lines if line]
        if not lines or len(lines[0].split()) != 2:
            continue
        try:
            n, m = map(int, lines[0].split())
        except ValueError:
            continue
        if n not in candidates or m <= 0:
            continue
        if len(lines) != m + 1:
            raise ValueError(f'Invalid edge count: {path}')
        try:
            edges = [(int(u), int(v), float(w)) for u, v, w in
                     (line.split() for line in lines[1:])]
        except ValueError as exc:
            raise ValueError(f'Invalid edge data: {path}') from exc
        weights = {w for _, _, w in edges}
        if len(weights) < 2 or any(not math.isfinite(w) or w <= 0 for w in weights):
            continue
        labels = sorted({node for u, v, _ in edges for node in (u, v)})
        if len(labels) != n:
            continue
        index = {node: i for i, node in enumerate(labels)}
        graph = MaxCut(n, tuple((index[u], index[v], w) for u, v, w in edges))
        topology = tuple((u, v) for u, v, _ in graph.edges)
        candidates[n].setdefault(topology, {
            'n': n, 'edges': [list(e) for e in graph.edges],
            'source': cfg['source'], 'source_commit': commit,
            'source_file': path.relative_to(repo).as_posix(),
            'source_sha256': hashlib.sha256(raw).hexdigest(), 'source_nodes': labels,
        })
    available = {n: len(graphs) for n, graphs in candidates.items()}
    print('Eligible original graphs:', available, flush=True)
    if any(count < cfg['graphs_per_size'] for count in available.values()):
        raise ValueError(f'Need {cfg["graphs_per_size"]} graphs per size; available: {available}')
    rng = random.Random(cfg['dataset_seed'])
    selected = {}
    for n in cfg['sizes']:
        pool = sorted(candidates[n].values(), key=lambda g: g['source_file'])
        for i, graph in enumerate(rng.sample(pool, cfg['graphs_per_size'])):
            name = f'ciqube_n{n:02d}_{i:02d}'
            selected[name + '.json'] = {'name': name, **graph}
    return selected


def _same_or_write(path, value):
    if path.exists() and read_json(path) != value:
        raise ValueError(f'Existing dataset/config differs: {path}. Use a new directory.')
    write_json(path, value)


def prepare(config_path, source_repo=None):
    cfg = read_json(config_path)
    sizes = cfg['sizes']
    if (not sizes or len(set(sizes)) != len(sizes) or
            any(type(n) is not int or not 2 <= n <= 20 for n in sizes) or
            type(cfg['graphs_per_size']) is not int or cfg['graphs_per_size'] < 1 or
            type(cfg['dataset_seed']) is not int):
        raise ValueError('Invalid CI-QuBe selection configuration.')
    data = Path(cfg['data_dir'])
    data.mkdir(parents=True, exist_ok=True)
    config_dir = Path(cfg['config_dir'])
    expected = {f'ciqube_n{n:02d}_{i:02d}.json'
                for n in sizes for i in range(cfg['graphs_per_size'])}
    lock = data.with_name(data.name + '_selection.json')
    selection_cfg = {k: cfg[k] for k in ('source', 'source_ref', 'sizes', 'graphs_per_size', 'dataset_seed')}
    if lock.exists() and read_json(lock)['selection'] != selection_cfg:
        raise ValueError(f'CI-QuBe selection changed: {lock}. Use a new data_dir.')
    if {p.name for p in data.glob('*.json')} - expected:
        raise ValueError(f'Unexpected JSON graphs in {data}')
    if not lock.exists() or not expected.issubset({p.name for p in data.glob('*.json')}):
        repo = Path(source_repo) if source_repo is not None else Path('.cache/ci-qube-source')
        if not (repo / '.git').exists():
            if source_repo is not None:
                raise FileNotFoundError(f'CI-QuBe git checkout required: {repo}')
            repo.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(['git', 'clone', '--depth', '1', '--branch', cfg['source_ref'],
                            cfg['source'] + '.git', str(repo)], check=True)
        if lock.exists():
            commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
            if commit != read_json(lock)['source_commit']:
                raise ValueError('Resume requires the original CI-QuBe source commit.')
        selected = select_graphs(repo, cfg)
        for name, graph in selected.items():
            _same_or_write(data / name, graph)
        write_json(lock, {'selection': selection_cfg, 'source_commit': next(iter(selected.values()))['source_commit'],
                          'graphs': {name: hashlib.sha256((data / name).read_bytes()).hexdigest() for name in sorted(selected)}})
    else:
        hashes = read_json(lock)['graphs']
        if set(hashes) != expected or any(hashlib.sha256((data / name).read_bytes()).hexdigest() != digest
                                          for name, digest in hashes.items()):
            raise ValueError('CI-QuBe cached graph integrity check failed.')
    manifest = data.with_name(data.name + '_manifest.csv')
    fields = ['file', 'n', 'edges', 'source_commit', 'source_file', 'source_sha256', 'source_nodes']
    import json
    with manifest.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for name in sorted(expected):
            g = read_json(data / name)
            writer.writerow({'file': name, 'n': g['n'], 'edges': len(g['edges']),
                             **{k: g[k] for k in fields[3:-1]}, 'source_nodes': json.dumps(g['source_nodes'])})
    outputs = {}
    for name, profile in cfg['profiles'].items():
        if not profile['sizes'] or not set(profile['sizes']).issubset(sizes):
            raise ValueError(f'Invalid sizes in profile {name}')
        directory = config_dir / name
        directory.mkdir(parents=True, exist_ok=True)
        # Original simulator planner reads a directory of graphs; both flows use
        # the exact same selected JSONs, not independently sampled datasets.
        subset = data.with_name(f'{data.name}_{name}')
        subset.mkdir(parents=True, exist_ok=True)
        graph_files = sorted(n for n in expected if read_json(data / n)['n'] in profile['sizes'])
        if {p.name for p in subset.glob('*.json')} - set(graph_files):
            raise ValueError(f'Unexpected graphs in {subset}')
        for file in graph_files:
            _same_or_write(subset / file, read_json(data / file))
        for sim in cfg['simulators']:
            write_json(directory / f'{sim}.json', {
                'base_config': f'configs/{sim}.json', 'data_dir': str(subset),
                'pattern': '*.json', 'index_base': 0,
                'depths': profile['depths'], 'seeds': profile['seeds'],
            })
        common = {k: v for k, v in cfg['qpu'].items() if k != 'providers'}
        for provider, settings in cfg['qpu']['providers'].items():
            write_json(directory / f'{provider}.json', {
                **common, **settings, 'provider': provider, 'data_dir': str(subset),
                'graph_files': graph_files, 'index_base': 0,
                'sizes': profile['sizes'], 'depths': profile['depths'],
                'seeds': profile['seeds'], 'steps': profile['qpu_steps'],
            })
        outputs[name] = str(directory)
    return {'graphs': len(expected), 'manifest': str(manifest), 'config_dirs': outputs}
