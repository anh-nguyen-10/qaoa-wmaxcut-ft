import csv
from itertools import product
from pathlib import Path
from time import perf_counter, time_ns

from .io import new_dir, read_json, write_json
from .problem import load_graph
from .workflow import train, validate_config


SUMMARY_FIELDS = (
    'graph', 'vertices', 'edges', 'index_base', 'framework', 'optimizer',
    'p', 'seed', 'steps', 'training_shots', 'shots_requested',
    'shots_observed', 'exact_optimum', 'random_expected_cut', 'expected_cut',
    'expected_approximation_ratio', 'best_sampled_cut', 'best_sampled_ratio',
    'success_probability', 'elapsed_seconds', 'status', 'run_dir', 'error',
)


def plan_benchmark(config):
    """Expand graphs × depths × seeds; check all inputs before training."""
    base = read_json(config['base_config'])
    data_dir = Path(config['data_dir'])
    if not data_dir.is_dir():
        raise ValueError(f'Data directory not found: {data_dir}')
    graphs = sorted(p for p in data_dir.glob(config['pattern'])
                    if p.is_file() and p.suffix in {'.json', '.txt'})
    if not graphs:
        raise ValueError(f'No graph files matched {config["pattern"]!r} in {data_dir}.')
    if len({p.stem for p in graphs}) != len(graphs):
        raise ValueError('Graph filenames must have distinct stems within a batch.')
    depths, seeds = config['depths'], config['seeds']
    for label, values, minimum in [('depths', depths, 1), ('seeds', seeds, 0)]:
        if (not isinstance(values, list) or not values or
                any(type(v) is not int or v < minimum for v in values) or
                len(set(values)) != len(values)):
            raise ValueError(f'{label} must be a nonempty list of distinct integers >= {minimum}.')
    index_base = config.get('index_base', base.get('index_base', 0))
    if type(index_base) is not int or index_base not in (0, 1):
        raise ValueError('index_base must be 0 or 1.')

    runs = []
    for graph in graphs:
        problem = load_graph(graph, index_base=index_base)
        if problem.n > 20:
            raise ValueError(f'{graph}: local simulation is limited to 20 vertices.')
        for p, seed in product(depths, seeds):
            cfg = validate_config({**base, 'graph': str(graph), 'index_base': index_base,
                                   'p': p, 'seed': seed})
            runs.append({'config': cfg, 'vertices': problem.n, 'edges': len(problem.edges),
                         'run_dir': str(Path(graph.stem) / f'p_{p}' / f'seed_{seed}')})
    return runs


def benchmark(config_path, output, dry_run=False, *, resume=False):
    """Run the batch sequentially, retaining a separate checkpoint for each run."""
    config = read_json(config_path)
    runs = plan_benchmark(config)
    if dry_run:
        return {'run_count': len(runs), 'runs': runs}

    if resume:
        return _resume_benchmark(config, runs, Path(output))
    out = new_dir(output)
    write_json(out / 'benchmark.json', config)
    write_json(out / 'plan.json', runs)
    with (out / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, extrasaction='ignore')
        writer.writeheader()
        f.flush()
        for run in runs:
            cfg = run['config']
            row = {**cfg, 'vertices': run['vertices'], 'edges': run['edges'],
                   'shots_requested': cfg['shots'], 'run_dir': run['run_dir']}
            start = perf_counter()
            try:
                result = train(cfg, out / run['run_dir'])
            except Exception as exc:
                writer.writerow({**row, 'elapsed_seconds': perf_counter() - start,
                                 'status': 'failed', 'error': str(exc)})
                f.flush()
                raise
            writer.writerow({**result, **row, 'elapsed_seconds': perf_counter() - start,
                             'status': 'completed'})
            f.flush()
    return {'output': str(out), 'completed': len(runs), 'summary': str(out / 'summary.csv')}


def _resume_benchmark(config, runs, out):
    """Optional restart support; the original non-resume behavior is unchanged."""
    out.mkdir(parents=True, exist_ok=True)
    for name, content in [('benchmark.json', config), ('plan.json', runs)]:
        path = out / name
        if path.exists() and read_json(path) != content:
            raise ValueError(f'Benchmark configuration changed: {path}')
        write_json(path, content)
    summary = out / 'summary.csv'
    rows = {}
    if summary.exists():
        with summary.open(newline='', encoding='utf-8') as f:
            rows = {r['run_dir']: r for r in csv.DictReader(f)}
    if set(rows) - {r['run_dir'] for r in runs}:
        raise ValueError('Unexpected runs in existing simulator summary.')

    def save():
        tmp = summary.with_suffix('.tmp')
        with tmp.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows.values())
        tmp.replace(summary)

    for i, run in enumerate(runs, 1):
        cfg = run['config']; key = run['run_dir']; directory = out / key
        row = {**cfg, 'vertices': run['vertices'], 'edges': run['edges'],
               'shots_requested': cfg['shots'], 'run_dir': key}
        if (directory / 'metrics.json').is_file():
            if read_json(directory / 'config.json') != cfg:
                raise ValueError(f'Checkpoint configuration changed: {directory}')
            rows[key] = {**read_json(directory / 'metrics.json'), **row,
                         'status': 'completed', 'elapsed_seconds': rows.get(key, {}).get('elapsed_seconds', '')}
            save()
            print(f'[{i}/{len(runs)}] {key}: already completed', flush=True)
            continue
        if directory.exists():
            directory.rename(directory.with_name(f'{directory.name}.incomplete-{time_ns()}'))
        print(f'[{i}/{len(runs)}] {key}: training', flush=True)
        start = perf_counter()
        try:
            result = train(cfg, directory)
        except Exception as exc:
            rows[key] = {**row, 'status': 'failed', 'elapsed_seconds': perf_counter()-start,
                         'error': str(exc)}
            save()
            raise
        rows[key] = {**result, **row, 'status': 'completed', 'elapsed_seconds': perf_counter()-start}
        save()
    return {'output': str(out), 'completed': len(runs), 'summary': str(summary)}
