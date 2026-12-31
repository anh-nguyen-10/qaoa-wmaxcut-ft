import csv
import errno
import math
import time
from tempfile import TemporaryDirectory
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from . import hardware
from .io import now, read_json, write_json
from .workflow import load_parameters

METRICS = ('expected_cut', 'expected_approximation_ratio', 'best_sampled_cut',
           'best_sampled_ratio', 'success_probability')
SOURCE_FIELDS = ('config_name', 'graph', 'framework', 'optimizer', 'p', 'seed')
GROUP_FIELDS = (*SOURCE_FIELDS[:-1], 'provider', 'backend', 'shots_requested',
                'shots_observed')
SUMMARY_FIELDS = ('run_dir', *SOURCE_FIELDS, 'fingerprint', 'provider', 'backend',
                  'shots_requested', 'shots_observed', 'job_dir', 'job_id', 'state',
                  'provider_status', 'error', 'last_checked_at', 'simulator_shots_observed',
                  'reference_matched', *METRICS,
                  *(f'simulator_{m}' for m in METRICS),
                  *(f'delta_{m}' for m in METRICS))


def _write_csv(path, fields, rows):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _source_runs(simulator_dir, run_dirs):
    with (simulator_dir / 'summary.csv').open(newline='', encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r['status'] == 'completed']
    selected = None if run_dirs is None else set(run_dirs)
    if selected is not None and selected - {r['run_dir'] for r in rows}:
        raise ValueError('Requested run_dirs must exist as completed simulator runs.')
    config_name = Path(read_json(simulator_dir / 'benchmark.json')['base_config']).stem
    runs, seen = [], set()
    for row in rows:
        relative = Path(row['run_dir'])
        if selected is not None and row['run_dir'] not in selected:
            continue
        if relative.is_absolute() or '..' in relative.parts or row['run_dir'] in seen:
            raise ValueError(f'Invalid or duplicate simulator run_dir: {relative}')
        seen.add(row['run_dir'])
        source = simulator_dir / relative
        params = source / 'parameters.json'
        _, _, info = load_parameters(params)
        reference = read_json(source / 'metrics.json')
        if (info['execution_kind'] != 'simulator' or reference['execution_kind'] != 'simulator'
                or reference['fingerprint'] != info['fingerprint']):
            raise ValueError(f'Invalid simulator reference: {source}')
        for field in ('framework', 'optimizer', 'p', 'seed'):
            if str(info[field]) != row[field]:
                raise ValueError(f'Checkpoint disagrees with summary ({field}): {source}')
        runs.append({**{key: row[key] for key in SOURCE_FIELDS if key != 'config_name'},
                     'config_name': config_name,
                     'p': info['p'], 'seed': info['seed'], 'run_dir': row['run_dir'],
                     'parameters': str(params), 'fingerprint': info['fingerprint'],
                     'simulator_shots_requested': reference['shots_requested'],
                     'simulator_shots_observed': reference['shots_observed'],
                     'simulator_metrics': {key: reference.get(key) for key in METRICS},
                     'job_dir': f'jobs/{len(runs)}'})
    if not runs:
        raise ValueError('No completed simulator checkpoints selected.')
    return runs


def prepare_batch(simulator_dir, output, provider, target, shots, *,
                  compiler='quarkcircuit', seed=42, run_dirs=None):
    """Prepare circuits offline. Pass run_dirs to select a subset of completed runs."""
    if provider not in {'quafu', 'qi'} or not target.strip():
        raise ValueError('Select a provider and a physical backend name.')
    if type(shots) is not int or shots <= 0:
        raise ValueError('shots must be a positive integer.')
    if provider == 'quafu' and shots % 1024:
        raise ValueError('Quafu requires shots divisible by 1024.')
    bit_order = hardware.bit_order(provider)
    source = Path(simulator_dir).resolve()
    out = Path(output).resolve()
    plan = {'simulator_dir': str(source), 'provider': provider, 'backend': target,
            'execution_kind': 'qpu', 'shots_requested': shots, 'bit_order': bit_order,
            'compiler': compiler, 'seed_transpiler': seed,
            'runs': _source_runs(source, run_dirs)}
    if (out / 'batch.json').exists():
        if read_json(out / 'batch.json') != plan:
            raise ValueError('Existing batch has different settings or checkpoints. Use a new output.')
    else:
        out.mkdir(parents=True, exist_ok=True)
        if any(path.name != 'batch.json.tmp' for path in out.iterdir()):
            raise FileExistsError(f'Output already contains data without a batch plan: {out}')
        write_json(out / 'batch.json', plan)
    for run in plan['runs']:
        directory = out / run['job_dir']
        if (directory / 'job.json').exists():
            _job(out, plan, run)
            continue
        directory.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory.parent, prefix='.prepare-') as staging:
            temporary = Path(staging) / 'job'
            hardware.prepare(run['parameters'], provider, target, 'qpu', shots, temporary,
                             compiler=compiler, seed=seed)
            temporary.rename(directory)
        _job(out, plan, run)
    return summarize_batch(out)


def _job(out, plan, run):
    directory = out / run['job_dir']
    job = read_json(directory / 'job.json')
    expected = {key: plan[key] for key in ('provider', 'backend', 'execution_kind',
                'shots_requested', 'bit_order', 'compiler', 'seed_transpiler')}
    expected.update(fingerprint=run['fingerprint'], purpose='frozen_qaoa')
    if any(job.get(key) != value for key, value in expected.items()):
        raise ValueError(f'Job does not match batch plan: {directory}')
    return directory, job


def _attempt(directory, operation, error=None, provider_status=None):
    write_json(directory / 'batch_status.json', {'operation': operation,
               'error': error, 'provider_status': provider_status, 'updated_at': now()})


def submit_batch(output, confirmed=False):
    """Submit prepared jobs only. Never automatically resubmit uncertain jobs."""
    if not confirmed:
        raise ValueError('Batch submission requires explicit confirmation.')
    out = Path(output)
    plan = read_json(out / 'batch.json')
    jobs = [_job(out, plan, run) for run in plan['runs']]
    for directory, job in jobs:
        if job['state'] != 'prepared':
            continue
        try:
            hardware.submit(directory, confirmed=True)
            _attempt(directory, 'submit')
        except Exception as exc:
            _attempt(directory, 'submit', error=str(exc))
            summarize_batch(out)
            raise
    return summarize_batch(out)


def _retryable(exc):
    """Retry transport errors, rate limits and server errors, not local code errors."""
    response = getattr(exc, 'response', None)
    status = (getattr(exc, 'status', None) or getattr(exc, 'status_code', None)
              or getattr(response, 'status_code', None) or getattr(response, 'status', None))
    if isinstance(status, int) and status != 0:
        return status in {408, 429} or 500 <= status < 600
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    if isinstance(exc, OSError) and exc.errno in {
        errno.ECONNRESET, errno.ECONNREFUSED, errno.ETIMEDOUT, errno.ENETUNREACH,
        errno.EHOSTUNREACH, errno.EPIPE,
    }:
        return True
    names = {cls.__name__ for cls in type(exc).__mro__}
    return bool(names & {'ClientConnectionError', 'ClientPayloadError',
                         'TimeoutException', 'TransportError', 'ProtocolError',
                         'ReadTimeoutError', 'ConnectTimeoutError', 'gaierror'}) or status == 0


def fetch_batch(output, poll_interval=30, *, wait=True):
    """Poll all submitted jobs with no total deadline; resume using the same directory.

    Set wait=False for a single pass. Each result and status is checkpointed before
    proceeding to the next job. Only provider-confirmed failures become terminal.
    """
    if not math.isfinite(poll_interval) or poll_interval <= 0:
        raise ValueError('poll_interval must be positive.')
    out = Path(output)
    plan = read_json(out / 'batch.json')
    blocked = set()
    while True:
        for run in plan['runs']:
            directory, job = _job(out, plan, run)
            if job['state'] != 'submitted' or directory in blocked:
                continue
            try:
                result = hardware.fetch(directory, wait_for_results=False)
                _attempt(directory, 'fetch', error=result.get('error'),
                         provider_status=result.get('provider_status', result.get('state')))
            except Exception as exc:
                message = f'{type(exc).__name__}: {exc}'
                _attempt(directory, 'fetch', error=message)
                print(f'{now()} {directory}: {message}', flush=True)
                if not _retryable(exc):
                    blocked.add(directory)
        info = summarize_batch(out)
        print(f'{now()} {out}: {info["states"]}', flush=True)
        if not wait or info['states'].get('submitted', 0) <= len(blocked):
            return info
        time.sleep(poll_interval)


def _rows(out):
    plan = read_json(out / 'batch.json')
    rows = []
    for run in plan['runs']:
        directory, job = _job(out, plan, run)
        attempt = (read_json(directory / 'batch_status.json')
                   if (directory / 'batch_status.json').exists() else {})
        row = {**run, **{key: plan[key] for key in ('provider', 'backend', 'shots_requested')},
               'job_dir': str(directory), 'state': job['state'], 'job_id': job.get('job_id'),
               'error': job.get('error') or attempt.get('error'),
               'provider_status': job.get('provider_status') or attempt.get('provider_status'),
               'last_checked_at': attempt.get('updated_at'),
               'simulator_shots_observed': run['simulator_shots_observed'],
               'reference_matched': False}
        row.update({f'simulator_{key}': value for key, value in run['simulator_metrics'].items()})
        if job['state'] == 'completed':
            result = read_json(directory / 'metrics.json')
            if (result['fingerprint'] != run['fingerprint'] or result['execution_kind'] != 'qpu'
                    or result['shots_requested'] != plan['shots_requested']):
                raise ValueError(f'Invalid QPU result: {directory}')
            row.update({key: result.get(key) for key in METRICS})
            row['shots_observed'] = result['shots_observed']
            row['reference_matched'] = (run['simulator_shots_requested'] == plan['shots_requested']
                                        == run['simulator_shots_observed'] == result['shots_observed'])
            for key in METRICS:
                if key in {'best_sampled_cut', 'best_sampled_ratio'} and not row['reference_matched']:
                    continue
                a, b = row[key], row[f'simulator_{key}']
                row[f'delta_{key}'] = a - b if a is not None and b is not None else None
        rows.append(row)
    return plan, rows


def summarize_batch(output):
    """Write per-job status and aggregate completed runs without remote calls."""
    out = Path(output)
    _, rows = _rows(out)
    _write_csv(out / 'summary.csv', SUMMARY_FIELDS, rows)
    groups = defaultdict(list)
    for row in rows:
        if row['state'] == 'completed':
            groups[tuple(row.get(key) for key in GROUP_FIELDS)].append(row)
    aggregate = []
    fields = (*GROUP_FIELDS, 'runs_completed', 'seeds',
              *(f'{m}_{stat}' for m in METRICS for stat in ('mean', 'std')))
    for key, group in groups.items():
        result = dict(zip(GROUP_FIELDS, key))
        result.update(runs_completed=len(group), seeds=';'.join(str(r['seed']) for r in group))
        for metric in METRICS:
            values = [r[metric] for r in group if r[metric] is not None]
            result[f'{metric}_mean'] = mean(values) if values else None
            result[f'{metric}_std'] = stdev(values) if len(values) > 1 else None
        aggregate.append(result)
    _write_csv(out / 'aggregate.csv', fields, aggregate)
    return {'output': str(out), 'run_count': len(rows),
            'requested_total_shots': sum(r['shots_requested'] for r in rows),
            'states': {state: sum(r['state'] == state for r in rows)
                       for state in sorted({r['state'] for r in rows})},
            'errors': sum(bool(r['error']) for r in rows),
            'summary': str(out / 'summary.csv'), 'aggregate': str(out / 'aggregate.csv')}


def compare_batches(outputs, output):
    """Compare QPUs against the same simulator checkpoints."""
    batches = [_rows(Path(path)) for path in outputs]
    if not batches or len({plan['provider'] for plan, _ in batches}) != len(batches):
        raise ValueError('Supply one batch per provider.')
    if len({plan['simulator_dir'] for plan, _ in batches}) != 1:
        raise ValueError('Batches must use the same simulator benchmark.')
    rows = {}
    for plan, batch_rows in batches:
        provider = plan['provider']
        for row in batch_rows:
            key = (row['run_dir'], row['fingerprint'], row['shots_requested'])
            reference = row['simulator_metrics']
            base = rows.setdefault(key, {**{k: row[k] for k in SOURCE_FIELDS},
                                         'run_dir': key[0], 'fingerprint': key[1],
                                         'shots_requested': key[2],
                                         'simulator_shots_observed': row['simulator_shots_observed'],
                                         **{f'simulator_{m}': reference[m] for m in METRICS}})
            if any(base[f'simulator_{m}'] != reference[m] for m in METRICS):
                raise ValueError(f'Simulator reference changed between batches: {key[0]}')
            base.update({f'{provider}_state': row['state'],
                         f'{provider}_backend': row['backend'],
                         f'{provider}_shots_observed': row.get('shots_observed'),
                         f'{provider}_reference_matched': row['reference_matched']})
            for metric in METRICS:
                base[f'{provider}_{metric}'] = row.get(metric)
                base[f'{provider}_delta_{metric}'] = row.get(f'delta_{metric}')
    fields = ('run_dir', *SOURCE_FIELDS, 'fingerprint', 'shots_requested',
              'simulator_shots_observed', *(f'simulator_{m}' for m in METRICS),
              *(f'{provider}_{key}' for provider in ('quafu', 'qi')
                for key in ('state', 'backend', 'shots_observed', 'reference_matched',
                            *METRICS, *(f'delta_{m}' for m in METRICS))))
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_csv(path, fields, rows.values())
    return {'comparison': str(path), 'rows': len(rows)}
