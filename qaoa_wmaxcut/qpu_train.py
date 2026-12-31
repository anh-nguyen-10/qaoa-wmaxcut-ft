"""Independent hardware-in-the-loop weighted MaxCut QAOA (SPSA).

Uses the original project's measured-circuit lifecycle for each objective
query. Every parameter file is produced here, never from simulator results.
Run: python -m qaoa_wmaxcut qpu-train --config CONFIG --out DIRECTORY --confirm-submit
"""
import argparse
import csv
import math
import time
from itertools import product
from pathlib import Path

import numpy as np

from . import hardware
from .circuit import logical_resources, openqasm2, parameters
from .io import fingerprint, now, read_json, versions, write_json
from .metrics import normalize_counts
from .problem import MaxCut, load_graph
from .workflow import initialize


class Pending(RuntimeError):
    """Remote result not yet obtained. Resume the same run directory."""


class Uncertain(RuntimeError):
    """Submission may have reached the provider; never retry automatically."""


class RemoteFailure(RuntimeError):
    """Provider reported a terminal failure for this circuit."""


def immutable_json(path, data):
    if path.exists():
        if read_json(path) != data:
            raise ValueError(f'Checkpoint mismatch: {path}. Use a new output directory.')
    else:
        write_json(path, data)


def budget_check(deadline):
    if time.monotonic() >= deadline:
        raise Pending('Local waiting budget exhausted; resume this directory with action=run.')


def query(problem, theta, p, cfg, directory, deadline):
    """Submit once, poll by task ID, return a real shot-based objective.

    hardware.prepare calls its single-circuit measurement checkpoint
    'frozen_qaoa'. The enclosing training run generates that checkpoint from
    its own optimizer; it is not a simulator-trained parameter file.
    """
    theta = list(map(float, theta))
    fp = fingerprint(problem, theta)
    directory.mkdir(parents=True, exist_ok=True)
    param_file = directory / 'query_parameters.json'
    job_dir = directory / 'measurement'
    job_file = job_dir / 'job.json'
    immutable_json(param_file, {
        'problem': problem.to_dict(), 'p': p, 'theta': theta,
        'fingerprint': fp, 'origin': 'independent_qpu_optimizer',
    })
    if not job_file.exists():
        budget_check(deadline)
        if job_dir.exists():
            # hardware.prepare creates the manifest before submit can occur.
            # Preserve an interrupted prepare; it cannot have submitted a job.
            job_dir.rename(directory / f'incomplete_prepare_{time.time_ns()}')
        hardware.prepare(param_file, cfg['provider'], cfg['target'], 'qpu',
                         cfg['shots'], job_dir, compiler=cfg['compiler'], seed=cfg['seed'])
    m = read_json(job_file)
    if (m['fingerprint'] != fp or m['provider'] != cfg['provider'] or
            m['backend'] != cfg['target'] or m['shots_requested'] != cfg['shots'] or
            m['compiler'] != cfg['compiler']):
        raise ValueError(f'Measurement checkpoint mismatch: {job_file}')
    if m['state'] == 'prepared':
        budget_check(deadline)
        print(f'{directory.name}: SUBMIT theta={theta}', flush=True)
        try:
            m = hardware.submit(job_dir, confirmed=True)
        except Exception as exc:
            if read_json(job_file)['state'] == 'submitting':
                raise Uncertain(f'{job_file}: submission uncertain; reconcile on provider dashboard.') from exc
            raise
    if m['state'] == 'submitting':
        raise Uncertain(f'{job_file}: previous submission uncertain; do not resubmit.')
    if m['state'] not in {'submitted', 'completed', 'failed'}:
        raise ValueError(f'Unknown job state in {job_file}: {m["state"]}')
    job_id = str(m.get('job_id', ''))
    if not job_id.isdigit() or int(job_id) <= 0:
        raise Uncertain(f'{job_file}: missing or invalid provider task ID; do not resubmit.')
    print(f'{directory.name}: task_id={job_id}, state={m["state"]}', flush=True)
    while True:
        m = read_json(job_file)
        if m['state'] == 'completed':
            result = read_json(job_dir / 'metrics.json')
            # The original lifecycle saves normalized counts in vertex order.
            counts = normalize_counts(read_json(job_dir / 'counts.json'), problem.n, 'q0-left')
            observed = sum(counts.values())
            if observed != cfg['shots']:
                raise RemoteFailure(f'Task {job_id}: expected {cfg["shots"]} shots, got {observed}.')
            expected = sum(problem.cut(bits)*count for bits, count in counts.items())/observed
            if not math.isclose(expected, result['expected_cut'], rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f'Task {job_id}: inconsistent measured objective.')
            print(f'{directory.name}: COMPLETED task_id={job_id}, expected_cut={expected:.8g}', flush=True)
            return {**result, 'expected_cut': expected, 'job_id': job_id}, counts
        if m['state'] == 'failed':
            raise RemoteFailure(f'Task {job_id}: {m.get("error", m.get("provider_status"))}')
        budget_check(deadline)
        try:
            result = hardware.fetch(job_dir, poll_interval=cfg['poll_interval'], wait_for_results=False)
        except Exception as exc:
            # No re-submission; retrying run later only fetches this task ID.
            raise Pending(f'Task {job_id}: fetch error {type(exc).__name__}: {exc}') from exc
        status = result.get('state')
        if status == 'completed':
            continue
        if status == 'failed':
            raise RemoteFailure(f'Task {job_id}: {result.get("error", status)}')
        print(f'{directory.name}: task_id={job_id}, provider_state={status}', flush=True)
        time.sleep(min(cfg['poll_interval'], max(0, deadline-time.monotonic())))


def train_one(problem, cfg, out, deadline):
    """SPSA ascent with two hardware measurements per iteration.

    Normalize cut by total weight for consistent learning-rate scaling.
    Initial and final objectives are separately measured; no simulated cost.
    Deterministic perturbations + durable individual jobs allow exact replay.
    """
    out.mkdir(parents=True, exist_ok=True)
    immutable_json(out/'config.json', cfg)
    immutable_json(out/'graph.json', problem.to_dict())
    p, steps, seed = cfg['p'], cfg['steps'], cfg['seed']
    theta0 = initialize(p, cfg['initialization'], seed)
    theta = theta0.copy()
    rng = np.random.default_rng(seed)
    # Independent deterministic perturbation stream (initialization has its own RNG).
    deltas = rng.choice([-1.0, 1.0], size=(steps, 2*p))
    evals = out/'evaluations'
    evals.mkdir(exist_ok=True)
    history = []
    initial, _ = query(problem, theta, p, cfg, evals/'initial', deadline)
    history.append({'step': 0, 'phase': 'initial', 'theta': theta.tolist(),
                    'expected_cut': initial['expected_cut'], 'job_id': initial['job_id']})
    write_json(out/'history.json', history)
    for k, delta in enumerate(deltas, 1):
        ak = cfg['learning_rate']/(k**0.602)
        ck = cfg['perturbation']/(k**0.101)
        plus, _ = query(problem, theta+ck*delta, p, cfg, evals/f'step_{k:04d}_plus', deadline)
        minus, _ = query(problem, theta-ck*delta, p, cfg, evals/f'step_{k:04d}_minus', deadline)
        gradient = ((plus['expected_cut']-minus['expected_cut'])/problem.total_weight)/(2*ck)*delta
        updated = theta + ak*gradient
        parameters(updated)
        history.append({'step': k, 'phase': 'spsa_update', 'theta_before': theta.tolist(),
                        'theta': updated.tolist(), 'delta': delta.tolist(), 'ak': ak, 'ck': ck,
                        'expected_cut_plus': plus['expected_cut'], 'expected_cut_minus': minus['expected_cut'],
                        'job_id_plus': plus['job_id'], 'job_id_minus': minus['job_id'],
                        'gradient_normalized': gradient.tolist()})
        theta = updated
        write_json(out/'history.json', history)
        print(f'SPSA step {k}/{steps}: plus={plus["expected_cut"]:.8g}, '
              f'minus={minus["expected_cut"]:.8g}, theta={theta.tolist()}', flush=True)
    final, counts = query(problem, theta, p, cfg, evals/'final', deadline)
    history.append({'step': steps, 'phase': 'final', 'theta': theta.tolist(),
                    'expected_cut': final['expected_cut'], 'job_id': final['job_id']})
    write_json(out/'history.json', history)
    with (out/'history.csv').open('w', encoding='utf-8', newline='') as f:
        fields = ['step','phase','expected_cut','expected_cut_plus','expected_cut_minus',
                  'job_id','job_id_plus','job_id_minus','ak','ck','theta']
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(history)
    gamma, beta = parameters(theta)
    info = {
        'schema_version': 1, 'created_at': now(), 'framework': cfg['provider'],
        'provider': cfg['provider'], 'backend': cfg['target'], 'execution_kind': 'qpu',
        'purpose': 'independent_hardware_training', 'optimizer': 'spsa', 'p': p,
        'seed': seed, 'steps': steps, 'initialization': cfg['initialization'],
        'initial_theta': theta0.tolist(), 'theta': theta.tolist(),
        'gamma': gamma.tolist(), 'beta': beta.tolist(), 'problem': problem.to_dict(),
        'fingerprint': fingerprint(problem, theta), 'resources': logical_resources(problem,p),
        'training_shots': cfg['shots'], 'shots_requested': cfg['shots'],
        'training_objective_evaluations': 2*steps+1, 'total_qpu_evaluations': 2*steps+2,
        'total_shots_observed': (2*steps+2)*cfg['shots'],
        'selection': 'last SPSA iterate, independently measured on QPU',
        'initial_expected_cut': initial['expected_cut'], 'final_job_id': final['job_id'],
        'versions': versions(),
    }
    write_json(out/'parameters.json', info)
    write_json(out/'counts.json', counts)
    (out/'circuit.qasm').write_text(openqasm2(problem,theta),encoding='utf-8')
    metric_keys = ('shots_observed','expected_cut','expected_cut_standard_error_iid','best_sampled_bitstring',
                   'best_sampled_cut','most_frequent_bitstring','most_frequent_cut','partition_a','partition_b',
                   'random_expected_cut','exact_optimum','exact_degeneracy','expected_approximation_ratio',
                   'best_sampled_ratio','success_probability')
    result = {**info, **{k:final[k] for k in metric_keys}, 'state':'completed',
              'counts_source':'provider raw shot counts (final circuit)'}
    write_json(out/'metrics.json', result)
    return result


FIELDS = ('graph','graph_fingerprint','vertices','edges','p','seed','provider','backend','optimizer','steps','initialization','learning_rate','perturbation','training_shots',
          'shots_requested','shots_observed','total_qpu_evaluations','completed_measurements','expected_cut',
          'initial_expected_cut','exact_optimum','expected_approximation_ratio','best_sampled_cut',
          'best_sampled_ratio','success_probability','final_job_id','status','run_dir','error')


def save_summary(out, rows):
    path = out/'summary.csv'
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore')
        w.writeheader(); w.writerows(rows.values())
    tmp.replace(path)


def plan(config):
    cfg = dict(config)
    if cfg['provider'] not in {'quafu','qi'} or not cfg['target'].strip():
        raise ValueError('Select a provider and a real hardware target.')
    if cfg.get('compiler') not in {'quarkcircuit','qsteed','qiskit'}:
        raise ValueError('Unknown compiler.')
    if type(cfg.get('index_base',0)) is not int or cfg.get('index_base',0) not in (0,1):
        raise ValueError('index_base must be 0 or 1.')
    for key in ('steps','shots'):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f'{key} must be a positive integer.')
    for key in ('learning_rate','perturbation','poll_interval','max_wait_seconds'):
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f'{key} must be positive and finite.')
    if cfg['provider']=='quafu' and cfg['shots']%1024:
        raise ValueError('Quafu shots must be a multiple of 1024.')
    if cfg['initialization'] not in {'linear','uniform','near_zero'}:
        raise ValueError('Unknown initialization.')
    for key, minimum in [('depths',1),('seeds',0),('sizes',2)]:
        xs = cfg[key]
        if not xs or len(set(xs)) != len(xs) or any(type(x) is not int or x < minimum for x in xs):
            raise ValueError(f'Invalid {key}.')
    capacity = cfg.get('max_qubits')
    if capacity is not None and (type(capacity) is not int or capacity < max(cfg['sizes'])):
        raise ValueError('Configured QPU capacity is smaller than selected graph sizes.')
    data_dir = Path(cfg['data_dir'])
    if 'graph_files' in cfg:
        names = cfg['graph_files']
        if not names or len(set(names)) != len(names) or any(Path(n).name != n for n in names):
            raise ValueError('graph_files must contain distinct dataset basenames.')
        paths = sorted(data_dir/n for n in names)
        if any(not path.is_file() for path in paths):
            raise FileNotFoundError('A selected dataset graph is missing.')
    else:
        paths = sorted(data_dir.glob(cfg.get('pattern','*.json')))
    problems = [(path, load_graph(path,index_base=cfg.get('index_base',0))) for path in paths]
    problems = [(path,g) for path,g in problems if g.n in cfg['sizes']]
    if not problems or set(g.n for _,g in problems) != set(cfg['sizes']):
        raise ValueError('Missing graphs for selected sizes.')
    if any(g.n > 20 for _,g in problems):
        raise ValueError('Original exact-metric workflow supports at most 20 vertices.')
    if len({path.stem for path,_ in problems}) != len(problems):
        raise ValueError('Duplicate graph names.')
    entries = []
    for path,g in problems:
        for p,seed in product(cfg['depths'], cfg['seeds']):
            run_dir = str(Path(path.stem)/f'p_{p}'/f'seed_{seed}')
            # Do not include polling deadline in immutable scientific settings.
            run_cfg = {k:cfg[k] for k in ('provider','target','shots','compiler','steps',
                       'learning_rate','perturbation','initialization','poll_interval')}
            run_cfg.update(p=p,seed=seed,optimizer='spsa')
            entries.append({'run_dir':run_dir,'config':run_cfg,'problem':g.to_dict(),
                            'graph':str(path),'graph_fingerprint':fingerprint(g,[])})
    return entries


def completed_measurements(directory, shots):
    total = 0
    for path in directory.glob('evaluations/*/measurement/job.json'):
        if read_json(path).get('state') == 'completed' and (path.parent/'metrics.json').is_file():
            total += read_json(path.parent/'metrics.json').get('shots_observed') == shots
    return total


def benchmark(config, out, *, dry_run=False):
    entries = plan(config)
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    immutable_json(out/'plan.json', entries)
    total = len(entries)*(2*config['steps']+2)
    print(f'Independent QPU SPSA: {len(entries)} runs, up to {total} circuit jobs, '
          f'{total*config["shots"]} shots; target={config["target"]}',flush=True)
    if dry_run:
        return {'status':'planned','runs':len(entries),'circuit_jobs':total}
    deadline = time.monotonic()+config['max_wait_seconds']
    rows = {}
    for entry in entries:
        g = MaxCut.from_dict(entry['problem']); c = entry['config']; key=entry['run_dir']
        rows[key] = {'graph':entry['graph'],'graph_fingerprint':entry['graph_fingerprint'],'vertices':g.n,'edges':len(g.edges),
                     **c,'backend':c['target'],'shots_requested':c['shots'],'training_shots':c['shots'],
                     'run_dir':key,'status':'not_started','completed_measurements':0}
    # Rehydrate existing completed/partial results before processing.
    for entry in entries:
        key=entry['run_dir']; directory=out/key
        if (directory/'metrics.json').is_file():
            immutable_json(directory/'config.json', entry['config'])
            immutable_json(directory/'graph.json', entry['problem'])
            result=read_json(directory/'metrics.json')
            if result.get('purpose')!='independent_hardware_training' or result.get('state')!='completed':
                raise ValueError(f'Incompatible final result: {directory}')
            rows[key].update(result,status='completed',completed_measurements=result['total_qpu_evaluations'])
        elif directory.exists():
            rows[key].update(status='pending',completed_measurements=completed_measurements(directory, entry['config']['shots']))
    save_summary(out,rows)
    for i,entry in enumerate(entries,1):
        key=entry['run_dir']; directory=out/key; row=rows[key]
        if row['status']=='completed':
            print(f'[{i}/{len(entries)}] {key}: already completed',flush=True); continue
        print(f'[{i}/{len(entries)}] {key}',flush=True)
        row.update(status='running',error=''); save_summary(out,rows)
        try:
            result=train_one(MaxCut.from_dict(entry['problem']),entry['config'],directory,deadline)
            row.update(result,status='completed')
        except Pending as exc:
            row.update(status='pending',error=str(exc))
        except Uncertain as exc:
            row.update(status='submission_uncertain',error=str(exc))
        except RemoteFailure as exc:
            row.update(status='failed',error=str(exc))
        except Exception as exc:
            row.update(status='error',error=f'{type(exc).__name__}: {exc}')
        row['completed_measurements']=completed_measurements(directory, entry['config']['shots'])
        save_summary(out,rows)
        print(f'[{i}/{len(entries)}] {key}: {row["status"]} {row.get("error", "")}',flush=True)
        # Stop on any failed/uncertain/pending job, preserve all outputs; do not flood remote service.
        if row['status']!='completed': break
    counts={s:sum(r['status']==s for r in rows.values()) for s in sorted({r['status'] for r in rows.values()})}
    report={'status':'completed' if counts=={'completed':len(entries)} else 'incomplete',
            'run_count':len(entries),'states':counts,'updated_at':now()}
    write_json(out/'status.json',report)
    print(report,flush=True)
    return report


def compare_runs(runs, output):
    """Match independent training by graph content and optimizer budget, not angles."""
    keys = ('graph_fingerprint','vertices','p','seed','optimizer','steps',
            'initialization','learning_rate','perturbation','training_shots','shots_requested')
    metrics = ('provider','backend','expected_cut','initial_expected_cut','expected_approximation_ratio',
               'best_sampled_cut','best_sampled_ratio','success_probability','final_job_id')
    def load(path):
        with (Path(path)/'summary.csv').open(newline='', encoding='utf-8') as f:
            rows = [r for r in csv.DictReader(f) if r['status']=='completed']
        indexed = {}
        for row in rows:
            key = tuple(row[k] for k in keys)
            if key in indexed or not all(key):
                raise ValueError('Missing or duplicate comparison key.')
            indexed[key] = row
        return indexed
    a,b = map(load,runs)
    path = Path(output); path.parent.mkdir(parents=True,exist_ok=True)
    fields = ['graph',*keys,*[f'{k}_{side}' for side in ('a','b') for k in metrics]]
    matched = sorted(a.keys() & b.keys())
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for key in matched:
            w.writerow({'graph':a[key]['graph'],**dict(zip(keys,key)),
                        **{f'{k}_{side}': row[k] for side,row in [('a',a[key]),('b',b[key])] for k in metrics}})
    return {'matched':len(matched),'output':str(path),'a':str(runs[0]),'b':str(runs[1])}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--plan-only',action='store_true')
    parser.add_argument('--confirm-submit',action='store_true')
    args=parser.parse_args()
    if not args.plan_only and not args.confirm_submit:
        parser.error('Use --confirm-submit for real QPU execution.')
    report=benchmark(read_json(args.config),args.out,dry_run=args.plan_only)
    if report['status'] not in {'completed','planned'}:
        raise SystemExit(2)


if __name__=='__main__':
    main()
