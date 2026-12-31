import argparse
import json
from pathlib import Path
from . import workflow, hardware


def main(argv=None):
    parser=argparse.ArgumentParser(prog='qaoa-maxcut',description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('train',help='Optimize locally and save parameters and measured counts');p.add_argument('--config',required=True);p.add_argument('--out',required=True)
    p=sub.add_parser('benchmark',help='Train multiple configurations, graphs, depths and seeds locally');p.add_argument('--config',required=True);p.add_argument('--out',required=True);p.add_argument('--dry-run',action='store_true',help='Validate and print the run plan without training or writing results');p.add_argument('--resume',action='store_true',help='Resume the same simulator plan and retain completed runs')
    p = sub.add_parser('ciqube-prepare', help='Prepare original CI-QuBe graphs and independent experiment configurations')
    p.add_argument('--config', default='configs/ciqube/experiment.json')
    p.add_argument('--source-repo', help='Use an existing CI-QuBe git checkout instead of cloning')
    p = sub.add_parser('qpu-train', help='Optimize QAOA directly on a QPU, independently of simulator results')
    p.add_argument('--config', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--plan-only', action='store_true', help='Validate and print the job budget; do not submit')
    p.add_argument('--confirm-submit', action='store_true', help='Authorize real QPU jobs')
    p = sub.add_parser('qpu-compare', help='Compare completed independent QPU runs at matching budgets')
    p.add_argument('--runs', nargs=2, required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('hardware-benchmark', help='Evaluate completed simulator checkpoints on a QPU')
    batch = p.add_subparsers(dest='action', required=True)
    p = batch.add_parser('prepare', help='Prepare batch offline')
    p.add_argument('--simulator-dir', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--provider', choices=['quafu', 'qi'], required=True)
    p.add_argument('--target', required=True)
    p.add_argument('--shots', type=int, required=True)
    p.add_argument('--compiler', choices=['quarkcircuit', 'qsteed', 'qiskit'], default='quarkcircuit')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--run-dirs', nargs='+', help='Optional completed run_dir values from simulator summary.csv')
    p = batch.add_parser('submit', help='Submit prepared jobs')
    p.add_argument('--run', required=True)
    p.add_argument('--confirm-submit', action='store_true')
    p = batch.add_parser('fetch', help='Wait for all submitted jobs, resuming saved checkpoints')
    p.add_argument('--run', required=True)
    p.add_argument('--poll-interval', type=float, default=30, help='Seconds between polling rounds; no total timeout')
    p.add_argument('--once', action='store_true', help='Poll once instead of waiting for all results')
    p = batch.add_parser('summary', help='Update CSV summaries offline')
    p.add_argument('--run', required=True)
    p = batch.add_parser('compare', help='Compare batches offline')
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--out', required=True, help='Output comparison CSV path')
    p=sub.add_parser('sample',help='Sample saved parameters on a local simulator');p.add_argument('--params',required=True);p.add_argument('--framework',choices=['pennylane','qiskit'],required=True);p.add_argument('--shots',type=int,default=1024);p.add_argument('--seed',type=int,default=43);p.add_argument('--device',choices=['lightning.qubit','default.qubit'],default='lightning.qubit');p.add_argument('--out',required=True)
    p=sub.add_parser('validate',help='Compare both SDK distributions at identical angles');p.add_argument('--graph',required=True);p.add_argument('--p',type=int,default=1);p.add_argument('--seed',type=int,default=42);p.add_argument('--index-base',type=int,choices=[0,1],default=0)
    p=sub.add_parser('devices',help='List account-visible remote backends (read only)');p.add_argument('--provider',choices=['quafu','qi'],required=True)
    p=sub.add_parser('prepare',help='Write an offline, frozen circuit and job manifest');p.add_argument('--params',required=True);p.add_argument('--provider',choices=['quafu','qi'],required=True);p.add_argument('--target',required=True);p.add_argument('--kind',choices=['qpu','remote_simulator'],required=True);p.add_argument('--shots',type=int,default=1024);p.add_argument('--compiler',choices=['quarkcircuit','qsteed','qiskit'],default='quarkcircuit');p.add_argument('--seed',type=int,default=42);p.add_argument('--out',required=True)
    p=sub.add_parser('submit',help='Submit a single prepared circuit; explicit confirmation required');p.add_argument('--run',required=True);p.add_argument('--confirm-submit',action='store_true')
    p=sub.add_parser('fetch',help='Retrieve an already submitted job');p.add_argument('--run',required=True);p.add_argument('--poll-interval',type=float,default=30);p.add_argument('--once',action='store_true')
    p=sub.add_parser('plot',help='Generate figures from saved counts/metrics');p.add_argument('--run',required=True)
    p=sub.add_parser('compare',help='Compare fixed-angle runs with matching fingerprints');p.add_argument('--runs',nargs='+',required=True);p.add_argument('--out',required=True)
    a=parser.parse_args(argv)
    if a.command=='train': result=workflow.train(a.config,a.out)
    elif a.command=='benchmark':
        from .benchmark import benchmark
        result=benchmark(a.config,a.out,a.dry_run,resume=a.resume)
    elif a.command == 'ciqube-prepare':
        from .ciqube import prepare
        result = prepare(a.config, a.source_repo)
    elif a.command == 'qpu-train':
        from .io import read_json
        from .qpu_train import benchmark as qpu_benchmark
        if not a.plan_only and not a.confirm_submit:
            parser.error('qpu-train requires --confirm-submit (or --plan-only).')
        result = qpu_benchmark(read_json(a.config), a.out, dry_run=a.plan_only)
    elif a.command == 'qpu-compare':
        from .qpu_train import compare_runs
        result = compare_runs(a.runs, a.out)
    elif a.command == 'hardware-benchmark':
        from . import hardware_benchmark as hb
        if a.action == 'prepare':
            result = hb.prepare_batch(a.simulator_dir, a.out, a.provider, a.target, a.shots,
                                      compiler=a.compiler, seed=a.seed,
                                      run_dirs=a.run_dirs)
        elif a.action == 'submit': result = hb.submit_batch(a.run, a.confirm_submit)
        elif a.action == 'fetch': result = hb.fetch_batch(a.run, poll_interval=a.poll_interval, wait=not a.once)
        elif a.action == 'summary': result = hb.summarize_batch(a.run)
        elif a.action == 'compare': result = hb.compare_batches(a.runs, a.out)
    elif a.command=='sample': result=workflow.sample_fixed(a.params,a.framework,a.shots,a.seed,a.out,a.device)
    elif a.command=='validate': result=workflow.validate_frameworks(a.graph,a.p,a.seed,a.index_base)
    elif a.command=='devices':
        if a.provider=='quafu': from .backends.quafu_sqc import list_backends
        else: from .backends.quantum_inspire import list_backends
        result=list_backends()
    elif a.command=='prepare': result=hardware.prepare(a.params,a.provider,a.target,a.kind,a.shots,a.out,a.compiler,a.seed)
    elif a.command=='submit': result=hardware.submit(a.run,a.confirm_submit)
    elif a.command=='fetch': result=hardware.fetch(a.run,a.poll_interval,wait_for_results=not a.once)
    elif a.command=='plot':
        from .plotting import plot_run
        plot_run(a.run);result={'output':str(Path(a.run))}
    elif a.command=='compare':
        from .plotting import compare
        result=compare(a.runs,a.out)
    print(json.dumps(result,indent=2,default=str,ensure_ascii=False))
    if a.command == 'qpu-train' and result['status'] not in {'completed', 'planned'}:
        raise SystemExit(2)


if __name__=='__main__': main()
