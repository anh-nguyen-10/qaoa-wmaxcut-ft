from pathlib import Path
import hashlib
import math
import time
from .io import now, read_json, write_json, new_dir, versions
from .workflow import load_parameters,save_evaluation
from .problem import MaxCut
from .circuit import openqasm2,logical_resources
from .metrics import normalize_counts


def bit_order(provider):
    if provider=='quafu':
        from .backends.quafu_sqc import BIT_ORDER
    elif provider=='qi':
        from .backends.quantum_inspire import BIT_ORDER
    else:
        raise ValueError('Unknown provider.')
    return BIT_ORDER


def prepare(parameters_path, provider, target, kind, shots, output, compiler='quarkcircuit', seed=42):
    if provider not in {'quafu','qi'} or kind not in {'qpu','remote_simulator'} or not target.strip() or type(shots) is not int or shots<=0:
        raise ValueError('Invalid provider, target kind or shots.')
    if provider=='quafu' and shots%1024: raise ValueError('Quafu-SQC requires multiples of 1024 shots.')
    problem,theta,info=load_parameters(parameters_path)
    out=new_dir(output)
    qasm=openqasm2(problem,theta)
    (out/'circuit.qasm').write_text(qasm,encoding='utf-8')
    manifest={'schema_version':1,'created_at':now(),'state':'prepared','provider':provider,'backend':target,'execution_kind':kind,'execution_kind_source':'selected_target','shots_requested':shots,'bit_order':bit_order(provider),'compiler':compiler,'seed_transpiler':seed,'purpose':'frozen_qaoa','problem':problem.to_dict(),'theta':theta,'p':info['p'],'fingerprint':info['fingerprint'],'source_parameters':str(parameters_path),'resources':logical_resources(problem,info['p']),'circuit_sha256':hashlib.sha256(qasm.encode()).hexdigest(),'versions':versions()}
    write_json(out/'job.json',manifest)
    return manifest


def submit(directory, confirmed=False):
    if not confirmed: raise ValueError('Remote submission requires --confirm-submit.')
    out=Path(directory); path=out/'job.json'; m=read_json(path)
    if m['state']!='prepared': raise RuntimeError('Already submitted or submission uncertain.')
    if m.get('purpose')!='frozen_qaoa' or m.get('bit_order')!=bit_order(m['provider']):
        raise ValueError('Incompatible measurement checkpoint.')
    qasm=(out/'circuit.qasm').read_text(encoding='utf-8')
    if hashlib.sha256(qasm.encode()).hexdigest()!=m['circuit_sha256']: raise ValueError('Circuit changed since prepare; create a new run.')
    m['remote_name']='qaoa-'+hashlib.sha256(str(out.resolve()).encode()).hexdigest()[:16]
    if m['provider']=='qi':
        from .backends import quantum_inspire as qi
        backend,compiled,resources=qi.compile_circuit(qasm,m['backend'],m['shots_requested'],m['seed_transpiler'])
        from qiskit import qpy
        compiled.name=m['remote_name']
        with (out/'compiled.qpy').open('wb') as f:qpy.dump(compiled,f)
        m['compiled_resources']=resources
        m['backend_id']=backend.id
    else:
        from .backends import quafu_sqc
        mgr=quafu_sqc.check_backend(m['backend'])
    m['state']='submitting';m['submitted_at']=now();m['submit_versions']=versions();write_json(path,m)
    if m['provider']=='quafu':
        from .backends import quafu_sqc
        job_id=quafu_sqc.submit(m['backend'],m['remote_name'],qasm,m['shots_requested'],m['compiler'],mgr=mgr)
        m['job_id']=job_id;m['state']='submitted';write_json(path,m)
    else:
        job=qi.submit(backend,compiled,m['shots_requested'])
        m['job_id']=str(job.batch_job_id)
        m['provider_circuit_job_ids']=[x.job_id for x in getattr(job,'circuits_run_data',[])]
        m['state']='submitted';write_json(path,m)
        _save_qi_job(out,job)
    return m


def analyze_counts(directory, raw, provider_status=None):
    out=Path(directory);path=out/'job.json';m=read_json(path)
    problem=MaxCut.from_dict(m['problem']); n=problem.n
    write_json(out/'raw_counts.json',raw)
    order=bit_order(m['provider'])
    if m.get('bit_order')!=order or m.get('purpose')!='frozen_qaoa':
        raise ValueError('Incompatible measurement checkpoint.')
    counts=normalize_counts(raw,n,order)
    result=save_evaluation(out,problem,counts,{**m,'provider_status':provider_status,'retrieved_at':now(),'bit_order':order,'state':'completed','counts_source':'provider raw shot counts'})
    m['state']='completed';m['retrieved_at']=now();m['provider_status']=provider_status;write_json(path,m)
    return result


def _save_qi_job(directory, job):
    temporary=directory/'qi_job.tmp.qpy'
    job.serialize(temporary)
    temporary.replace(directory/'qi_job.qpy')


def _restore_qi_job(directory, manifest):
    from .backends import quantum_inspire as qi
    path=directory/'qi_job.qpy'
    if path.exists():
        return qi.restore(path)

    from qiskit import qpy
    with (directory/'compiled.qpy').open('rb') as f:
        circuits=qpy.load(f)
    ids=manifest['provider_circuit_job_ids']
    if len(circuits)!=len(ids) or any(job_id is None for job_id in ids):
        raise RuntimeError('Incomplete Quantum Inspire job checkpoint.')
    for circuit,job_id in zip(circuits,ids):
        circuit.metadata.update(job_id=int(job_id),backend_type_name=manifest['backend'],
                                backend_type_id=manifest['backend_id'],batch_job_id=int(manifest['job_id']))
    temporary=directory/'qi_job.tmp.qpy'
    with temporary.open('wb') as f:qpy.dump(circuits,f)
    temporary.replace(path)
    return qi.restore(path)


def _failed(out, manifest, status, error):
    manifest.update(state='failed',provider_status=status,error=str(error),retrieved_at=now())
    write_json(out/'job.json',manifest)
    return {'state':'failed','provider_status':status,'job_id':manifest['job_id'],'error':str(error)}


def fetch(directory, poll_interval=30, *, wait_for_results=True):
    if not math.isfinite(poll_interval) or poll_interval<=0: raise ValueError('poll_interval must be positive.')
    while True:
        result=_fetch_once(directory)
        if not wait_for_results or result.get('state') in {'completed','failed'}:
            return result
        time.sleep(poll_interval)


def _fetch_once(directory):
    out=Path(directory);m=read_json(out/'job.json')
    if m.get('purpose')!='frozen_qaoa' or m.get('bit_order')!=bit_order(m['provider']):
        raise ValueError('Incompatible measurement checkpoint.')
    if m['state']=='completed':
        return read_json(out/'metrics.json')
    if m['state']=='failed':
        return {'state':'failed','job_id':m['job_id'],'provider_status':m.get('provider_status'),
                'error':m.get('error')}
    if m['state']!='submitted': raise RuntimeError('No recorded submitted job.')
    if m['provider']=='quafu':
        from .backends import quafu_sqc
        # Task.run is asynchronous. A result lookup can be incomplete before
        # the provider has published its final result. Never re-submit here.
        try:
            raw=quafu_sqc.fetch(m['job_id'])
        except KeyError as exc:
            if exc.args != ('status',):
                raise
            # Some SDK versions may access the absent status internally.
            write_json(out/'provider_poll.json', {
                'job_id':m['job_id'],'checked_at':now(),
                'provider_status':None,'note':'SDK raised KeyError(status)',
            })
            return {'state':'status_unknown','job_id':m['job_id'],
                    'error':'SDK response has no status; retry result lookup'}
        if not isinstance(raw,dict):
            write_json(out/'provider_poll.json', {
                'job_id':m['job_id'],'checked_at':now(),
                'provider_status':None,'response_type':type(raw).__name__,
            })
            return {'state':'status_unknown','job_id':m['job_id'],
                    'error':'Unexpected response type; retry result lookup'}
        write_json(out/'provider_result.json',{k:raw[k] for k in ('count','corrected','transpiled','status','tid','error','finished','qlisp','message','msg','code','detail') if k in raw})
        status_value=raw.get('status')
        if not isinstance(status_value,str) or not status_value.strip():
            write_json(out/'provider_poll.json', {
                'job_id':m['job_id'],'checked_at':now(),
                'provider_status':None,'response_keys':sorted(map(str,raw)),
                'note':'No usable status in result response',
            })
            return {'state':'status_unknown','job_id':m['job_id'],
                    'error':'No usable status; retry result lookup'}
        status=status_value
        state=status.strip().lower()
        if state in {'failed','error','cancelled','canceled','aborted'} or (state=='finished' and raw.get('error')):
            return _failed(out,m,status,raw.get('error') or status)
        if state!='finished': return {'state':status,'job_id':m['job_id'],'error':raw.get('error')}
        if raw.get('transpiled'):
            (out/'compiled.qasm').write_text(raw['transpiled'],encoding='utf-8')
            try:
                from qiskit import qasm2
                from .circuit import circuit_resources
                m['compiled_resources']=circuit_resources(qasm2.loads(raw['transpiled']))
            except Exception as e:
                m['compiled_resources_note']=f'Could not parse vendor-transpiled QASM: {type(e).__name__}'
            write_json(out/'job.json',m)
        return analyze_counts(out,raw['count'],status)

    job=_restore_qi_job(out,m)
    from qiskit.providers import JobStatus
    status=job.status()
    if status in {JobStatus.ERROR,JobStatus.CANCELLED}:
        return _failed(out,m,status.name,status.value)
    if status!=JobStatus.DONE:
        return {'state':status.name,'job_id':m['job_id']}
    result=job.result(wait_for_results=False)
    write_json(out/'provider_result.json',result.to_dict())
    if not result.success:
        return _failed(out,m,'finished',getattr(result,'system_messages',None) or result.status)
    return analyze_counts(out,dict(result.get_counts()),'finished')
