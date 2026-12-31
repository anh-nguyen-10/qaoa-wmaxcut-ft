import csv
from pathlib import Path
import numpy as np
from .problem import MaxCut, load_graph
from .metrics import evaluate
from .circuit import parameters, logical_resources, openqasm2
from .io import now, versions, fingerprint, read_json, write_json, new_dir


def validate_config(cfg):
    required={'framework','graph','p','optimizer','training_shots','shots','seed','initialization'}
    if cfg.get('optimizer')!='grid': required.update({'steps','learning_rate'})
    if missing:=required-cfg.keys(): raise ValueError(f'Missing configuration: {sorted(missing)}')
    if type(cfg.get('index_base',0)) is not int or cfg.get('index_base',0) not in (0,1): raise ValueError('index_base must be 0 or 1.')
    if cfg['framework'] not in {'pennylane','qiskit'}: raise ValueError('Unknown framework.')
    if cfg['framework']=='pennylane' and cfg.get('device','lightning.qubit') not in {'lightning.qubit','default.qubit'}: raise ValueError('Training is local simulator only.')
    if not np.isfinite(cfg.get('qng_regularization',1e-6)) or cfg.get('qng_regularization',1e-6)<0: raise ValueError('Invalid QNG regularization.')
    for key in ('p','shots','seed'):
        if type(cfg[key]) is not int or cfg[key] < (0 if key=='seed' else 1): raise ValueError(f'Invalid {key}.')
    if cfg['optimizer']!='grid' and (type(cfg['steps']) is not int or cfg['steps']<1):
        raise ValueError('Invalid steps.')
    if cfg['training_shots'] is not None and (type(cfg['training_shots']) is not int or cfg['training_shots']<1): raise ValueError('training_shots must be null or a positive integer.')
    if cfg['optimizer']!='grid' and (not np.isfinite(cfg['learning_rate']) or cfg['learning_rate']<=0): raise ValueError('learning_rate must be positive.')
    if cfg['optimizer'] not in ({'adagrad','qng'} if cfg['framework']=='pennylane' else {'adam','grid'}): raise ValueError('Optimizer does not match framework.')
    if cfg['optimizer']=='grid' and (cfg['p']!=1 or type(cfg.get('grid_size')) is not int or cfg['grid_size']<2): raise ValueError('Grid search requires p=1 and grid_size >= 2.')
    if cfg['optimizer']=='adam':
        keys={'epsilon','beta_1','beta_2','noise_factor','tol'}
        if missing:=keys-cfg.keys(): raise ValueError(f'Missing ADAM configuration: {sorted(missing)}')
        if any(not np.isfinite(cfg[k]) for k in keys): raise ValueError('ADAM parameters must be finite.')
        if cfg['epsilon']<=0 or cfg['noise_factor']<=0 or cfg['tol']<0 or not all(0<=cfg[k]<1 for k in ('beta_1','beta_2')):
            raise ValueError('Invalid ADAM configuration.')
    if cfg['initialization'] not in {'near_zero','uniform','linear'}: raise ValueError('Unknown initialization.')
    return cfg


def make_backend(framework, problem, shots=None, seed=42, device='lightning.qubit'):
    if framework=='pennylane':
        from .backends.pennylane import PennyLaneBackend
        return PennyLaneBackend(problem,device,shots,seed)
    if framework=='qiskit':
        from .backends.qiskit import AerBackend
        return AerBackend(problem,shots,seed)
    raise ValueError('Unknown local framework.')


def initialize(p,mode,seed):
    rng=np.random.default_rng(seed)
    if mode=='near_zero': return .01*rng.random(2*p)
    if mode=='uniform': return np.concatenate([rng.uniform(0,2*np.pi,p),rng.uniform(0,np.pi,p)])
    if mode=='linear':
        k=np.arange(1,p+1)/p
        return np.concatenate([.7*k,.7*(1-k)])
    raise ValueError('Unknown initialization.')


def save_evaluation(directory, problem, counts, metadata):
    directory=Path(directory)
    write_json(directory/'counts.json',counts)
    result={**metadata,**evaluate(problem,counts)}
    write_json(directory/'metrics.json',result)
    return result


def train(config, output):
    """Train one graph using a configuration dictionary or JSON file."""
    cfg=validate_config(dict(config) if isinstance(config,dict) else read_json(config))
    problem=load_graph(cfg['graph'], index_base=cfg.get('index_base',0))
    if problem.n>20: raise ValueError('This small educational simulator project limits local runs to 20 vertices.')
    out=new_dir(output)
    write_json(out/'config.json',cfg)
    write_json(out/'graph.json',problem.to_dict())
    theta0=initialize(cfg['p'],cfg['initialization'],cfg['seed'])
    backend=make_backend(cfg['framework'],problem,cfg['training_shots'],cfg['seed'],cfg.get('device','lightning.qubit'))
    args=(theta0,cfg['optimizer'],cfg.get('steps'),cfg.get('learning_rate'))
    if cfg['framework']=='pennylane':
        theta,history=backend.optimize(*args,cfg.get('qng_regularization',1e-6))
    else:
        adam_options={k:cfg[k] for k in ('beta_1','beta_2','noise_factor','tol')} if cfg['optimizer']=='adam' else {}
        theta,history=backend.optimize(*args,cfg.get('epsilon'),cfg.get('grid_size'),**adam_options)
    gamma,beta=parameters(theta)
    run={'schema_version':1,'created_at':now(),'framework':cfg['framework'],'backend':cfg.get('device','lightning.qubit') if cfg['framework']=='pennylane' else 'AerSimulator', 'execution_kind':'simulator','training_shots':cfg['training_shots'],'optimizer':cfg['optimizer'],'seed':cfg['seed'],'problem':problem.to_dict(),'p':cfg['p'],'theta':theta.tolist(),'initial_theta':theta0.tolist(),'gamma':gamma.tolist(),'beta':beta.tolist(),'fingerprint':fingerprint(problem,theta),'resources':logical_resources(problem,cfg['p']),'versions':versions(),'selection':'best grid point' if cfg['optimizer']=='grid' else 'last optimization iterate'}
    if hasattr(backend,'evaluations'): run['training_objective_evaluations']=backend.evaluations
    write_json(out/'parameters.json',run)
    write_json(out/'history.json',history)
    with (out/'history.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['step','expected_cut',*['gamma_'+str(i+1) for i in range(cfg['p'])],*['beta_'+str(i+1) for i in range(cfg['p'])]])
        for row in history: writer.writerow([row['step'],row['expected_cut'],*row['theta']])
    (out/'circuit.qasm').write_text(openqasm2(problem,theta),encoding='utf-8')
    counts=backend.sample(theta,cfg['shots'],cfg['seed']+1)
    result=save_evaluation(out,problem,counts,{**run,'shots_requested':cfg['shots'],'sampling_seed':cfg['seed']+1})
    return result


def load_parameters(path):
    info=read_json(path);problem=MaxCut.from_dict(info['problem']); theta=info['theta']
    gamma,_=parameters(theta)
    if len(gamma)!=info['p'] or fingerprint(problem,theta)!=info['fingerprint']:
        raise ValueError('Invalid or modified parameter checkpoint.')
    return problem,theta,info


def sample_fixed(path, framework, shots, seed, output, device='lightning.qubit'):
    problem,theta,info=load_parameters(path)
    if shots<=0 or seed<0: raise ValueError('Invalid shots or seed.')
    if problem.n>20: raise ValueError('Local simulation limited to 20 vertices.')
    out=new_dir(output)
    backend=make_backend(framework,problem,None,seed,device)
    counts=backend.sample(theta,shots,seed)
    return save_evaluation(out,problem,counts,{'created_at':now(),'problem':problem.to_dict(),'theta':theta,'p':info['p'],'fingerprint':info['fingerprint'],'framework':framework,'backend':device if framework=='pennylane' else 'AerSimulator','execution_kind':'simulator','shots_requested':shots,'sampling_seed':seed,'resources':logical_resources(problem,info['p']),'versions':versions()})


def validate_frameworks(graph_path, p=1, seed=42, index_base=0):
    """Same parameters, not a comparison of two differently trained optimizers."""
    problem=load_graph(graph_path,index_base=index_base)
    if not 1<=p or problem.n>16: raise ValueError('Validation requires p>=1 and n<=16.')
    theta=initialize(p,'uniform',seed)
    pl=make_backend('pennylane',problem,None,seed)
    aer=make_backend('qiskit',problem,None,seed)
    a,b=pl.probabilities(theta),aer.probabilities(theta)
    error=float(np.max(np.abs(a-b)))
    if not np.allclose(a,b,rtol=1e-6,atol=1e-8): raise AssertionError(f'Probability mismatch: {error}')
    expected_pl,expected_aer=pl.expected(theta),aer.expected(theta)
    if not np.isclose(expected_pl,expected_aer,rtol=1e-6,atol=1e-8): raise AssertionError('Expected cut mismatch.')
    return {'max_probability_error':error,'theta':theta.tolist(),'expected_cut_pennylane':expected_pl,'expected_cut_qiskit':expected_aer,'graph':problem.name,'status':'passed'}
