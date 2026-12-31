from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import hashlib
import json
import platform


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False,default=str)+'\n',encoding='utf-8')
    temporary.replace(path)


def new_dir(path):
    path=Path(path)
    path.mkdir(parents=True,exist_ok=False)
    return path


def versions():
    result={'python':platform.python_version()}
    for package in ['numpy','pennylane','pennylane-lightning','qiskit','qiskit-aer','qiskit-algorithms','quafusqc','qiskit-quantuminspire','quantuminspire']:
        try: result[package]=version(package)
        except PackageNotFoundError: pass
    return result


def fingerprint(problem,theta):
    payload={'n':problem.n,'edges':problem.edges,'theta':list(map(float,theta)), 'convention':'H_C=(W-ZZ)/2; RZZ(-gamma*w)'}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
