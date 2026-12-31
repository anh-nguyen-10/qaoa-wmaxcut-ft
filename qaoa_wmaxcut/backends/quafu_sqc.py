import os


BIT_ORDER = 'q0-right'


def manager():
    from quafu import Task
    token=os.environ.get('QUAFU_SQC_TOKEN')
    if not token: raise RuntimeError('QUAFU_SQC_TOKEN is not set.')
    return Task(token)


def list_backends():
    return manager().status()


def check_backend(chip):
    mgr=manager()
    status=mgr.status()
    if chip not in status: raise ValueError('Chip not listed by current Quafu-SQC account.')
    if str(status[chip]).lower() in {'offline','maintenance'}: raise RuntimeError(f'{chip} is unavailable.')
    return mgr


def submit(chip, name, circuit, shots, compiler, mgr=None):
    if shots<=0 or shots%1024: raise ValueError('Quafu-SQC shots must be a positive multiple of 1024.')
    if mgr is None: mgr=check_backend(chip)
    task={'chip':chip,'name':name,'circuit':circuit,'shots':shots,'options':{'compiler':compiler,'correct':False,'open_dd':None,'target_qubits':[]}}
    return str(mgr.run(task))


def fetch(task_id):
    return manager().result(int(task_id))
