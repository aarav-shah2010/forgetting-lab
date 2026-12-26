"""Run shell jobs in a PRIVATE Kaggle notebook (free tier). Uploads only cl/, experiments/, tests/.
usage: python remote/launch.py SLUG jobs.txt [--cpu]     then: python remote/launch.py --get SLUG
Each jobs.txt line is one lane: commands in a lane run in order, lanes run in parallel."""
import base64, io, json, os, subprocess, sys, tarfile, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def user():
    t = subprocess.run(['kaggle', 'config', 'view'], capture_output=True, text=True).stdout
    return [l.split(':', 1)[1].strip() for l in t.splitlines() if 'username' in l][0]
RUN = '''import base64, io, os, subprocess, tarfile, time, glob
os.makedirs('/kaggle/working/lab/results', exist_ok=True); os.chdir('/kaggle/working/lab')
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode='r:gz').extractall('.')
env = dict(os.environ, PY='python', MNIST_DIR='/kaggle/input', PYTHONPATH=os.getcwd(), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
print(subprocess.run('nvidia-smi -L; nproc; python -c "import torch,numpy,scipy;print(torch.__version__,numpy.__version__,scipy.__version__)"', shell=True, capture_output=True, text=True).stdout)
t = time.time(); P = [(l, subprocess.Popen(['bash', '-c', l], env=env, stdout=open(f'results/lane{i}.log', 'w'), stderr=subprocess.STDOUT)) for i, l in enumerate(LANES)]
for i, (l, p) in enumerate(P): print('lane', i, 'exit', p.wait(), round(time.time() - t), 's', flush=True)
for f in sorted(glob.glob('results/lane*.log')): print('=====', f); print(open(f).read()[-6000:])
for d in ('cl', 'experiments', 'tests'): subprocess.run(['rm', '-rf', d])
'''
if sys.argv[1] == '--get':
    d = os.path.join(ROOT, 'results', 'kaggle', sys.argv[2]); os.makedirs(d, exist_ok=True)
    subprocess.run(['kaggle', 'kernels', 'output', f'{user()}/{sys.argv[2]}', '-p', d, '-o']); sys.exit()
slug, jobs = sys.argv[1], [l.strip() for l in open(sys.argv[2]) if l.strip() and l[0] != '#']
b = io.BytesIO()
with tarfile.open(fileobj=b, mode='w:gz') as t:
    for d in ('cl', 'experiments', 'tests'):
        for f in sorted(os.listdir(os.path.join(ROOT, d))):
            if f.endswith('.py'):
                ti = t.gettarinfo(os.path.join(ROOT, d, f), f'{d}/{f}'); ti.uid = ti.gid = 0; ti.uname = ti.gname = ''
                t.addfile(ti, open(os.path.join(ROOT, d, f), 'rb'))
with tempfile.TemporaryDirectory() as d:
    open(d + '/run.py', 'w').write(f'CODE = {base64.b64encode(b.getvalue()).decode()!r}\nLANES = {jobs!r}\n' + RUN)
    json.dump(dict(id=f'{user()}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script', is_private=True,
                   enable_gpu='--cpu' not in sys.argv, enable_internet=False, dataset_sources=['hojjatk/mnist-dataset'],
                   competition_sources=[], kernel_sources=[]), open(d + '/kernel-metadata.json', 'w'))
    subprocess.run(['kaggle', 'kernels', 'push', '-p', d] + ([] if '--cpu' in sys.argv else ['--accelerator', 'NvidiaTeslaT4']))
