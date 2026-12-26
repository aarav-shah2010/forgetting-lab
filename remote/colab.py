"""Free Colab CPU runtime (uploads only cl/, experiments/, tests/).
usage: colab.py up | push | run "<shell>" [timeout] | bg NAME "<shell>" | get REMOTE LOCAL | down"""
import io, os, subprocess, sys, tarfile, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); S = os.environ.get('CS', 'plasticity'); LAB = os.environ.get('LAB', '/content/lab'); T = tempfile.mkdtemp()
def colab(*a):
    try: r = subprocess.run(['colab', *a], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired: print('client timed out (remote job unaffected)'); return 1
    print('\n'.join(l for l in (r.stdout + r.stderr).splitlines() if l.strip() and not any(w in l for w in ('new version', 'colab update', 'silence this')))); return r.returncode
def py(code, to='60'):
    p = T + '/c.py'; open(p, 'w').write(code); return colab('exec', '-s', S, '-f', p, '--timeout', to)
c = sys.argv[1]
if c == 'up': colab('new', '-s', S)
if c == 'down': colab('stop', '-s', S)
if c == 'push':
    with tarfile.open(T + '/code.tgz', 'w:gz') as t:
        for d in ('cl', 'experiments', 'tests'):
            for f in sorted(os.listdir(os.path.join(ROOT, d))):
                if f.endswith('.py'):
                    ti = t.gettarinfo(os.path.join(ROOT, d, f), f'{d}/{f}'); ti.uid = ti.gid = 0; ti.uname = ti.gname = ''
                    t.addfile(ti, open(os.path.join(ROOT, d, f), 'rb'))
    colab('upload', '-s', S, T + '/code.tgz', '/content/code.tgz')
    py("import subprocess;print(subprocess.run('mkdir -p LAB/results/tune LAB/results/final && tar xzf /content/code.tgz -C LAB && ls LAB',shell=True,capture_output=True,text=True).stdout)".replace('LAB', LAB))
ENV = f"import os,subprocess;os.chdir('{LAB}');E=dict(os.environ,MNIST_DIR='/content/mnist',PYTHONPATH='{LAB}',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1');"
if c == 'run': py(ENV + f"r=subprocess.run(['bash','-c',{sys.argv[2]!r}],env=E,capture_output=True,text=True);print(r.stdout[-9000:],r.stderr[-3000:])", sys.argv[3] if len(sys.argv) > 3 else '60')
if c == 'bg': py(ENV + f"p=subprocess.Popen(['bash','-c',{sys.argv[3]!r}],env=E,stdout=open('results/{sys.argv[2]}.log','w'),stderr=subprocess.STDOUT,start_new_session=True);print('started',p.pid)")
if c == 'get': colab('download', '-s', S, sys.argv[2], sys.argv[3])
