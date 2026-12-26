"""Poll a Colab session until TOKEN appears in results/LOG (or the job dies). usage: wait.py SESSION LOG TOKEN MAXMIN"""
import os, subprocess, sys, time
s, log, tok, mx = sys.argv[1:]; here = os.path.dirname(os.path.abspath(__file__)); t0 = time.time()
while time.time() - t0 < 60 * float(mx):
    o = subprocess.run([sys.executable, here + '/colab.py', 'run', f'grep -c "{tok}" results/{log}; pgrep -fc experiments/; tail -n 1 results/{log}'], env=dict(os.environ, CS=s), capture_output=True, text=True).stdout.split('\n')
    o = [x.strip() for x in o if x.strip()]
    if o and o[0].isdigit() and int(o[0]) > 0: print('DONE', o); sys.exit()
    if len(o) > 1 and o[1] == '0': print('NOT RUNNING', o); sys.exit(1)
    time.sleep(60)
print('TIMEOUT', o)
