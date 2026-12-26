"""Build dashboard/index.html (self-contained) from results/*.json. Every number shown is read from those files."""
import json, os
J = lambda p: json.load(open(p)) if os.path.exists(p) else {}
def slim(x): return round(x, 4) if isinstance(x, float) else {k: slim(v) for k, v in x.items() if k not in ('seg_acc', 'hp', 'order')} if isinstance(x, dict) else [slim(v) for v in x] if isinstance(x, list) else x
D = dict(e1=J('results/e1_confirm.json'), fin=J('results/final_summary.json'), lm=J('results/lm_summary.json'))
open('dashboard/index.html', 'w').write(open('dashboard/template.html').read().replace('/*DATA*/null', json.dumps(slim(D), separators=(',', ':'))))
print('dashboard', os.path.getsize('dashboard/index.html') // 1024, 'KB')
