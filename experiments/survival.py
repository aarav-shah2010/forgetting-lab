"""Post-hoc: does immediate damage predict lasting damage only when damage survives rehearsal? One point per setting x horizon.
Points share seeds, so they are not independent and no p-value is reported. Writes results/survival.json and figures/fig5_survival."""
import json, numpy as np
from scipy.stats import spearmanr
from experiments.figures import plt, save, C, INK2
E, L = json.load(open('results/e1_confirm.json')), json.load(open('results/lm_summary.json')); P = []
for k, o in E.items():
    sc, s, c, h = k.split('|')
    if h != '0': P.append(dict(group='MLP, normal step' if sc == '1' else 'MLP, 10x step', key=k, survive=o['size_ratio'][0], rho=o['true_now'][0]))
for k, o in L.items():
    a, h = k.split('|')
    if h != '0': P.append(dict(group='Transformer, one source' if a == 'legal' else 'Transformer, sources pooled', key='lm|' + k, survive=o['size_ratio'][0], rho=o['true_now'][0]))
m = [p for p in P if p['group'][0] == 'M']; r = float(spearmanr([p['survive'] for p in m], [p['rho'] for p in m])[0])
lo = [p['rho'] for p in m if p['survive'] < .15]; hi = [p['rho'] for p in m if p['survive'] > .25]
S = dict(rho_mlp=r, n_mlp=len(m), below15=[min(lo), float(np.median(lo)), max(lo)], above25=[min(hi), float(np.median(hi)), max(hi)], points=P); json.dump(S, open('results/survival.json', 'w'), indent=1)
print({k: v for k, v in S.items() if k != 'points'})
f, ax = plt.subplots(figsize=(4.4, 2.9))
for g, c, mk in (('MLP, normal step', C[0], 'o'), ('MLP, 10x step', C[1], 's'), ('Transformer, one source', C[2], 'D'), ('Transformer, sources pooled', C[3], '^')):
    q = [p for p in P if p['group'] == g]; ax.scatter([p['survive'] for p in q], [p['rho'] for p in q], color=c, marker=mk, s=30, edgecolor='w', linewidth=.7, label=g.replace('10x', '10×'), zorder=3)
ax.set_xscale('log'); ax.set_xticks([.003, .01, .03, .1, .3, 1], ['0.3%', '1%', '3%', '10%', '30%', '100%']); ax.minorticks_off(); ax.axhline(0, color=INK2, lw=.7); ax.set_xlabel('Share of the immediate damage that is left'); ax.set_ylabel('Rank correlation, immediate\nvs remaining damage'); ax.legend(fontsize=7.3, loc='upper left'); f.tight_layout(); save(f, 'fig5_survival')
