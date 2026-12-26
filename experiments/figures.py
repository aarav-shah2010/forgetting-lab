"""Static figures for the manuscript. Reads results/*.json only; skips a figure whose data is missing."""
import json, os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
J = lambda p: json.load(open(p)) if os.path.exists(p) else {}
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'; C = ['#257de0', '#f47230', '#00b894', '#f2a600']
plt.rcParams.update({'font.size': 8.5, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .6, 'axes.axisbelow': True, 'lines.linewidth': 1.8, 'legend.frameon': False, 'pdf.fonttype': 42, 'axes.titlesize': 9, 'axes.titleweight': 'bold'})
SC = dict(rot='Rotated digits', perm='Permuted digits', **{'class': 'New digit classes'}, mixed_shift='Mixed shifts')
NM = dict(er='Replay', lpr='LPR', lpr_new='LPR, recent data only', derpp='DER++', lpr_der='LPR + DER++', mir='MIR', xlr='Cross-fitted (ours)', gate='Lasting gate (ours)', total='Protect everything', cpr='Complement (ours)', cpr_add='Non-memory, additive', agem='A-GEM', ewc='EWC + replay', finetune='No protection')
def save(f, n): f.savefig(f'figures/{n}.pdf', bbox_inches='tight'); f.savefig(f'figures/{n}.png', dpi=170, bbox_inches='tight'); plt.close(f); print('figure', n)
def series(ax, xs, get, S):
    for k, n, c in S:
        v = [get(k, x) for x in xs]
        if any(q is None for q in v): continue
        v = np.array(v); i = np.arange(len(xs)); ax.fill_between(i, v[:, 1], v[:, 2], color=c, alpha=.13, lw=0); ax.plot(i, v[:, 0], color=c, marker='o', ms=4.5, mec='w', mew=.8, label=n)
    ax.set_xticks(range(len(xs)), xs)
E1, W, LM, F = J('results/e1_confirm.json'), J('results/e1_within.json'), J('results/lm_summary.json'), J('results/final_summary.json')
S = [('ceiling', 'Ceiling', '#9a9a9a'), ('true_now', 'True damage right now', C[0]), ('look_buffer', 'Look-ahead on rehearsed memory', C[1]), ('filter_probe', 'Replay-filtered held-out probe', C[2])]
if E1:
    f, A = plt.subplots(1, 3, figsize=(7.2, 2.35), sharey=True)
    for ax, s in zip(A, ('rot', 'perm', 'class')): series(ax, ['0', '1', '10', '100', '300'], lambda k, h: E1[f'1|{s}|replay|{h}'][k], S); ax.set_title(SC[s], loc='left'); ax.set_xlabel('Rehearsal steps after the update'); ax.axhline(0, color=INK2, lw=.7)
    A[0].set_ylabel('Rank correlation with\ntrue remaining damage'); h, l = A[0].get_legend_handles_labels(); f.legend(h, l, loc='upper center', ncol=4, bbox_to_anchor=(.5, 1.1), fontsize=7.8, columnspacing=1.2); f.tight_layout(); save(f, 'fig1_lasting')
if LM:
    f, A = plt.subplots(1, 2, figsize=(5.4, 2.35), sharey=True); T = S[:3] + [('filter', 'Replay-filtered held-out probe', C[2])]
    for ax, (s, t) in zip(A, (('all', 'All candidate updates'), ('legal', 'One text source only'))): series(ax, ['0', '10', '50', '150'], lambda k, h: LM[f'{s}|{h}'][k], T); ax.set_title(t, loc='left'); ax.set_xlabel('Rehearsal steps after the update'); ax.axhline(0, color=INK2, lw=.7)
    A[0].set_ylabel('Rank correlation with\ntrue remaining damage'); h, l = A[0].get_legend_handles_labels(); f.legend(h, l, loc='upper center', ncol=2, bbox_to_anchor=(.5, 1.18), fontsize=7.8); f.tight_layout(); save(f, 'fig2_transformer')
sc = [s for s in ('rot', 'perm', 'class', 'mixed_shift') if f'{s}|er' in F]
if sc:
    f, A = plt.subplots(1, len(sc), figsize=(1.8 * len(sc) + 1.2, 3.1), sharey=True, squeeze=False); A = A[0]; M = [m for m in NM if m not in ('er', 'agem', 'finetune')]; M.sort(key=lambda m: np.mean([F[f'{s}|{m}']['diff'][0] for s in sc]))
    for ax, s in zip(A, sc):
        for i, m in enumerate(M): d = 100 * np.array(F[f'{s}|{m}']['diff']); ax.plot(d[1:], [i, i], color=C[0], lw=1.8); ax.plot(d[0], i, 'o', color=C[0], ms=5, mec='w', mew=.8)
        ax.axvline(0, color=INK2, lw=.8); ax.set_title(SC[s], loc='left', fontsize=8.5); ax.grid(axis='y', visible=False)
    A[0].set_yticks(range(len(M)), [NM[m] for m in M]); f.supxlabel('Final accuracy minus plain replay (percentage points, 95% interval)', fontsize=8.5, color=INK2); f.tight_layout(); save(f, 'fig3_methods')
B = [b for b in ('50', '100', '200', '500', '1000') if ('perm' if b == '200' else f'perm_b{b}') + '|er' in F]
if len(B) > 2:
    f, A = plt.subplots(1, 2, figsize=(6.6, 2.4)); S4 = [('er', 'Replay', C[0]), ('lpr', 'LPR', C[1]), ('derpp', 'DER++', C[2]), ('lpr_der', 'LPR + DER++', C[3])]
    series(A[0], B, lambda k, b: F[('perm' if b == '200' else f'perm_b{b}') + '|' + k]['acc'], S4); A[0].set_xlabel("Memory (images' worth of bytes)"); A[0].set_ylabel('Final accuracy'); A[0].set_title('Memory size', loc='left')
    if 'perm_T40|er' in F:
        for k, n, c in S4: y = F[f'perm_T40|{k}']['seg_online']; A[1].plot(range(1, len(y) + 1), y, color=c)
        A[1].set_xlabel('Task number'); A[1].set_ylabel('Accuracy while learning'); A[1].set_title('Forty tasks in a row', loc='left')
    h, l = A[0].get_legend_handles_labels(); f.legend(h, l, loc='upper center', ncol=4, bbox_to_anchor=(.5, 1.08), fontsize=7.8); f.tight_layout(); save(f, 'fig4_scaling')
