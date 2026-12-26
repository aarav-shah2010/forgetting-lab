"""Write paper/numbers.tex (macros) and paper/tab_*.tex from results/*.json, so no number in the manuscript is typed by hand."""
import json, os, re
J = lambda p: json.load(open(p)) if os.path.exists(p) else {}
E1, W, LM, F, H12, SEQ = (J(f'results/{n}.json') for n in ('e1_confirm', 'e1_within', 'lm_summary', 'final_summary', 'h12', 'lm_seq_summary'))
SC = dict(rot='Rotated', perm='Permuted', **{'class': 'New classes'}, mixed_shift='Mixed')
NM = dict(er='Replay (ER)', lpr='LPR', lpr_new='LPR, recent data', derpp='DER++', lpr_der='LPR + DER++', mir='MIR', xlr='Cross-fitted (ours)', gate='Lasting gate (ours)', total='Protect everything', cpr='Complement (ours)', cpr_add='Non-memory, additive', agem='A-GEM', ewc='EWC + replay$^\\dagger$', finetune='No protection')
ci = lambda x, d=2, k=1: f'{k*x[0]:.{d}f} {{\\scriptsize[{k*x[1]:.{d}f}, {k*x[2]:.{d}f}]}}'.replace('-', '$-$')
def tab(name, spec, head, rows): open(f'paper/tab_{name}.tex', 'w').write(f'\\begin{{tabular}}{{{spec}}}\\toprule\n' + ' & '.join(head) + '\\\\\\midrule\n' + '\\\\\n'.join(' & '.join(r) for r in rows) + '\\\\\\bottomrule\\end{tabular}\n'); print('table', name)
K = [('ceiling', 'Noise ceiling'), ('true_now', 'True immediate damage'), ('look_buffer', 'Look-ahead, buffer (MIR signal)'), ('look_probe', 'Look-ahead, held-out probe'), ('first_probe', 'Held-out gradient, unfiltered'), ('filter_probe', 'Held-out gradient, replay-filtered'), ('drift_total', 'Total output drift'), ('ewc_diag', 'Diagonal Fisher (EWC)'), ('reach_ntk', 'Energy outside buffer reach')]
S3 = ('rot', 'perm', 'class')
tab('e1', 'lccc', [''] + [SC[s] for s in S3], [[n] + [ci(E1[f'1|{s}|replay|100'][k]) for s in S3] for k, n in K] + [['\\midrule Filtered probe $-$ true immediate'] + [ci(E1[f'1|{s}|replay|100']['P4_gain']) for s in S3], ['Sign flips (fraction)'] + [ci(E1[f'1|{s}|replay|100']['sign_flip']) for s in S3], ['Size, lasting / immediate'] + [ci(E1[f'1|{s}|replay|100']['size_ratio'], 3) for s in S3]])
rows = []
for lab, key in (('Rehearsal only', '1|{}|replay'), ('Rehearsal + new task', '1|{}|mixed'), ('Rehearsal only, $10\\times$ step', '10|{}|replay')):
    for s in S3: o = E1[key.format(s) + '|100']; rows.append([lab if s == 'rot' else '', SC[s]] + [ci(o[k]) for k in ('true_now', 'filter_probe', 'P4_gain')])
tab('robust', 'llccc', ['Continuation', 'Stream', 'True immediate', 'Filtered probe', 'Difference'], rows)
if LM: tab('lm', 'llcccc', ['Candidates', '$H$', 'True immediate', 'Buffer look-ahead', 'Filtered probe', 'Surviving size'], [[('All' if h == '10' else '') if a == 'all' else ('One source' if h == '10' else ''), h] + [ci(LM[f'{a}|{h}'][k]) for k in ('true_now', 'look_buffer', 'filter', 'size_ratio')] for a in ('all', 'legal') for h in ('10', '50', '150')])
s4 = [s for s in SC if f'{s}|er' in F]
if len(s4) == 4:
    M = sorted(NM, key=lambda m: -sum(F[f'{s}|{m}']['acc'][0] for s in s4)); star = lambda o: '$^{*}$' if o['p'] is not None and o['p'] < .05 else ''
    tab('final', 'lcccc', ['Method'] + [SC[s] for s in s4], [[NM[m]] + [(f"{100*F[f'{s}|{m}']['acc'][0]:.1f}" if m == 'er' else f"{100*F[f'{s}|{m}']['acc'][0]:.1f} {{\\scriptsize({100*F[f'{s}|{m}']['diff'][0]:+.1f})}}{star(F[f'{s}|{m}'])}".replace('-', '$-$').replace('+', '$+$')) for s in s4] for m in M])
    tab('detail', 'lccccccc', ['Method', 'Worst task', 'Forgetting', 'BWT', 'FWT', 'After learning', 'While learning', 'Drift (CKA)'], [[NM[m]] + [f"{sum(F[f'{s}|{m}'][k][0] for s in s4)/4:.3f}".replace('-', '$-$') for k in ('worst', 'forget', 'bwt', 'fwt', 'learn', 'online', 'cka')] for m in M])
S = J('results/survival.json'); m = {}
f = lambda x, d=2: f'{x:.{d}f}'.replace('0.', '.', 1) if 0 <= x < 1 else f'{x:.{d}f}'; c = lambda x: f'{f(x[0])}$ [{f(x[1])}, {f(x[2])}]$'.replace('-', '-')
m['LmAll'] = f(LM['all|150']['true_now'][0]); m['LmTen'] = f(LM['legal|10']['true_now'][0]); m['LmOneFifty'] = f(LM['legal|150']['true_now'][0]); m['LmSurv'] = f"{100*LM['all|150']['size_ratio'][0]:.0f}\\%"
m['SurvLow'] = f(S['below15'][1]); m['SurvHigh'] = f(S['above25'][1]); m['SurvHighMin'] = f(S['above25'][0])
d = lambda k: '{:+.1f} points, interval {:.1f} to {:.1f}'.format(*[100 * x for x in F[k]['diff']]).replace('-', '$-$').replace('+', '$+$')
if len(s4) == 4: m['RotSentence'] = f"Its interval excludes zero on all four, though only permuted digits survives the correction. LPR wins clearly on permuted digits only, and on rotated digits it trails plain replay ({d('rot|lpr')})."
if 'perm_T40|er' in F: m['LongSentence'] = f"Over forty tasks, DER++ stays ahead of plain replay ({d('perm_T40|derpp')}) while LPR's lead is gone ({d('perm_T40|lpr')}). Every rehearsing method slowly loses the ability to learn new tasks; the unprotected network keeps least of the old tasks yet does not show this loss, so forgetting and loss of plasticity come apart here."
if SEQ:
    a = SEQ['512']; g = lambda x: f'{x[0]:.2f}'; r = a['er']['learned'][0]
    m['LmSeqSentence'] = f"The transformer learned Python, C, licence text and arithmetic in turn ({a['er']['n']} seeds). With 512 stored windows, mean final loss was {g(a['finetune']['final'])} without rehearsal, {g(a['er']['final'])} with plain replay and {g(a['mir']['final'])} with MIR (MIR minus replay: {a['mir']['diff'][0]:+.3f}, interval {a['mir']['diff'][1]:+.3f} to {a['mir']['diff'][2]:+.3f})".replace('+', '$+$').replace('-0', '$-$0') + f". With 64 windows ({SEQ['64']['er']['n']} seeds) replay ended at {g(SEQ['64']['er']['final'])} and MIR at {g(SEQ['64']['mir']['final'])}: a very small buffer is memorised and barely protects. We did not run DER++, LPR or our own methods on this model."
open('paper/numbers.tex', 'w').write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in m.items())); print('macros', len(m))
