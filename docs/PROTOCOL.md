# Protocol

## Data discipline
train 50k / diag 5k / tune 5k / test 10k. `diag` gives counterfactual truth in E1. `tune` picks hyper-parameters in E2+.
`test` is read only by final-reporting scripts, once hyper-parameters are frozen. Tuning seeds and reporting seeds are disjoint.

## E1: what predicts the damage of one update?
State: MLP trained on k old domains with reservoir replay, then a new domain arrives.
For each candidate update D_i: clone the network, apply D_i, record
- V0_i = L_old(theta + D_i) - L_old(theta) on `diag`
- VH_i = L_old(theta_H^i) - L_old(theta_H^control), where both clones then take the *same* H replay steps (common random numbers).
Two continuations: `replay` (buffer only) and `mixed` (new-domain batch + buffer batch).
Predictors see only the network, the buffer and running statistics - never `diag`.
Primary metric: Spearman rho within a state, averaged over states and seeds. All updates are scaled to equal norm, so norm alone cannot score.
Pilot seeds 0-3 (used to debug). Confirmatory seeds 100-115, run once.

Predictions registered before running:
 P1 the exact buffer look-ahead (MIR-style) leads at H=0 and loses ground as H grows;
 P2 the reach residual overtakes total drift and buffer look-ahead by H=100 under `replay`;
 P3 a held-out probe beats a rehearsed probe of equal size at H=0.
If P2 fails, H5 is recorded as falsified and H6 loses its rationale.

## E2+: algorithm comparison
Equal bytes: every method gets the same total budget; statistics are paid for by removing buffer images
(uint8 image = side^2 + 1 bytes; statistics at float32). Same gradient-step count; extra forward/backward passes reported.
Each method gets the same number of tuning trials on `tune` with tuning seeds. Paired differences over reporting seeds with bootstrap 95% CIs.

### E1 pilot outcome and amendment (written before the confirmatory run)
Pilot (seeds 0-1; three update sizes): P1 held. **P2 failed**: the unsigned reach-residual energies (`reach_layer`, `reach_ntk`) do not
predict lasting damage. What worked was signed: push the update through linearised replay, then evaluate a quarantined probe (`filter_probe`).
It worked at the normal step size and broke at 10x-40x. This is a post-hoc finding, so it is re-registered and tested on fresh seeds:
 P4 at normal step size, replay continuation, H=100: rho(filter_probe) - rho(TRUE V0) > 0 in all three scenarios (95% bootstrap CI over seeds);
 P5 under the mixed continuation the advantage shrinks; `filter_mix_probe` is not assumed to win;
 P6 at 10x step size the advantage disappears.
Confirmatory seeds: 100-115 (normal size), 100-107 (10x).
Compute amendment (no confirmatory result had been inspected): `filter_mix_probe` dropped from the confirmatory run (its 3000x3000
eigendecomposition dominated cost); all runs pinned to one BLAS thread, at most 4 processes. P5 now concerns `filter_probe` only.

### E2 amendment (after seeing perm tuning for er and cpr only; no test data read)
Added `xlr`, a zero-memory use of the E1 finding: cross-fitted, replay-filtered value scores choose which buffer items to rehearse.
hz=0 is its myopic ablation. Same 12 tuning trials. Strength grid for preconditioned methods moved from {.03,.3,3} to {.3,3,30} because the lower values had no effect.

### E2 amendment 2 (after perm tuning; no test data read)
Every method chose the largest learning rate, so the grid was clipped. All methods get two more learning rates (.4, .8): 18 trials each.
Added the H19 control `lpr_new` and the combination `lpr_der` (the LPR paper also reports LPR on DER).

### E2 final plan (written before any test-set read)
Hyper-parameters frozen in results/best.json. Seeds 200-209 (main table), 200-207 (sweeps), test split, 14 methods.
Primary contrast per scenario: each method minus `er`, paired by seed, bootstrap 95% CI. Holm correction across methods within a scenario for claims of a win.
Registered expectations from tuning: lpr, derpp, lpr_der beat er on perm; cpr loses to er (H6 false); xlr and gate do not beat er; lpr_new matches lpr's
learning speed but not its accuracy (H19 false). Conflict and recur reuse the perm hyper-parameters. T=40 uses 100 batches per task.

### Changes made after the final plan, before any final run
- **Crash fixed.** At learning rate .8 some networks diverged to NaN and an eigendecomposition aborted the whole tuning job, so on `perm` eight methods
  had silently missed their extra learning rates. Non-finite matrices are now replaced by the identity (finite ones are untouched; tested in
  `test_divergence_is_contained`) and the missing trials were rerun, so methods have 18 trials each. Exceptions: `lpr_new` and `lpr_der` have 15
  (they were added later without learning rate .02) and `finetune` has 6 (learning rate only). `agem` and `finetune` picked the lowest learning rate on `perm`, so
  their grid is clipped from below there; both are far behind every other method.
- **Metric added.** Linear CKA of the last hidden layer on old domains, between "just learned" and "end of stream" (representation drift).
- **Test split touched once early.** The smoke test of that metric ran two seeds of `class` through the `--final` path with made-up hyper-parameters and
  40 batches per task. Only the CKA values were printed; nothing was selected or changed because of it.

### E1 post-hoc check (after the confirmatory result)
Correlations were recomputed inside each candidate source (`experiments/e1_within.py`), because the transformer results showed that pooling different
text sources can inflate them. This is exploratory.

### E3 sequential transformer plan (after tuning seed 0, before any test read)
Tuning used 64 stored windows. There, replay ended near a loss of 6.6 on old domains, worse than uniform guessing (4.56), so the setting barely separates methods.
Main setting: 512 windows, seeds 10-14. Harsh setting: 64 windows, seeds 10-12. Learning rates come from the 64-window tuning run on the `diag` split.
Methods: finetune, er, mir. With five seeds the smallest possible two-sided sign-flip p-value is .0625, so only intervals are interpreted.

### Note on absolute accuracy (found while checking a tune-to-test drop of about 5 points in every method)
The planned test read uses the first 2,000 MNIST test images. Those are harder than average: a plain converged MLP gets .942 on the first 5,000 and .970 on
the last 5,000. All methods see the same images, so paired differences are unaffected; absolute accuracies are pessimistic. The plan was not changed.
