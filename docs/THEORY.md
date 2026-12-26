# Theory: immediate versus lasting damage under replay

Notation. theta: weights (p of them). M: buffer of m examples, c outputs. O: the population of old knowledge.
F_M, F_O: Gauss-Newton matrices of the buffer loss and the old population loss. P: orthogonal projector onto range(F_M).
D: a proposed update. eta: replay step size. tau = eta * (number of replay steps).

**Assumptions (A).** Along the replay phase, outputs are linear in the weights, both losses are quadratic in the outputs with fixed curvature, and
replay follows gradient flow on the buffer loss alone. These are strong. Experiment E1 measures where they fail.

## Proposition 1 (lasting damage)
Run replay for time tau from theta + D and from theta (the control). Let theta_tau be the control endpoint and g_tau = grad L_O(theta_tau). Under (A)

    V_tau(D) := L_O(theta+D after replay) - L_O(theta after replay) = <g_tau, D_tau> + 1/2 D_tau' F_O D_tau,   D_tau = exp(-tau F_M) D.

*Proof.* The buffer gradient is affine: grad L_M(x) = grad L_M(theta) + F_M (x - theta). The difference of the two trajectories obeys
d(delta)/dt = -F_M delta with delta(0) = D, so delta(tau) = D_tau. L_O is quadratic, so expanding around theta_tau gives the claim. QED

*Limits.* tau = 0 is the usual interference measure (first-order term: GEM/A-GEM; whole expression: MIR on O). As tau grows, D_tau -> (I-P) D:
only the part of the update that the buffer cannot see survives.
*Prior art.* The propagator exp(-tau F) is the one used by SOURCE (Bae et al. 2024) for training-data attribution. Using it forwards,
with the replay buffer as the training set, to value an update before committing it is what we add. The algebra is not new.

## Proposition 2 (immediate damage does not determine lasting damage)
If 0 < rank(F_M) and range(F_O) is not contained in range(F_M), then for any a > 0 and b > 0 there are updates D1, D2 with
V_0(D1) >= a, V_inf(D1) <= 0 and V_0(D2) <= 0, V_inf(D2) >= b, provided F_O is nonzero on range(F_M) g_inf != 0 on the complement, and (for D2) the reachability condition stated in the proof.
Under these conditions no function of V_0 alone, monotone or not, bounds V_inf.
*Proof.* Take D1 in range(F_M) with F_O D1 != 0, scaled up: V_0 grows quadratically while (I-P) D1 = 0 gives V_inf = 0.
Take u orthogonal to range(F_M) with <g_inf,u> > 0, scaled so that V_inf(u) >= b. V_inf ignores any component w in range(F_M), because (I-P) w = 0.
So V_0(u+w) <= 0 is reachable exactly when moving from theta+u *within* range(F_M) can lower L_O by at least V_0(u). (Starting from theta+u matters: F_O couples
u and w, so the decrease available from theta is not enough.) The second half holds under that extra condition. QED

## Proposition 3 (what protection must cover, and what it costs)
(a) The worst-case lasting quadratic damage over ||D|| <= 1 is 1/2 lambda_max((I-P) F_O (I-P)).
(b) It is zero for every D iff range(F_O) is contained in range(F_M).
(c) Suppose updates are also confined to the complement of an r-dimensional protected subspace. Then zero worst-case damage requires
    **m (c-1) + r >= rank(F_O)**.
*Proof.* (a),(b): (I-P) F_O (I-P) is PSD and vanishes iff F_O^{1/2}(I-P) = 0. (c): each softmax example contributes curvature of rank at most c-1,
so rank(F_M) <= m(c-1); directions neither replayed nor protected must lie in ker F_O, whose codimension is rank(F_O). QED
*Not tight.* (c) is necessary, not sufficient. The sharp requirement is r >= rank((I-P) F_O (I-P)). For generic subspaces that rank stays at
min(rank F_O, p - rank F_M): in the numerical check rank(F_O)=12 and rank(F_M)=6, the bound asks for r >= 6, and r = 12 is needed. A buffer that only
partly overlaps old knowledge tilts the unprotected directions; it does not remove them.
*Exchange rate.* A stored example costs one byte per input feature and removes up to c-1 directions across all layers. A sketch vector for one layer
costs four bytes per feature and removes every update of that layer driven by that input direction. Which is cheaper is empirical (E2).

## Proposition 4 (no indefinite learning at fixed capacity)
(a) *Rank.* In the linearised model, if task t adds at least e > 0 new directions to rank(F_1 + ... + F_t), zero worst-case forgetting with
    successful learning is possible for at most p/e tasks.
(b) *Information.* Let tasks be independent and let answering task t's queries within tolerance need I bits about task t. A learner whose whole state
    (weights and memory) has B bits can stay within tolerance on at most B/I tasks.
*Proof.* (a) ranks are bounded by p. (b) I(state; all tasks) >= sum_t I(state; task t) >= T I by independence, and I(state; .) <= B. QED
So "indefinite" learning requires growth, tasks that share structure (e -> 0), or deliberate forgetting. Compare Knoblauch et al. 2020
(optimal continual learning needs perfect memory) and Chen, Papadimitriou & Peng 2022 (memory linear in the number of tasks).

## Remark 5 (the probe paradox)
Proposition 1 needs g_tau, the held-out gradient on old knowledge. Estimating it takes old examples that are *not* rehearsed.
Used as a constraint, a probe of m_p examples removes one direction per step. Rehearsed, the same bytes remove up to m_p (c-1) directions.
So a signal that predicts lasting damage best may still be worth less than spending its memory on replay. H9 and the `gate` method test this.

## Where the theory should break
Relu patterns change under large updates, so D_tau misdescribes the path. E1 repeats the test at ten times the step size to look for this.
