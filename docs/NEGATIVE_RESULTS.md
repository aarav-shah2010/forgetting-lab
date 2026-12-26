# What did not work

1. **Energy outside the buffer's reach does not predict lasting damage** (H5, registered as P2). Rank correlation .08 / .07 / .28 on rotated / permuted / class
   streams. The sign of an effect matters and an energy has none.
2. **The filtered probe did not win everywhere** (P4). Registered for three streams, it beat true immediate damage on rotated digits (+.31) and new classes (+.46)
   but not on permuted digits (+.08, interval -.08 to .24). There an unfiltered held-out gradient does as well.
3. **It weakens while a new task is being learned.** Correlations at H=100 fall to .41 / .18 / .07. That is the situation a learner is actually in.
4. **It breaks for large updates.** At ten times the step size its advantage is gone on permuted digits and reversed on new classes.
5. **It does not help in the transformer** within a single text source.
6. **Protecting only what the buffer cannot reach loses** (H6). `cpr` is 3.6 to 6.3 points below plain replay on all four streams (intervals exclude zero; after correction only permuted digits is significant). The bytes for its sketch cost 82 of
   200 images, and it gives up the learning speed that whitening all inputs brings.
7. **Valuing memories by predicted lasting effect does not help** (H10). `xlr` does not beat plain replay on any stream (-0.3 to -1.2 points) at hundreds of extra passes per step. In tuning, its
   myopic version (no filter) was chosen on two of four streams.
8. **A quarantined probe is not worth its memory** (H9). `gate` never clearly leads plain replay (-2.3 to +0.5 points), and tuning chose the unfiltered version on three of four streams.
9. **A learned value model adds nothing** (H12). It transfers only when the filtered probe is among its inputs.
10. **Loss and gradient-norm profiles do not say which domain suffers** (H8). Always guessing the most common answer is better.
11. **LPR's lead does not last over 40 tasks.** +0.7 points, interval -0.7 to 2.0. DER++ keeps +5.6.

## Mistakes caught on the way
- An early sketch kept an uncharged queue of activations, which favoured our method. Removed before any reported run.
- Learning rates were first capped at .2, the value every method picked. Two higher values were added for all methods.
- One diverging configuration aborted a tuning job, which had silently denied eight methods their higher learning rates. Fixed, tested and rerun.
- Pooling text sources made immediate damage look like a strong predictor in the transformer (.66); within one source it is .22 with a wide interval.

## Not done
H11, H13 and H16 were not tested. The authors' code of the baselines was not run. No model larger than 117k weights was trained.
