# Forgetting lab

> **Live Demo:** [aarav-forgetting-lab.vercel.app/live.html](https://aarav-forgetting-lab.vercel.app/live.html) — Live in-browser neural network trainer & results dashboard


Can you tell, before committing one training update, how much old knowledge it will cost? And does knowing that help?

**Short answer.** For small networks that rehearse old examples, the damage an update does right away is a poor guide to the damage that is left after
100 more rehearsal steps (rank correlation .20 to .37, where .98 is the ceiling). It becomes a good guide only where much of the damage survives.
A better predictor exists, but the three learning methods built on it did not beat plain replay.

Read next: [paper/main.pdf](paper/main.pdf), [results dashboard](dashboard/index.html), [live demo](dashboard/live.html) (a network trains in the page),
[what did not work](docs/NEGATIVE_RESULTS.md).

## What is supported, and how strongly
| Claim | Evidence | Status |
|---|---|---|
| Immediate damage ranks lasting damage poorly on small networks | registered test, 16 fresh seeds, 3 streams | confirmed |
| A replay-filtered held-out gradient does better | registered for all 3 streams | held on 2 of 3, so the registered prediction failed |
| Immediate damage is informative only where damage survives | 48 MLP settings plus a transformer | found afterwards, needs a fresh test |
| DER++ beats plain replay at equal memory | 10 test seeds, 4 streams | +2.8 to +4.4 points; significant on 3 of 4 after correction |
| LPR beats plain replay | same | clearly on permuted digits only; behind on rotated digits |
| Our methods beat plain replay | same | no |

"Appears new" refers only to the per-update test of immediate against lasting damage, and rests on about 15 searches ([docs/LITERATURE.md](docs/LITERATURE.md)).

## Reproduce
```bash
pip install -r requirements.txt
```
Put the four MNIST `.gz` files in `data/` (checksums are verified in `cl/data.py`) or set `MNIST_DIR`, then:
```bash
./reproduce.sh
```
This runs the tests and rebuilds every table, figure and the dashboard from the stored results. `./reproduce.sh full` reruns all experiments (hours on one core).
The recorded runs used free Colab CPU sessions (Python 3.13, torch 2.14, numpy 2.4); the analysis used the versions in `requirements.txt`. The same seed gave
similar but not bit-identical numbers on the two machines (.908 and .910 in the one value compared).

## Layout
| Path | Contents |
|---|---|
| `cl/` | batched networks, data streams, the replay filter (`reach.py`), 14 learners (`methods.py`) |
| `experiments/` | `e1_*` counterfactual damage, `e2_*` method comparison, `e3_*` transformer, `e4_profile` additivity and profiles |
| `docs/` | [hypotheses and outcomes](docs/HYPOTHESES.md), [protocol with all amendments](docs/PROTOCOL.md), [theory](docs/THEORY.md), [literature](docs/LITERATURE.md) |
| `results/` | raw records (`.jsonl`) and summaries (`.json`) |
| `dashboard/` | results page and live demo; both work offline |
| `remote/` | scripts used to run on Colab |
| `tests/` | 23 tests: gradients, replay filter against brute force, byte budgets, seed isolation, theory checks |

## Limits
Small MLPs on MNIST variants and one 117k-weight character transformer. Baselines are re-implementations from the papers' equations; the authors' code was not run.
No claim is made about large models or about learning forever at fixed capacity (Proposition 4 in the theory note says why that fails).

---

Author: [Aarav Shah](https://github.com/aarav-shah2010) (`aarav-shah2010`)
