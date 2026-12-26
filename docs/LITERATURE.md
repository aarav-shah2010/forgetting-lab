# Literature: what is known, and what was actually read

Reading level: **F** full text or method section read; **P** part of the text, rest via an automated summary; **S** abstract, search snippet or secondary page only.
Claims marked S should be checked against the paper before being cited in a submission.

## Closest to this project
| Work | What it does | Reading | Consequence for us |
|---|---|---|---|
| Hidekel & Raviv 2026, *Catastrophic Forgetting is Low-Rank* ([2606.18024](https://arxiv.org/abs/2606.18024)) | Closed-form old-output drift before training on the new task: -K_AB (K_BB+lambda I)^-1 r_B. Frozen features, MSE, task level | P | Predicting forgetting before an update is **not new** |
| Störk 2026, *Interference and Retention* ([2607.09202](https://arxiv.org/abs/2607.09202)) | Damage = 1/2 D' Sigma D with frozen features; path-averaged curvature otherwise; gates gradients by signed overlap; warns that train-anchored gates protect noise | P | Quadratic interference energy and gating are **not new** |
| Yoo et al. 2024, *Layerwise Proximal Replay* ([2402.09542](https://arxiv.org/abs/2402.09542)) | Replay plus preconditioner (I + w Z'Z)^-1 from buffer activations. Fixed strength; no per-update prediction; argues hard projection fights replay | P | Main algorithmic baseline |
| Lai et al. 2026, *Beyond Myopic Alignment* (LOR) ([CVPR page](https://cvpr.thecvf.com/virtual/2026/poster/39883)) | Samples look-ahead states along mixes of new and replay gradients, minimises a soft worst case | S | Look-ahead training is **not new**; not reimplemented, because the method section was not accessible |
| Daxberger et al. 2023 ([code](https://github.com/team-approx-bayes/ewc-fr-replay)) | Replay + functional + weight regularisation; Fisher reportedly restricted to data outside memory | S | Closest to complement protection; our `cpr_add` ablation is the additive analogue |
| Bae et al. 2024, *SOURCE* ([2405.12186](https://arxiv.org/abs/2405.12186)) | Attribution through segments with stationary curvature, propagator exp(-tau H) | S | **Our replay filter uses the same algebra**, run forwards |
| Mahdaviyeh et al. 2025 ([2506.04377](https://arxiv.org/abs/2506.04377)) | In linear regression, few replay samples can increase forgetting by reshaping null spaces | S | Replay's blind subspace is known to matter in theory |
| De Lange et al. 2023, *stability gap* ([2205.13452](https://arxiv.org/abs/2205.13452)) | Forgetting at task switches is largely transient | S | Suggests, but does not test, that per-update damage is transient |

## Baseline families
| Family | Representative | Core rule | Limitation that matters here | Reading |
|---|---|---|---|---|
| Quadratic penalties | EWC, SI, MAS; Yin et al. 2020 ([2006.10974](https://arxiv.org/abs/2006.10974)) | anchor weights by importance | 4-8 bytes per weight; diagonal curvature | S |
| Curvature view | Mirzadeh et al. 2020 ([2006.06958](https://arxiv.org/abs/2006.06958)) | near an optimum, forgetting ~ 1/2 Dw' H Dw | bound uses the top eigenvalue | F (eq. 3-5) |
| Trust region | NCL, Kao et al. 2021 ([2106.08085](https://arxiv.org/abs/2106.08085)) | precondition by the prior precision | needs task boundaries (stated) | P |
| Gradient constraints | GEM, A-GEM ([1812.00420](https://arxiv.org/abs/1812.00420)), OGD ([1910.07104](https://arxiv.org/abs/1910.07104)), GPM | remove conflicting or old directions | first-order; protected space grows with tasks | S |
| Replay | ER; DER++ ([2004.07211](https://arxiv.org/abs/2004.07211)) | rehearse stored examples or logits | buffer overfitting | S |
| Replay selection | MIR ([1908.04742](https://arxiv.org/abs/1908.04742)) | replay items whose loss rises most after a virtual step | myopic; extra passes | F (Alg. 1) |
| | ASER ([2009.00093](https://arxiv.org/abs/2009.00093)) | KNN-Shapley value of buffer items | KNN proxy | P |
| | Sun et al. 2023 ([2304.10177](https://arxiv.org/abs/2304.10177)) | second-order influence between selection rounds | inverse-Hessian products | P |
| Data valuation | In-Run Data Shapley ([2406.11011](https://arxiv.org/abs/2406.11011)) | per-step Taylor value of examples | values the step, not what later training undoes | S |
| Plasticity | Dohare et al. 2024 ([Nature](https://www.nature.com/articles/s41586-024-07711-7)); *Spectral collapse* ([2509.22335](https://arxiv.org/abs/2509.22335)) | re-initialise low-utility units; keep curvature rank | separate from forgetting | S |
| Shallow vs deep forgetting | Lanzillotta et al. 2025 ([2512.07400](https://arxiv.org/abs/2512.07400)) | small buffers keep features, big ones needed for the head | no algorithm | P |
| LLM continual pretraining | Replay on Demand ([2609.40089](https://arxiv.org/abs/2609.40089)) | adaptation and replay candidates compete on reducible loss | reactive | P |
| Limits | Knoblauch et al. 2020 ([2006.05188](https://arxiv.org/abs/2006.05188)); Chen et al. 2022 ([2204.10830](https://arxiv.org/abs/2204.10830)) | optimal CL needs perfect memory; memory linear in tasks | worst case | S |

## Gap this project tests
Interference scores in the works above rate an update by its immediate effect (MIR, GEM, In-Run Shapley, Störk's energy) or by a converged task-level
effect without replay (Hidekel & Raviv). I found no work measuring, per update, whether immediate damage predicts the damage left **after replay continues**.
That absence is based on about 15 searches, not a systematic review.

Not covered: code of the published baselines was not inspected or run; baselines here are our own implementations from the papers' equations.
