# PROGRESS

| id | title | status | key result |
| --- | --- | --- | --- |
| 0.1 | Repository skeleton | done | tree + first commit |
| 0.2 | Environment | done | Python 3.13.15 venv, TF-CPU 2.22.0, complex128 matmul + GradientTape OK |
| 0.3 | Reference intake | done | docs/reference_notes.md |
| 1.1 | Materials library | done | 15 materials; 5 verified vs refractiveindex.info (<2 %) |
| 1.2 | BK7 check | done | Sellmeier n(0.633)=1.51509 |
| 1.3 | Samples | done | 10 presets |
| 1.4 | Configuration enumerator | done | 372 configs, 84 combos, unique one-hots |
| 2.1 | NumPy TMM | done | max abs(R-R_tmm)=1.27e-12, 1 point refereed by mpmath (ours 4.6e-13 from exact) |
| 2.2 | Physics unit tests | done | Fresnel <1e-13, TIR R=1 <1e-12, R in [0,1], zero-thickness OK |
| 2.3 | Exact metrics | done | 3-stage zoom, top-3 candidates; 13 ms/design |
| 2.4 | Metric accuracy test | done | 300 designs: max dtheta 8.4e-6 deg, FWHM rel 2.6e-5, dRmin 1.5e-7 |
| 2.5 | Wark 2005 regression | done | theta_c 50.910 (50.91), conv FWHM 1.186 (1.19), LRSPR 0.1456 (0.146), best Au 30 nm |
| 2.6 | Physics screens | done | rule change: own-sample theta_c; Spearman 0.93/0.98/0.99 (legacy), 0.90/1.00/0.94 (project); CYTOP best 1.335, MgF2 best 1.38 |
| 3.1 | TF TMM implementation | done | tf.function TMM, element-wise 2x2, XLA variant |
| 3.2 | TF/NumPy parity | done | 1000 designs incl. extremes: max abs(R_tf-R_np)=6.6e-13 |
| 3.3 | Gradient check | done | vs mpmath FD: median rel 9.4e-9, p99 2.0e-5 (abs floor 2.3e-11) |
| 3.4 | Speed | done | 256x801x2 fwd+bwd: graph 300 ms, XLA 210 ms (exp-trick 228 ms); 150 ms not reached |
| 4.1 | Window finder | done | windows identical to exact metrics on 3000 dataset designs (8.5 ms/design) |
| 4.2 | Differentiable metric variants | done | I (IQI crossings, softmin at window edge) and S variants; compiled tf.function core |
| 4.3 | Metric accuracy vs exact | done | (I) FWHM med 1.5e-5; (S) tau=kappa=0.01 FWHM med 5.8e-3; both pass |
| 4.4 | Gradient sanity | done | sign agreement >=99.8%; (I) chosen (FWHM grad err 6e-4 vs 3.1e-3) |
| 4.5 | Feasibility penalties | done | shallow/position/second: 0 on valid design, >0 with finite nonzero grad on failing ones (4 tests pass) |
| 5.1 | Sampler | done | uniform thicknesses in bounds, n_h~U(1.33,1.41), /dn/~U(0.002,0.04) random sign |
| 5.2 | Dataset generation | done | 107,712 valid designs (4.2% acceptance; 187/372 at quota, min 16); 165 mode hops removed |
| 5.3 | Splits | done | train 86,164 / val 10,772 / test 10,776 |
| 5.4 | Exploration figures | done | B8 trends confirmed (buffer matching, S~50, 2D widens dip); docs/dataset.md |
| 6.1 | Nearest-neighbour baseline | done | NN lookup 32.7% success, 0.012 s/target |
| 6.2 | Differential evolution baseline | done | DE 99.7% success, 11.8 s/target (10 proc), 117 s single-process |
| 6.3 | Multi-start gradient baseline | done | multistart 98.7% success, 4.0 s/target (TF + 6 proc, chunks of 75 targets) |
| 6.4 | Baseline table | done | results/tables/baselines.csv |
| 7.1 | Data pipeline | done | data.py: features (6 standardised targets + 15 one-hot), train-set normaliser saved |
| 7.2 | Model | done | model.py: MLP 4x256 SiLU, sigmoid-scaled thickness outputs, float64 to TMM |
| 7.3 | Stage A warm start | done | Stage A 40 epochs, val MSE 0.00134; val success 89.5% before Stage B |
| 7.4 | Stage B physics-in-the-loop | done | 12 epochs (40 min): val subset success 94.4% |
| 7.5 | NN evaluation | done | test: NN-only 94.9% (10,776), per-config table + histograms |
| 7.6 | Refinement | done | test: NN+refine K=100 99.88%; 300 targets 100% at 0.097 s/target |
| 8.1 | Acceptance thresholds | done | all goals met: NN 94.9>=70, refine 99.9>=90 and >=96.7, 122x faster than DE |
| 8.2 | Optimization ladder | done | not needed: all 8.1 goals met on val (0/3 attempts) |
| 8.3 | Ablations | done | keep warm start (+57.5 pts) and (I) (-5.4% FWHM err); drop penalties, theta_c input |
| 8.4 | Seeds | done | 2 seeds: NN-only 94.46+-0.45%, NN+refine 99.85+-0.05% (val) |
| 9.1 | Design tool core | done | filter -> NN over configs -> exact grading -> refine top 20 -> diverse top 5 |
| 9.2 | Robustness | done | 200-sample +-5% Monte Carlo yield + FWHM/theta spread per design |
| 9.3 | Infeasible targets & rules mode | done | closest designs + limiting constraint; rules mode with several NN queries |
| 9.4 | Achievable-region plot | done | achievable_region.png per query |
| 9.5 | Output | done | JSON + markdown + R(theta) plots in results/designs/<ts>/ |
| 9.6 | End-to-end tests | done | 12/12 cases complete, no issues (results/tables/e2e_design.csv) |
| 10.1 | Best designs per case | done | MgF2/Ag/BSA best for all cancer+malaria presets (FoM 1892-3974), CYTOP/Ag/BSA water-like 3251; final_designs.csv |
| 10.2 | Design-space heatmap | done | fom_heatmap.png: 578/840 valid cells after DE polish; 2D never beats BSA (0/463) |
| 10.3 | Publication figures | done | 7 report figures + heatmap + per-preset R(theta), 300 dpi PNG+PDF |
| 10.4 | REPORT.md | done | REPORT.md: method, validation, results, materials map, limitations |
| 10.5 | Beginner documentation | done | docs/EXPLAINER.md + notebooks/walkthrough.py |
| 10.6 | Reproducibility | done | run_all --small passes end to end (tests 22 passed + Wark + screens + small dataset + smoke training); full pytest 23 passed; README |

## Current subtask
none - all subtasks done

## Next step
Hand-over: professor's open questions (CLAUDE.md Part E); optional full run_all to regenerate everything

## Log
- 2026-12-09: started. Python 3.13.15 only available (see DECISIONS.md).
- 2026-12-09: Phases 0-2.5 done. Random-design acceptance 3.4 %.
- 2026-12-09: 2.6: changed theta_c rule (see DECISIONS). 3.x done; TMM step 210 ms.
- 2026-12-09: Compiled TF metric core: 256-design step fwd+bwd ~1.1 s (was minutes, eager). Refinement fixed-shape batch.
- 2026-12-09: Waiting on dataset (190/372 at 83 min). User asked about GPU: declined (fp64, Windows TF, CPU-bound NumPy step; rule 8).
- 2026-12-09: Dataset run 1 crashed (out of memory, 7.2 GB RAM at 92 % load); nothing saved. Added checkpoints, 6 workers.
- 2026-12-09: User: cap ladder at 3 attempts, use 2 seeds.
- 2026-12-09: Phase 5 committed; mode-hop rule added
- 2026-12-09: 4.x done with full dataset
- 2026-12-09: baselines done; RAM limited (0.8 GB free) -> 6 workers
- 2026-12-09: nn_base meets goals on val
- 2026-12-09: ablations done
- 2026-12-10: final model = nn_final_seed1
- 2026-12-10: test eval done
- 2026-12-10: Phase 9 done
- 2026-12-10: 10.6: fixed reason-counter overflow (mode-hop bit) and stale smoke splits in run_all --small; small pipeline green
