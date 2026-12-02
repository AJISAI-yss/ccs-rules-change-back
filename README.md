# Continual learning when rules change and change back

Code, judging scripts, and per-run result logs for the paper *"Continual Learning When Rules Change and Change Back: Gains and Costs of Curiosity and Fast-Slow Dual Memory, a Preregistered Decomposition Study"*.

Code comments and result summaries are mostly in Chinese (the working language of the study); file and function names, and this README, are in English.

## What is here

Section numbers refer to the paper.

| Paper section | What | Run | Summarize / analyze | Results in this repo |
|---|---|---|---|---|
| §6.1–6.6 | Main experiment, environment 1 (CCS vs online replay / periodic retraining / online replay + curiosity) | `run_gpu_g3.py` | `summarize_g3.py`, `eval_g3_ood.py` | `results/g3/*/events.jsonl`, `results/g3_summary.md`, `results/g3_ood_summary.md` |
| §6.7 | Replication in environment 2 | `run_gpu_g3.py --world w2` | `summarize_w2.py` | `results/w2/`, `results/w2_summary.md` |
| §6.8 | Offline consolidation, confirmation in both environments | `run_gpu_g3.py` (`C_sleep`) | `summarize_g3s.py` | `results/g3s_g3/`, `results/g3s_w2/`, `results/g3s_summary.md` |
| §6.9 | Literature baseline (CLS-ER) and storage | `run_gpu_g3.py` (`CLS_ER`, `C_sleep_*`), `tools/cb_select.py`, `tools/cb_refs.py` | `summarize_cb.py` | `results/cb_g3/`, `results/cb_w2/`, `results/cb_summary.md`, `results/cb_refs_*_refs2.json` |
| §6.10, App. B.3 | Width robustness | `run_gpu_g3.py` with `G3_WIDTH` | `summarize_scale.py` | `results/scale_d*/`, `results/scale_summary.md` |
| §6.11, App. B.4 | Additional baselines: online-only (`T_stream`), periodic retraining + online (`T_hybrid`), parameter-matched single memory (`T_online_wide`), gate ablation (`CCS_slowonly`, `CCS_fastonly`), DER++ port (`T_derpp`) | `run_gpu_g3.py` (`--device cuda`) | `summarize_g3.py` with environment variables, e.g. `G3_DIR=results/g3_bl G3_CONDS=CCS,T_stream,T_hybrid G3_BASES=T_hybrid`; `bl2`: `CCS,T_online,T_online_wide`; `bl3`: `CCS,CCS_slowonly,CCS_fastonly` with `G3_BASES=CCS_fastonly`; `bl4`: `CCS,T_online,T_derpp` with `G3_BASES=T_derpp` (use `G3_DIR=results/w2_bl*` and `G3_LABEL=W2` for environment 2) | `results/{g3,w2}_bl{,2,3,4}/`, `results/*_bl*_judge.log` |
| §7.1–7.5 | Mechanism experiments (single-memory dilemma, dual memory, curiosity, slowing-down, surprise-driven compute) | `run_life1.py` … `run_life5.py`, `run_life2e.py`, `run_life4c.py`, `run_rep.py` | `summarize_l1.py` … `summarize_l5.py`, `summarize_l2e.py`, `summarize_l4c.py`, `analyze_threshold_posthoc.py` | `results/life*_summary*.md`, `results/life1/`, `results/life3/`, `results/threshold_posthoc.md` |
| §7.6, App. C | Online self-improvement, measurement of its acceptance test, and the fixed annealing-schedule control (V01e) | `run_v0.py`, `run_gpu_v01.py`, `tools/o1a_gate.py`, `tools/o1b_gate.py`, `run_v01d.py`, `tools/v01e_sched.py`, `run_v01e.py` | `summarize_v0.py`, `summarize_v01.py`, `summarize_v01d.py`, `summarize_v01e.py`, `tools/gate_tables.py` | `results/v0_summary.md`, `results/v01_summary.md`, `results/v01d_summary.md`, `results/v01e_summary.md`, `results/v01e_sched.json`, `results/o1a*/`, `results/o1b*`, `results/gate_tables.md` |
| §7.7, App. H | Situation-dependent learning rule; "viewpoint" mechanism | `run_life6.py`, `run_life7.py`, `run_o6.py`, `run_o6b.py`, `tools/l7_calibrate.py`, `tools/o2_detect.py` | `summarize_l6.py`, `summarize_l7.py`, `summarize_o6.py`, `summarize_o6b.py`, `tools/l7_describe.py`, `tools/o2_describe.py`, `tools/o6_*.py` | `results/life6_summary.md`, `results/life7_summary.md`, `results/o2_summary.md`, `results/o6*_summary.md` |
| §7.8 | Offline consolidation, development + confirmation | `run_gpu_g3.py` (`C_sleep`, `C_half`, `C_bounded`) | `summarize_o4.py dev o4`, `summarize_o4.py confirm o4`, `tools/o4_describe.py` | `results/o4*_summary.md` |
| §7.9 | Correcting curiosity's sampling bias | `run_gpu_g3.py` (`C_iw`, `C_split`, `C_eps75`) | `summarize_o4.py dev o5`, `summarize_o4.py confirm o5` | `results/o5*_summary.md` |
| App. G | t-interval / raw-difference / Holm sensitivity; first-reach threshold sensitivity | — | `tools/t_sensitivity.py`, `tools/threshold_sensitivity.py` | `results/t_sensitivity.md`, `results/threshold_sensitivity.md` |
| Figures | Figs. 1–2 (schematics), 3–6 (life curves, consolidation, CLS-ER trade-off), 7–8 (mechanism) | — | `tools/fig_schematic.py`, `tools/fig3_life_curve.py`, `tools/fig_w2_g3s_cb.py`, `tools/fig_mech.py` | `docs/figures/` |
| App. D | Lean specification of the accept / rollback state machine | — | — | `formal/Guardrail.lean` |

Core library: `ccs/`: environments (`active.py`, `active2.py`, `life4.py`, `growworld.py`, `g3w2.py`), the batched ensemble (`bens.py`), the learner and all conditions of §6 (`g3.py`, built on `v01.py`), the mechanism-experiment learners (`life*.py`, `o6*.py`), and the first self-improving individual (`v0.py`).

## Reproducing

- Python 3.12; PyTorch 2.x (CPU builds work for everything; the §6.1–6.10 experiments were run on an AMD GPU with the ROCm build of PyTorch, the §6.11 baselines on an NVIDIA GPU with CUDA); NumPy; Matplotlib.
- Every run is deterministic given its seed: per-tick random numbers are derived from (seed, tick). Resuming from a checkpoint reproduces an uninterrupted run bit-for-bit on CPU. On GPU, a batch position's parity can change floating-point rounding (App. G), so re-runs may differ in the last digits while the paired comparisons are unaffected. The §6.11 baselines re-ran CCS and the reference conditions on the same GPU, so their comparisons are within one device.
- Only event logs are included, not model checkpoints. The summaries and figures in `results/` and `docs/figures/` can be regenerated from them without re-running any experiment, e.g. `python summarize_g3.py`, `python tools/threshold_sensitivity.py`, `python tools/fig_w2_g3s_cb.py`.
- `run_gpu_*.py` honour a pause flag (`results/.gpu_pause`): a child process checkpoints and exits with code 3 when the flag appears, and the parent resumes it when the flag is removed.

## Preregistration

Every experiment's criteria were written into a version-controlled preregistration document before the run; post hoc changes are logged (paper App. F). Comments in the code refer to its sections as "预注册 §x"; App. I maps the experiment codes used in the code and logs to the paper's sections.

## License

Code: MIT (see `LICENSE`). Result logs, summaries, and figures: CC BY 4.0.
