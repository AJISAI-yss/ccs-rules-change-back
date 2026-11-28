# Continual learning under rules that change and change back

Code and result summaries for the paper *"Continual learning under rules that change and change back: benefits and costs of error-based curiosity and fast/slow dual memory — a pre-registered decomposition study"* (under review; anonymized for double-blind review).

Code comments and result summaries are mostly in Chinese (the working language of the study); file and function names, and this README, are in English.

## What is here

| Paper section | What | Run | Summarize / analyze | Results in this repo |
|---|---|---|---|---|
| §6.1–6.6 | Main experiment, environment 1 (CCS vs online replay / periodic retraining / online replay + curiosity) | `run_gpu_g3.py` | `summarize_g3.py`, `eval_g3_ood.py` | `results/g3/*/events.jsonl`, `results/g3_summary.md`, `results/g3_ood_summary.md` |
| §6.7 | Replication in environment 2 | `run_gpu_g3.py --world w2` | `summarize_w2.py` | `results/w2/`, `results/w2_summary.md` |
| §6.8 | Offline consolidation, confirmation in both environments | `run_gpu_g3.py` (`C_sleep`) | `summarize_g3s.py` | `results/g3s_g3/`, `results/g3s_w2/`, `results/g3s_summary.md` |
| §6.9 | Literature baseline (CLS-ER) and storage | `run_gpu_g3.py` (`CLS_ER`, `C_sleep_*`), `tools/cb_select.py`, `tools/cb_refs.py` | `summarize_cb.py` | `results/cb_g3/`, `results/cb_w2/`, `results/cb_summary.md`, `results/cb_refs_*_refs2.json` |
| §6.10 | Width robustness | `run_gpu_g3.py` with `G3_WIDTH` | `summarize_scale.py` | `results/scale_d*/`, `results/scale_summary.md` |
| §7.1–7.5 | Mechanism experiments (single-memory dilemma, dual memory, curiosity, slowing-down, surprise-driven compute) | `run_life1.py` … `run_life5.py`, `run_life2e.py`, `run_life4c.py`, `run_rep.py` | `summarize_l1.py` … `summarize_l5.py`, `summarize_l2e.py`, `summarize_l4c.py`, `analyze_threshold_posthoc.py` | `results/life*_summary*.md`, `results/threshold_posthoc.md` |
| §7.6 | Online self-improvement and measurement of its acceptance test | `run_v0.py`, `run_gpu_v01.py`, `tools/o1a_gate.py`, `tools/o1b_gate.py`, `run_v01d.py` | `summarize_v0.py`, `summarize_v01.py`, `summarize_v01d.py`, `tools/gate_tables.py` | `results/v0_summary.md`, `results/v01_summary.md`, `results/o1a*/`, `results/o1b*`, `results/gate_tables.md` |
| §7.9 | Offline consolidation, development + confirmation | `run_gpu_g3.py` (`C_sleep`, `C_half`, `C_bounded`) | `summarize_o4.py dev o4`, `summarize_o4.py confirm o4`, `tools/o4_describe.py` | `results/o4*_summary.md` |
| §7.10 | Correcting curiosity's sampling bias | `run_gpu_g3.py` (`C_iw`, `C_split`, `C_eps75`) | `summarize_o4.py dev o5`, `summarize_o4.py confirm o5` | `results/o5*_summary.md` |
| App. E | Context-dependent learning rule; "viewpoint" mechanism | `run_life6.py`, `run_life7.py`, `run_o6.py`, `run_o6b.py`, `tools/l7_calibrate.py`, `tools/o2_detect.py` | `summarize_l6.py`, `summarize_l7.py`, `summarize_o6.py`, `summarize_o6b.py`, `tools/l7_describe.py`, `tools/o2_describe.py`, `tools/o6_*.py` | `results/life6_summary.md`, `results/life7_summary.md`, `results/o2_summary.md`, `results/o6*_summary.md` |
| App. D | t-interval / raw-difference / Holm sensitivity; first-reach threshold sensitivity | — | `tools/t_sensitivity.py`, `tools/threshold_sensitivity.py` | `results/t_sensitivity.md`, `results/threshold_sensitivity.md` |
| Figures 3–6 | | — | `tools/fig3_life_curve.py`, `tools/fig_w2_g3s_cb.py` | `docs/figures/` |
| App. A | Lean specification of the accept / rollback state machine | — | — | `formal/Guardrail.lean` |

Core library: `ccs/` — environments (`active.py`, `active2.py`, `life4.py`, `growworld.py`, `g3w2.py`), the batched ensemble (`bens.py`), the learner and all conditions of §6 (`g3.py`, built on `v01.py`), the mechanism-experiment learners (`life*.py`, `o6*.py`), and the first self-improving individual (`v0.py`).

## Reproducing

- Python 3.12; PyTorch 2.x (CPU builds work for everything; the §6 experiments were run on an AMD GPU with the ROCm build of PyTorch); NumPy; Matplotlib.
- Every run is deterministic given its seed: per-tick random numbers are derived from (seed, tick). Resuming from a checkpoint reproduces an uninterrupted run bit-for-bit on CPU. On GPU, a batch position's parity can change floating-point rounding (paper §7.6, App. D), so re-runs may differ in the last digits while the paired comparisons are unaffected.
- The summaries and figures in `results/` and `docs/figures/` can be regenerated from the included event logs without re-running any experiment, e.g. `python summarize_g3.py`, `python tools/threshold_sensitivity.py`, `python tools/fig_w2_g3s_cb.py`.
- `run_gpu_*.py` honour a pause flag (`results/.gpu_pause`): a child process checkpoints and exits with code 3 when the flag appears, and the parent resumes it when the flag is removed.

## Pre-registration

Every experiment's criteria were written into a version-controlled pre-registration document before the run; post-hoc changes are logged. An excerpt with timestamps is given in the paper's Appendix C. Comments in the code refer to its sections as "预注册 §x".

## License

To be decided by the author before public release.
