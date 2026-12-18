# sb26-billing-audit

Code and per-scenario results for the NeurIPS 2026 Smart Buildings Challenge final paper
"Where the Score Comes From: A Component and Billing Audit of Analytical HVAC Control Before and After a Simulator Fix": a billing audit of tank strategies across the
organisers' simulator fix, a map of the remaining loss, and a two-setting variant of the public srr controller (srr-s255) evaluated
on a selection (stress) set and on a hold-out set that was scored once.

## Layout

| Path | Content |
|---|---|
| `policies/` | Policies as single Python files. They subclass the public controllers of Wu, Jazivxt and penguin069 (Kaggle notebooks, Apache 2.0), which are included in the same files. srr-s255 is `SmoothRefinedRecoveryPolicy` in `policies/penguin_hs_var.py` with parameters `standby_minimum=255.0, standby_maximum=315.0`. |
| `tools/kaggle_eval.py` | Builds the Kaggle CPU notebook that runs 30 scenarios in four processes and writes `eval_results.json` (per-scenario score and reward decomposition). |
| `tools/gen_stress_set.py`, `tools/pack_stress_set.py` | Stress (selection) set: 6 perturbed buildings x 5 harsh one-week weathers (20 Nov 2026). |
| `tools/gen_holdout_set.py` | Hold-out set: 6 new buildings x 5 unused 30-day weathers, generated after both final submissions were fixed (10 Dec 2026) and scored once. |
| `tools/measure_hws.py`, `tools/heat_split.py`, `tools/*_trace.py` | Step-level logging used for the billing audit and the remaining-loss map. |
| `tools/paper_tables.py`, `tools/paper_figures.py` | Regenerate Tables 1–4 and 6 and both figures from `results/`. |
| `results/kaggle/` | Runs on the original simulator. |
| `results/kaggle-v2/` | Runs on the fixed simulator (development, `stress-*`, `holdout-*`). |
| `paper/` | LaTeX source, tables and figures. |

## Reproducing

1. Clone the official starter kit (https://github.com/smart-buildings-2026/starter-kit) and copy this
   repository's `policies/` and `tools/` into it. The competition data are not redistributed here.
2. Scenario sets: `python tools/gen_stress_set.py` and `python tools/gen_holdout_set.py` rebuild both sets
   with the shipped building generator (seeds and perturbations are written in the scripts and in
   Appendix A of the paper). The simulator is deterministic given the scenario files.
3. Evaluation: `python tools/kaggle_eval.py --policy-file policies/penguin_hs_var.py --class SmoothRefinedRecoveryPolicy --kwargs '{"parameters": {"standby_minimum": 255.0, "standby_maximum": 315.0}}' --name srr-s255 --push`
   (add `--dataset` for the stress or hold-out set; see the script's help).
4. From the repository root, the three commands below reproduce the numerical tables and figures. Table 5 lists the settings directly in the LaTeX source.

       python tools/paper_tables.py
       python tools/paper_figures.py
       python tools/trace_audit.py

The last command reads the reduced diagnostic runs in §4 and §6 and writes Table 7. The summary contains 30 paired tank-only runs (starter kit 1a2ec6b), two Fairbanks 1 checks with both changes (1fb7560), and the Fairbanks standby replays for both the selection and hold-out buildings. The discharge summary supplies the return temperatures and mean gas rates used in Figure 1. The policy choices preceded the hold-out evaluation. Later replays served only to measure heat and temperatures.

The component check for the 30 hold-out cells uses the archived scores.

    python tools/standby_components.py results/kaggle-v2/holdout-srr results/kaggle-v2/holdout-srr-s255

## Licence

Apache License 2.0 (see `LICENSE` and `NOTICE`). The public controllers that the policies build on are
by their Kaggle authors and keep their attribution in the source files.
