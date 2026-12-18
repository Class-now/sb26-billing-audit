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
2. Generate the stress and hold-out scenarios from the starter kit root with its Python environment
   active and `SB_ROOT` unset. Each set pairs six buildings with five weather presets (Appendix A).

   ```bash
   python tools/gen_stress_set.py
   python tools/gen_holdout_set.py
   ```

3. Package the extra data and build one srr-s255 notebook per set. Run these commands from the same
   directory. They write local files only. Each packer puts the scenarios, weather CSVs and
   `sbstress.marker` under `kaggle/datasets/` in a separate directory for each set.

   ```bash
   python tools/pack_stress_set.py
   python tools/gen_holdout_set.py --pack
   ```

   `--dataset` attaches the extra files. Without `--scenarios` the runner also scores the
   development scenarios bundled with the competition data. Pass exactly 30 keys per notebook.
   The trailing slashes in the hold-out keys match the archived `key` values.

   **Stress (selection), 7 days**

   ```bash
   python tools/kaggle_eval.py \
     --policy-file policies/penguin_hs_var.py --class SmoothRefinedRecoveryPolicy \
     --kwargs '{"parameters": {"standby_minimum": 255.0, "standby_maximum": 315.0}}' \
     --name stress-srr-s255 --dataset shotarotakakura/sb-stress-set --steps 2016 \
     --scenarios \
       stress_b1/stress_fairbanks_m8_1 stress_b1/stress_minneapolis_2 stress_b1/stress_minneapolis_6 \
       stress_b1/stress_phoenix_p4_5 stress_b1/stress_singapore_p2_3 \
       stress_b2/stress_fairbanks_m8_1 stress_b2/stress_minneapolis_2 stress_b2/stress_minneapolis_6 \
       stress_b2/stress_phoenix_p4_5 stress_b2/stress_singapore_p2_3 \
       stress_b3/stress_fairbanks_m8_1 stress_b3/stress_minneapolis_2 stress_b3/stress_minneapolis_6 \
       stress_b3/stress_phoenix_p4_5 stress_b3/stress_singapore_p2_3 \
       stress_b4/stress_fairbanks_m8_1 stress_b4/stress_minneapolis_2 stress_b4/stress_minneapolis_6 \
       stress_b4/stress_phoenix_p4_5 stress_b4/stress_singapore_p2_3 \
       stress_b5/stress_fairbanks_m8_1 stress_b5/stress_minneapolis_2 stress_b5/stress_minneapolis_6 \
       stress_b5/stress_phoenix_p4_5 stress_b5/stress_singapore_p2_3 \
       stress_b6/stress_fairbanks_m8_1 stress_b6/stress_minneapolis_2 stress_b6/stress_minneapolis_6 \
       stress_b6/stress_phoenix_p4_5 stress_b6/stress_singapore_p2_3
   ```

   **Hold-out, 30 days**

   ```bash
   python tools/kaggle_eval.py \
     --policy-file policies/penguin_hs_var.py --class SmoothRefinedRecoveryPolicy \
     --kwargs '{"parameters": {"standby_minimum": 255.0, "standby_maximum": 315.0}}' \
     --name holdout-srr-s255 --dataset shotarotakakura/sb-holdout-set --steps 8640 \
     --scenarios \
       holdout_b1/holdout_atlanta_p3_5/ holdout_b1/holdout_denver_m5_3/ holdout_b1/holdout_fairbanks_m4_2/ \
       holdout_b1/holdout_minneapolis_8/ holdout_b1/holdout_singapore_p1_6/ \
       holdout_b2/holdout_atlanta_p3_5/ holdout_b2/holdout_denver_m5_3/ holdout_b2/holdout_fairbanks_m4_2/ \
       holdout_b2/holdout_minneapolis_8/ holdout_b2/holdout_singapore_p1_6/ \
       holdout_b3/holdout_atlanta_p3_5/ holdout_b3/holdout_denver_m5_3/ holdout_b3/holdout_fairbanks_m4_2/ \
       holdout_b3/holdout_minneapolis_8/ holdout_b3/holdout_singapore_p1_6/ \
       holdout_b4/holdout_atlanta_p3_5/ holdout_b4/holdout_denver_m5_3/ holdout_b4/holdout_fairbanks_m4_2/ \
       holdout_b4/holdout_minneapolis_8/ holdout_b4/holdout_singapore_p1_6/ \
       holdout_b5/holdout_atlanta_p3_5/ holdout_b5/holdout_denver_m5_3/ holdout_b5/holdout_fairbanks_m4_2/ \
       holdout_b5/holdout_minneapolis_8/ holdout_b5/holdout_singapore_p1_6/ \
       holdout_b6/holdout_atlanta_p3_5/ holdout_b6/holdout_denver_m5_3/ holdout_b6/holdout_fairbanks_m4_2/ \
       holdout_b6/holdout_minneapolis_8/ holdout_b6/holdout_singapore_p1_6/
   ```

   The notebooks and kernel metadata are in `kaggle/eval/<name>/`. For a Kaggle run under your
   own account, replace `shotarotakakura` in both `dataset-metadata.json` files and create
   private datasets from `sb-stress-set` and `sb-holdout-set`, preserving their directory trees.
   Use your username in both `--dataset` arguments when building the notebooks and in each
   generated `kernel-metadata.json` before running them on Kaggle. Each run writes `eval_results.json`.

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
