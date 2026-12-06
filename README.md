# CENG 463 Machine Learning Take-Home Midterm

[Report PDF](Midterm_Report.pdf) · [LaTeX source](Midterm_Report.tex)

The student outcome classification experiments cover Q1, Q2, Q4, and Q5. The concrete strength regression experiments cover Q3. The repository includes fixed partitions, model selection records, saved tables and figures, and predictions from the two completed final evaluations.

## Setup and report

**Reproduction note.** Use Python 3.9.6 and install the pinned dependencies from `requirements.txt`. Data preparation and all 21 development scripts completed in about six minutes on macOS arm64 from a fresh copy of the submission ZIP. The documented commands use Bash and Unix-style paths. To check the preserved final test results, use the commands under **Preserved final runs**. See **Numerical diagnostics** for the `matmul` warnings observed during the runs.

From the repository root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
tectonic Midterm_Report.tex
```

The report builds from the supplied figures and table sources. Section 4 of the report specifies the validation schemes, tuning grids, random seeds, and computing environment. The recorded timing environment was macOS arm64 on an Apple M5 with 16 GB of memory and a one-thread limit for timed fits and predictions.

## Reproduction and verification

### Development runs

Use a separate copy for a fresh development run so the submitted prediction and selection files remain available. After installing the pinned packages, run the commands below from the project root in order. `run_stage1.sh` verifies the original archives and writes processed data, audit files, and fixed split metadata. Subsequent commands write to the matching directories under `outputs/`. The supplied archives and metadata make data preparation independent of a new download.

```sh
bash run_stage1.sh

p=.venv/bin/python
$p scripts/check_preprocessing.py
$p scripts/q1d_leakage_demo.py
$p scripts/q2a_baselines.py
$p scripts/q2b_tuning.py
$p scripts/q2c_validation.py
$p scripts/q2d_class_weight.py
$p scripts/q2e_error_analysis.py

$p scripts/q3a_data_audit.py
$p scripts/q3b_baselines.py
$p scripts/q3c_tree_depth.py
$p scripts/q3d_regularization.py
$p scripts/q3e_validation.py

$p scripts/q4a_baselines.py
$p scripts/q4b_tree_tuning.py
$p scripts/q4c_random_forest.py
$p scripts/q4d_boosting.py
$p scripts/q4e_validation_importance.py

$p scripts/q5a_finalists.py
$p scripts/q5b_robustness.py
$p scripts/q5c_bootstrap.py
$p scripts/q5d_selection.py
```

To verify the recorded Q5(d) decision from its saved timings without new fits, use a separate copy containing the recorded Q5 tables:

```sh
p=.venv/bin/python
$p scripts/q5d_selection.py --from-timing outputs/q5d \
  --out-dir outputs/q5d_rescore
```

For the extra robustness definition, replace the robustness criterion by the reverse min–max score of clean Macro-F1 minus mean corrupted Macro-F1. Reapply each weight vector in `outputs/q5d/q5d_scenarios.csv` to the adjusted criterion and the other four saved Q5(d) scores.

### Preserved final runs

The canonical test records are in `outputs/q5e_final/` and `outputs/q3_final/`. Candidate settings, source hashes, and selection rules are in `outputs/q5e/q5e_frozen_manifest.json` and `outputs/q3/q3_frozen_manifest.json`. The student rehearsal used the training and validation partitions. The concrete rehearsal used synthetic groups.

The commands below document the completed one-time final evaluations. Final mode requires the hash-bound frozen inputs and an unused canonical output directory. Preserve the frozen inputs and output directories with the published report because regenerated development logs and timings can have different bytes.

```sh
# Commands recorded for the two completed one-time final evaluations
p=.venv/bin/python
$p scripts/q5e_final.py --mode final --confirm-final-test
$p scripts/q3_final.py --mode final --confirm-final-test
```

The following commands verify the submitted final outputs in place:

```sh
.venv/bin/python scripts/q3_final.py --verify outputs/q3_final
(cd outputs && shasum -a 256 -c q5e_final_run/q5e_final_outputs.sha256)
(cd outputs/q3_final && shasum -a 256 -c ../q3_final_hashes/q3_final_sha256.txt)
```

For either task, use the recorded fit membership and test predictions to verify partition separation, candidate counts, and metrics. Read the student probabilities with pandas `float_precision="round_trip"` when recomputing AUC. The `shasum` commands above check the external hash records for both final directories.

### Numerical diagnostics

Some dense matrix operations emitted `matmul` runtime warnings on macOS arm64, including 360 LR warnings in the student test and 12 warnings in the concrete final linear fits or predictions. The saved results were finite and passed metric and output checks. A sparse Q1(d) check reproduced every class prediction. Independent development checks used direct products for linear predictions and a Cholesky solution for Ridge. The maximum differences were of order 10⁻¹⁴ MPa in the Q3(b) predictions and 10⁻¹³ in the Ridge coefficients. Student LR uses a fixed tolerance of 10⁻⁴. A tighter-tolerance check changed one of 885 validation decisions. The check did not enter model selection.

### Rebuild the report assets

The two table generators read saved results. The Q2–Q5 generator also writes a SHA-256 inventory of the source CSVs. Experiment plots are embedded from their saved PDFs. Regenerate the table sources and protocol diagram before building the main report with Tectonic:

```sh
p=.venv/bin/python
$p scripts/q1e_report_assets.py
$p scripts/report_assets_q2q5.py
tectonic --outdir report_assets \
  report_assets/q1e_protocol_diagram.tex
tectonic Midterm_Report.tex
```

## Data sources

- Realinho, Vieira Martins, Machado, and Baptista. [Predict Students' Dropout and Academic Success, UCI 697](https://doi.org/10.24432/C5MC89).
- Yeh. [Concrete Compressive Strength, UCI 165](https://doi.org/10.24432/C5PK67).

Both datasets are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The included archives are the original releases. The parsed CSVs and experiment outputs are derived files. Archive hashes and source URLs are in [data/raw/SOURCES.json](data/raw/SOURCES.json).
