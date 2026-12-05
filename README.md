# CENG 463 Machine Learning Take-Home Midterm

[Report PDF](report.pdf) · [LaTeX source](report.tex)

The student outcome classification experiments cover Q1, Q2, Q4, and Q5. The concrete strength regression experiments cover Q3. The repository includes fixed partitions, model selection records, saved tables and figures, and predictions from the two completed final evaluations.

## Setup and report

Use Python 3.9.6 to match the recorded environment. From the repository root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
tectonic report.tex
```

Appendix A of the report lists the development scripts in order, the report asset generators, the seed and software configuration, and the commands recorded for the final evaluations.

## Reproduction and verification

Use a separate copy for a fresh development run so the submitted prediction and selection files remain available. Run `bash run_stage1.sh` there to check the archives and regenerate the fixed splits, then follow Appendix A for Q1–Q5. The supplied archives and metadata make data preparation independent of a new download.

The following commands verify the submitted final outputs in place:

```sh
.venv/bin/python scripts/q3_final.py --verify outputs/q3_final
(cd outputs && shasum -a 256 -c q5e_final_run/q5e_final_outputs.sha256)
(cd outputs/q3_final && shasum -a 256 -c ../q3_final_hashes/q3_final_sha256.txt)
```

The two final evaluation directories contain the preserved one-time runs. Model settings and selection rules are documented in `outputs/q3/q3_frozen_manifest.json` and `outputs/q5e/q5e_frozen_manifest.json`.

## Data sources

- Realinho, Vieira Martins, Machado, and Baptista. [Predict Students' Dropout and Academic Success, UCI 697](https://doi.org/10.24432/C5MC89).
- Yeh. [Concrete Compressive Strength, UCI 165](https://doi.org/10.24432/C5PK67).

Both datasets are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The included archives are the original releases. The parsed CSVs and experiment outputs are derived files. Archive hashes and source URLs are in [data/raw/SOURCES.json](data/raw/SOURCES.json).
