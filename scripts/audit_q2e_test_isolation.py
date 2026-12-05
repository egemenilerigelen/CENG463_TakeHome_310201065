"""Q2(e) test-isolation audit. Usage: python scripts/audit_q2e_test_isolation.py <empty temp dir>

Runs the Q2(e) analysis twice into the given directory: (1) with every final-test
feature and label scrambled -> all outputs must be byte-identical to outputs/q2e;
(2) positive control with validation scrambled -> outputs must change.
"""
import hashlib, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from ceng463 import config as C
from ceng463.data import load_student_with_splits
import q2e_error_analysis as Q
S = Path(sys.argv[1])

def scrambled(which):
    def loader():
        df = load_student_with_splits()
        rng = np.random.default_rng(0)
        m = df.split == which
        cols = [c for c in df.columns if c not in ("row_id", "split", "cv_fold")]
        for c in cols:
            if c == C.TARGET:
                df.loc[m, c] = rng.choice(C.CLASS_ORDER, m.sum())
            else:
                df.loc[m, c] = rng.permutation(df.loc[m, c].to_numpy())[::-1]
                if pd.api.types.is_numeric_dtype(df[c]):
                    df.loc[m, c] = df.loc[m, c] + rng.integers(1, 5, m.sum())
        return df
    return loader

ANALYSIS_OUTPUTS = ["q2e_selected_examples.csv", "q2e_example_contributions.csv", "q2e_cell_profiles.csv",
                    "q2e_hypothesis_tables.csv", "q2e_all_validation_errors.csv", "q2e_checks.csv",
                    "q2e_report.json"]           # audit files in outputs/q2e are not analysis outputs


def hashes(d):
    return {n: hashlib.sha256((Path(d) / n).read_bytes()).hexdigest() for n in ANALYSIS_OUTPUTS
            if (Path(d) / n).exists()}

ref = hashes(ROOT / "outputs" / "q2e")
Q.run(S / "q2e_test_scrambled", scrambled("test"))
h = hashes(S / "q2e_test_scrambled")
print("TEST scrambled -> identical files:", sum(h[k] == ref[k] for k in ref), "/", len(ref))
Q.run(S / "q2e_val_scrambled", scrambled("val"))
h2 = hashes(S / "q2e_val_scrambled")
print("VAL scrambled (positive control) -> changed files:", sum(h2.get(k) != ref[k] for k in ref), "/", len(ref))
