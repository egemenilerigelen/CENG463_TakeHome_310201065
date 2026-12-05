"""Reproducibility and stop checks for scripts/q5c_bootstrap.py (task 23).

Each case copies the seven Q5(c) source files into <out-dir>/<case>/src, applies one change,
runs q5c_bootstrap.py with --source-dir / --out-dir and compares exit code, STOP message and
outputs with the expectation. Source copies are deleted after each case; outputs/q5c and the
original sources are never written.

    normal              default sources                          exit 0, outputs == outputs/q5c
    gb_row_missing      one gradient_boosting row removed        exit 1, gb_n200_lr0.1 + q4e predictions
    gb_row_id_outside   one gradient_boosting row_id -> train id exit 1, gb_n200_lr0.1 + q4e predictions
    lr_label_changed    y_true of one logreg row changed         exit 1, lr|gb pair + q4e predictions

Usage: python scripts/q5c_negative_checks.py --out-dir DIR
"""
import argparse
import csv
import filecmp
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
SCRIPT = ROOT / "scripts" / "q5c_bootstrap.py"
SOURCES = ["q5a/q5a_candidate_manifest.json", "q5a/q5a_cv_summary.csv", "q4e/q4e_frozen_settings.csv",
           "q4e/q4e_validation_predictions.csv", "q4e/q4e_validation_scores.csv", "q5b/q5b_scores.csv",
           "splits/student_splits.csv"]
PRED = "q4e/q4e_validation_predictions.csv"
SAME_FILES = ["q5c_paired_predictions.csv", "q5c_bootstrap_replicates.csv", "q5c_summary.json", "q5c_checks.csv"]


def edit_pred(src, fn):
    p = src / PRED
    with open(p, newline="") as f:
        rows = list(csv.reader(f))
    h = rows[0]
    rows, note = fn(h, rows)
    with open(p, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)
    return note


def first_train_id(src):
    with open(src / "splits/student_splits.csv") as f:
        next(f)
        for line in f:
            rid, split, _ = line.split(",", 2)
            if split == "train":
                return rid


def mut_gb_missing(src):
    def fn(h, rows):
        mi = h.index("model")
        i = next(i for i, r in enumerate(rows) if i and r[mi] == "gradient_boosting")
        rid = rows[i][h.index("row_id")]
        return rows[:i] + rows[i + 1:], f"gradient_boosting row_id {rid} removed"
    return edit_pred(src, fn)


def mut_gb_outside(src):
    tid = first_train_id(src)

    def fn(h, rows):
        mi, ri = h.index("model"), h.index("row_id")
        r = next(r for i, r in enumerate(rows) if i and r[mi] == "gradient_boosting")
        old, r[ri] = r[ri], tid
        return rows, f"gradient_boosting row_id {old} -> train row_id {tid}"
    return edit_pred(src, fn)


def mut_lr_label(src):
    def fn(h, rows):
        mi, yi, ri = h.index("model"), h.index("y_true"), h.index("row_id")
        r = next(r for i, r in enumerate(rows) if i and r[mi] == "logreg")
        old = r[yi]
        r[yi] = {"Dropout": "Enrolled", "Enrolled": "Graduate", "Graduate": "Dropout"}[old]
        return rows, f"logreg row_id {r[ri]} y_true {old} -> {r[yi]}"
    return edit_pred(src, fn)


CASES = [("normal", None, 0, []),
         ("gb_row_missing", mut_gb_missing, 1, ["gb_n200_lr0.1", PRED]),
         ("gb_row_id_outside", mut_gb_outside, 1, ["gb_n200_lr0.1", PRED]),
         ("lr_label_changed", mut_lr_label, 1, ["lr_C0.1_cwbalanced|gb_n200_lr0.1", PRED, "y_true"])]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", required=True)
    base = Path(ap.parse_args().out_dir).resolve()
    if base == (OUT / "q5c").resolve():
        sys.exit("refusing to write into outputs/q5c")
    base.mkdir(parents=True, exist_ok=True)
    results, all_ok = [], True
    for name, mut, exp, tokens in CASES:
        case = base / name
        if case.exists():
            shutil.rmtree(case)
        out = case / "out"
        cmd = [sys.executable, str(SCRIPT), "--out-dir", str(out)]
        change = "none (default sources)"
        if mut:
            src = case / "src"
            for r in SOURCES:
                (src / r).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(OUT / r, src / r)
            change = mut(src)
            cmd += ["--source-dir", str(src)]
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        if mut:
            shutil.rmtree(case / "src")
        (case / "stderr.txt").write_text(res.stderr)
        stop = next((l for l in res.stderr.splitlines() if l.startswith("STOP:")), "")
        ok = res.returncode == exp and all(t in stop for t in tokens)
        same = ""
        if exp == 0:
            same = all(filecmp.cmp(OUT / "q5c" / f, out / f, shallow=False) for f in SAME_FILES)
            m1 = json.loads((OUT / "q5c" / "q5c_manifest.json").read_text())
            m2 = json.loads((out / "q5c_manifest.json").read_text())
            m1.pop("command"), m2.pop("command")
            same = same and m1 == m2
            ok &= same
        else:
            ok &= not (out / "q5c_bootstrap_replicates.csv").exists()
        all_ok &= ok
        results.append({"case": name, "change": change, "expected_exit": exp, "exit": res.returncode,
                        "stop_message": stop.replace("STOP: ", ""), "outputs_identical": same, "pass": ok})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: exit={res.returncode} {stop}"
              + (f" outputs_identical={same}" if exp == 0 else ""))
    with open(base / "q5c_negative_checks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(results)
    print(f"{sum(r['pass'] for r in results)}/{len(results)} cases as expected -> {base / 'q5c_negative_checks.csv'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
