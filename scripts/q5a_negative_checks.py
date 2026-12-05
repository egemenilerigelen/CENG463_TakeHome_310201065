"""Negative and invariance checks for scripts/q5a_finalists.py (task 21 fix).

Each case copies the 13 Q5(a) source files into <out-dir>/<case>/src, applies one
text-level change, runs q5a_finalists.py on that copy with --source-dir and
--out-dir <out-dir>/<case>/out, and compares the exit code / STOP message / scores
with the expectation. The source copies are deleted after each case; outputs/q5a
and the original source files are never written.

    normal                    default sources                       exit 0, scores == outputs/q5a
    nontrain_target_relabel   non-train Target rotated D->E->G->D   exit 0, scores == normal
    nontrain_target_garbage   non-train Target -> '"UNPARSED,,'     exit 0, scores == normal
    duplicate_row_id          a train membership line appended     exit 1, membership + student_splits.csv
    role_missing              role column dropped from q4d OOF      exit 1, ada_n200_lr1 + q4d_oof_predictions.csv
    role_not_selected         10 gb_n200_lr0.1 rows role=q4a_default exit 1, gb_n200_lr0.1 + q4d_oof_predictions.csv
    fold_score_mismatch       RF fold 2 cv_macro_f1 + 1e-9          exit 1, rf_n100_d12_mf1.0 + q4c_fold_scores.csv

Validation/test files are not copied or read. Usage:
    python scripts/q5a_negative_checks.py --out-dir DIR
Exit status 1 if any case does not behave as expected.
"""
import argparse
import csv
import filecmp
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
SCRIPT = ROOT / "scripts" / "q5a_finalists.py"
SOURCES = ["splits/student_splits.csv",
           "q2b/q2b_selected.json", "q2b/q2b_oof_predictions.csv", "q2b/q2b_grid_fold_scores.csv",
           "q4b/q4b_selection.json", "q4b/q4b_oof_predictions.csv", "q4b/q4b_fold_scores.csv",
           "q4c/q4c_selection_frozen.json", "q4c/q4c_oof_predictions.csv", "q4c/q4c_fold_scores.csv",
           "q4d/q4d_selection_frozen.json", "q4d/q4d_oof_predictions.csv", "q4d/q4d_fold_scores.csv"]
SCORE_FILES = ["q5a_fold_scores.csv", "q5a_cv_summary.csv"]
ROTATE = {"Dropout": "Enrolled", "Enrolled": "Graduate", "Graduate": "Dropout"}


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.reader(f))


def write_rows(path, rows):
    with open(path, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


def edit_membership_nontrain(src, fn):
    """Replace the Target text of non-train lines via fn; train lines are kept byte for byte."""
    p = src / "splits/student_splits.csv"
    lines = p.read_text().splitlines(keepends=True)
    out, n = [lines[0]], 0
    for line in lines[1:]:
        rid, split, fold, tgt = line.rstrip("\n").split(",", 3)
        if split != "train":
            line = f"{rid},{split},{fold},{fn(tgt)}\n"
            n += 1
        out.append(line)
    p.write_text("".join(out))
    return f"{n} non-train Target values changed"


def mut_relabel(src):
    return edit_membership_nontrain(src, lambda t: ROTATE[t])


def mut_garbage(src):
    return edit_membership_nontrain(src, lambda t: '"UNPARSED,,')


def mut_duplicate(src):
    p = src / "splits/student_splits.csv"
    lines = p.read_text().splitlines(keepends=True)
    dup = next(l for l in lines[1:] if l.split(",")[1] == "train")
    p.write_text("".join(lines) + dup)
    return f"appended duplicate line: {dup.strip()}"


def mut_role_missing(src):
    p = src / "q4d/q4d_oof_predictions.csv"
    rows = read_rows(p)
    k = rows[0].index("role")
    write_rows(p, [r[:k] + r[k + 1:] for r in rows])
    return "role column removed"


def mut_role_not_selected(src):
    p = src / "q4d/q4d_oof_predictions.csv"
    rows = read_rows(p)
    h = rows[0]
    ci, ri = h.index("candidate_id"), h.index("role")
    n = 0
    for r in rows[1:]:
        if r[ci] == "gb_n200_lr0.1" and n < 10:
            r[ri] = "q4a_default"
            n += 1
    write_rows(p, rows)
    return f"{n} gb_n200_lr0.1 rows set to role=q4a_default"


def mut_fold_score(src):
    p = src / "q4c/q4c_fold_scores.csv"
    rows = read_rows(p)
    h = rows[0]
    ci, fi, mi = h.index("candidate_id"), h.index("fold"), h.index("cv_macro_f1")
    for r in rows[1:]:
        if r[ci] == "rf_n100_d12_mf1.0" and r[fi] == "2":
            old, new = r[mi], repr(float(r[mi]) + 1e-9)
            r[mi] = new
    write_rows(p, rows)
    return f"rf_n100_d12_mf1.0 fold 2 cv_macro_f1 {old} -> {new}"


CASES = [
    # name, mutation, expected exit, tokens required in STOP message, compare scores with
    ("normal", None, 0, [], "reference"),
    ("nontrain_target_relabel", mut_relabel, 0, [], "normal"),
    ("nontrain_target_garbage", mut_garbage, 0, [], "normal"),
    ("duplicate_row_id", mut_duplicate, 1, ["membership", "splits/student_splits.csv", "row_id unique"], None),
    ("role_missing", mut_role_missing, 1, ["ada_n200_lr1", "q4d/q4d_oof_predictions.csv", "role"], None),
    ("role_not_selected", mut_role_not_selected, 1, ["gb_n200_lr0.1", "q4d/q4d_oof_predictions.csv", "role"], None),
    ("fold_score_mismatch", mut_fold_score, 1, ["rf_n100_d12_mf1.0", "q4c/q4c_fold_scores.csv", "fold 2"], None),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    base = Path(args.out_dir).resolve()
    if base == (OUT / "q5a").resolve():
        sys.exit("refusing to write into outputs/q5a")
    base.mkdir(parents=True, exist_ok=True)

    results, all_ok = [], True
    for name, mut, exp_code, tokens, cmp_with in CASES:
        case = base / name
        if case.exists():
            shutil.rmtree(case)
        out = case / "out"
        cmd = [sys.executable, str(SCRIPT), "--out-dir", str(out)]
        change = "none (default sources)"
        if mut is not None:
            src = case / "src"
            for rel in SOURCES:
                (src / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(OUT / rel, src / rel)
            change = mut(src)
            cmd += ["--source-dir", str(src)]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        if mut is not None:
            shutil.rmtree(case / "src")
        (case / "stderr.txt").write_text(r.stderr)
        stop = next((l for l in r.stderr.splitlines() if l.startswith("STOP:")), "")
        ok = r.returncode == exp_code and all(t in stop for t in tokens)
        same = ""
        if cmp_with:
            ref = OUT / "q5a" if cmp_with == "reference" else base / cmp_with / "out"
            same = all(filecmp.cmp(ref / f, out / f, shallow=False) for f in SCORE_FILES)
            ok &= same
        if exp_code == 1:
            ok &= not (out / "q5a_fold_scores.csv").exists()   # failed run writes checks only
        all_ok &= ok
        results.append({"case": name, "change": change, "expected_exit": exp_code, "exit": r.returncode,
                        "stop_message": stop.replace("STOP: ", ""), "scores_identical": same,
                        "pass": ok})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: exit={r.returncode} {stop or ''}"
              + (f" scores_identical={same}" if cmp_with else ""))

    with open(base / "q5a_negative_checks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(results)
    print(f"{sum(r['pass'] for r in results)}/{len(results)} cases as expected -> {base / 'q5a_negative_checks.csv'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
