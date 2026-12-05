"""Stop checks for scripts/q5d_selection.py (task 24).

Each case copies the four Q5(d) source tables (q5a manifest, q5b scores, q5b predictions, q5c summary) into
<out-dir>/<case>/src, applies one change, runs q5d_selection.py with --source-dir / --out-dir and checks the
exit code and STOP message. Source copies are deleted after each case; outputs/q5d and the original sources
are never written.

    q5a_candidate_changed   GB candidate id in the Q5(a) manifest changed        exit 1, gb_n200_lr0.1 + q5a manifest
    q5b_score_changed       Q5(b) 25 % Macro-F1 of RF changed by 1e-6           exit 1, rf_n100_d12_mf1.0 + q5b scores
    clean_prediction_changed one level-0 DT prediction changed in Q5(b) and the  exit 1, dt_gini_d12_leaf15_ccp0.0005
                            level-0 score rewritten to match (sources stay       + q5b predictions (refit mismatch)
                            self-consistent; only the refit tie can catch it)

Usage: python scripts/q5d_negative_checks.py --out-dir DIR
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
SCRIPT = ROOT / "scripts" / "q5d_selection.py"
SOURCES = ["q5a/q5a_candidate_manifest.json", "q5b/q5b_scores.csv", "q5b/q5b_predictions.csv", "q5c/q5c_summary.json"]
CLASSES = ["Dropout", "Enrolled", "Graduate"]
ROT = {"Dropout": "Enrolled", "Enrolled": "Graduate", "Graduate": "Dropout"}


def mut_q5a(src):
    p = src / "q5a/q5a_candidate_manifest.json"
    man = json.loads(p.read_text())
    for c in man["candidates"]:
        if c["model"] == "gradient_boosting":
            c["candidate_id"] = "gb_n100_lr0.1"
    p.write_text(json.dumps(man, indent=2) + "\n")
    return "gradient_boosting candidate_id -> gb_n100_lr0.1"


def edit_scores(src, fn):
    p = src / "q5b/q5b_scores.csv"
    with open(p, newline="") as f:
        rows = list(csv.reader(f))
    note = fn(rows[0], rows)
    with open(p, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)
    return note


def mut_q5b_score(src):
    def fn(h, rows):
        c, l, m = h.index("candidate_id"), h.index("level_pct"), h.index("macro_f1")
        for r in rows[1:]:
            if r[c] == "rf_n100_d12_mf1.0" and r[l] == "25":
                old = r[m]
                r[m] = repr(float(old) + 1e-6)
                return f"rf_n100_d12_mf1.0 level 25 macro_f1 {old} -> {r[m]}"
    return edit_scores(src, fn)


def mut_clean_pred(src):
    cid = "dt_gini_d12_leaf15_ccp0.0005"
    pp = src / "q5b/q5b_predictions.csv"
    with open(pp, newline="") as f:
        rows = list(csv.reader(f))
    h = rows[0]
    c, l, yp, rid = h.index("candidate_id"), h.index("level_pct"), h.index("y_pred"), h.index("row_id")
    r = next(r for r in rows[1:] if r[c] == cid and r[l] == "0")
    old = r[yp]
    r[yp] = ROT[old]
    with open(pp, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)
    d = pd.read_csv(pp)
    d = d[(d.candidate_id == cid) & (d.level_pct == 0)]
    new_f1 = f1_score(d.y_true, d.y_pred, labels=CLASSES, average="macro", zero_division=0)

    def fn(h2, rows2):
        c2, l2, m2 = h2.index("candidate_id"), h2.index("level_pct"), h2.index("macro_f1")
        for r2 in rows2[1:]:
            if r2[c2] == cid and r2[l2] == "0":
                r2[m2] = repr(new_f1)
    edit_scores(src, fn)
    return f"{cid} level 0 row_id {r[rid]} y_pred {old} -> {r[yp]}; level-0 macro_f1 rewritten to {new_f1!r}"


CASES = [("q5a_candidate_changed", mut_q5a, ["gb_n200_lr0.1", "q5a/q5a_candidate_manifest.json"]),
         ("q5b_score_changed", mut_q5b_score, ["rf_n100_d12_mf1.0", "q5b/q5b_scores.csv", "level 25%"]),
         ("clean_prediction_changed", mut_clean_pred,
          ["dt_gini_d12_leaf15_ccp0.0005", "q5b/q5b_predictions.csv", "kept fit == Q5(b) level-0"])]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", required=True)
    base = Path(ap.parse_args().out_dir).resolve()
    if base == (OUT / "q5d").resolve():
        sys.exit("refusing to write into outputs/q5d")
    base.mkdir(parents=True, exist_ok=True)
    results, all_ok = [], True
    for name, mut, tokens in CASES:
        case = base / name
        if case.exists():
            shutil.rmtree(case)
        src, out = case / "src", case / "out"
        for r in SOURCES:
            (src / r).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(OUT / r, src / r)
        change = mut(src)
        res = subprocess.run([sys.executable, str(SCRIPT), "--out-dir", str(out), "--source-dir", str(src)],
                             capture_output=True, text=True, cwd=ROOT)
        shutil.rmtree(src)
        (case / "stderr.txt").write_text(res.stderr)
        stop = next((l for l in res.stderr.splitlines() if l.startswith("STOP:")), "")
        ok = res.returncode == 1 and all(t in stop for t in tokens) and not (out / "q5d_criteria.csv").exists()
        all_ok &= ok
        results.append({"case": name, "change": change, "expected_exit": 1, "exit": res.returncode,
                        "stop_message": stop.replace("STOP: ", ""), "pass": ok})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: exit={res.returncode} {stop}")
    with open(base / "q5d_negative_checks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(results)
    print(f"{sum(r['pass'] for r in results)}/{len(results)} cases as expected -> {base / 'q5d_negative_checks.csv'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
