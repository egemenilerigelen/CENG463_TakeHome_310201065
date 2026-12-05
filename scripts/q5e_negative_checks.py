"""Rehearsal repeat and stop checks for scripts/q5e_final.py (task 25 + fix). Rehearsal mode only.

Each failure case writes a modified copy of the freeze record (and, where needed, of the membership file or
the Q5(b) reference) under <out-dir>/<case>/src, points the copied freeze record at it, re-hashes the changed
file inside the copy when the case targets a check after the hash gate, and runs
q5e_final.py --mode rehearsal --frozen-manifest <copy> --out-dir <out-dir>/<case>/out.
The final mode is never invoked; outputs/q5e_rehearsal, the freeze record and the sources are never written.

    rehearsal_repeat           unchanged                                    exit 0, outputs == --ref-dir
    source_hash_mismatch       q5d_criteria SHA-256 in the freeze copy      exit 1, freeze + q5d_criteria.csv
    membership_duplicate       a membership line duplicated (re-hashed)     exit 1, membership, before any parsing
    membership_split_changed   one val row relabelled train (re-hashed)     exit 1, membership split counts
    candidate_setting_changed  LR C 0.1 -> 1 in the freeze copy             exit 1, lr_C0.1_cwbalanced + Q5(a) manifest
                                                                            (pre-fit contract check)
    reference_changed          one Q5(b) level-0 GB class flipped (re-hashed) exit 1, gb_n200_lr0.1 + q5b reference
    membership_val_test_swap   one val and one test split label swapped,   exit 1, canonical membership mapping
                               counts unchanged (re-hashed)                  before any parsing
    final_without_confirm      --mode final without --confirm-final-test   exit 2, nothing created

The repeat compares the eight output files byte for byte and the run manifest without "command"; the
environment block is compared separately and reported, not required to match.

Usage: python scripts/q5e_negative_checks.py --out-dir DIR [--ref-dir outputs/q5e_rehearsal_r2]
"""
import argparse
import csv
import filecmp
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "q5e_final.py"
FREEZE = ROOT / "outputs" / "q5e" / "q5e_frozen_manifest.json"
OLD_REF = ROOT / "outputs" / "q5e_rehearsal"
FINAL_DIR = ROOT / "outputs" / "q5e_final"
SAME = ["q5e_predictions.csv", "q5e_metrics.csv", "q5e_per_class.csv", "q5e_confusion_matrices.csv",
        "q5e_fit_log.csv", "q5e_fit_membership.csv", "q5e_summary.json", "q5e_checks.csv"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def copy_membership(src, fz, edit):
    p = src / "student_splits.csv"
    lines = (ROOT / fz["data"]["membership"]["path"]).read_text().splitlines(keepends=True)
    lines, note = edit(lines)
    p.write_text("".join(lines))
    fz["data"]["membership"] = {"path": str(p), "sha256": sha(p)}
    return note


def c_hash(src, fz):
    k = "outputs/q5d/q5d_criteria.csv"
    fz["inputs_sha256"]["decision_sources"][k] = "0" * 64
    return f"{k} SHA-256 in the freeze copy set to zeros"


def c_dup(src, fz):
    def edit(lines):
        return lines + [lines[1]], f"duplicated line: {lines[1].strip()}"
    return copy_membership(src, fz, edit)


def c_split(src, fz):
    def edit(lines):
        for i, l in enumerate(lines[1:], start=1):
            rid, split, rest = l.split(",", 2)
            if split == "val":
                lines[i] = f"{rid},train,{rest}"
                return lines, f"row_id {rid} split val -> train"
    return copy_membership(src, fz, edit)


def c_param(src, fz):
    for c in fz["candidates"]:
        if c["candidate_id"] == "lr_C0.1_cwbalanced":
            c["params"]["C"] = 1.0
    return "lr_C0.1_cwbalanced params C 0.1 -> 1.0 in the freeze copy"


def c_ref(src, fz):
    ref = ROOT / fz["inputs_sha256"]["rehearsal_reference"]["path"]
    with open(ref, newline="") as f:
        rows = list(csv.reader(f))
    h = rows[0]
    ci, li, pi, ri = h.index("candidate_id"), h.index("level_pct"), h.index("y_pred"), h.index("row_id")
    r = next(r for r in rows[1:] if r[ci] == "gb_n200_lr0.1" and r[li] == "0")
    old = r[pi]
    r[pi] = {"Dropout": "Enrolled", "Enrolled": "Graduate", "Graduate": "Dropout"}[old]
    p = src / "q5b_predictions.csv"
    with open(p, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)
    fz["inputs_sha256"]["rehearsal_reference"] = {"path": str(p), "sha256": sha(p)}
    return f"gb_n200_lr0.1 level 0 row_id {r[ri]} y_pred {old} -> {r[pi]} (copy re-hashed)"


def c_swap(src, fz):
    def edit(lines):
        iv = next(i for i, l in enumerate(lines[1:], 1) if l.split(",", 2)[1] == "val")
        it = next(i for i, l in enumerate(lines[1:], 1) if l.split(",", 2)[1] == "test")
        rv, _, a = lines[iv].split(",", 2)
        rt, _, b = lines[it].split(",", 2)
        lines[iv], lines[it] = f"{rv},test,{a}", f"{rt},val,{b}"
        return lines, f"row_id {rv} val -> test, row_id {rt} test -> val (counts unchanged)"
    return copy_membership(src, fz, edit)


CASES = [("rehearsal_repeat", None, 0, []),
         ("source_hash_mismatch", c_hash, 1, ["candidate=freeze", "q5d_criteria.csv"]),
         ("membership_duplicate", c_dup, 1, ["candidate=membership", "row_id unique", "student_splits.csv"]),
         ("membership_split_changed", c_split, 1, ["candidate=membership", "split counts", "student_splits.csv"]),
         ("candidate_setting_changed", c_param, 1, ["lr_C0.1_cwbalanced", "Q5(a) manifest", "params"]),
         ("reference_changed", c_ref, 1, ["gb_n200_lr0.1", "q5b_predictions.csv", "mismatches=1"]),
         ("membership_val_test_swap", c_swap, 1, ["candidate=membership", "approved canonical membership"]),
         ("final_without_confirm", "final", 2, [])]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ref-dir", default=str(ROOT / "outputs" / "q5e_rehearsal_r2"))
    a = ap.parse_args()
    base, REF = Path(a.out_dir).resolve(), Path(a.ref_dir).resolve()
    if base in (REF, OLD_REF.resolve(), FINAL_DIR.resolve(), FREEZE.parent.resolve()):
        sys.exit("refusing to write into a protected Q5(e) directory")
    base.mkdir(parents=True, exist_ok=True)
    results, all_ok = [], True
    for name, mut, exp, tokens in CASES:
        case = base / name
        if case.exists():
            shutil.rmtree(case)
        out = case / "out"
        cmd = [sys.executable, str(SCRIPT), "--mode", "rehearsal", "--out-dir", str(out)]
        change = "none"
        if mut == "final":
            cmd, change, mut = [sys.executable, str(SCRIPT), "--mode", "final"], "--mode final without opt-in", None
        elif mut:
            src = case / "src"
            src.mkdir(parents=True)
            fz = json.loads(FREEZE.read_text())
            change = mut(src, fz)
            (src / "q5e_frozen_manifest.json").write_text(json.dumps(fz, indent=2) + "\n")
            cmd += ["--frozen-manifest", str(src / "q5e_frozen_manifest.json")]
        case.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        if mut:
            shutil.rmtree(case / "src")
        (case / "stderr.txt").write_text(res.stderr)
        stop = next((l for l in res.stderr.splitlines() if l.startswith("STOP:") or "refused" in l), "")
        ok = res.returncode == exp and all(t in stop for t in tokens)
        same, env = "", ""
        if exp == 2:
            ok &= "--confirm-final-test" in stop and not FINAL_DIR.exists() and not out.exists()
        elif exp == 0:
            same = all(filecmp.cmp(REF / f, out / f, shallow=False) for f in SAME)
            m1, m2 = (json.loads((d / "q5e_run_manifest.json").read_text()) for d in (REF, out))
            m1.pop("command"), m2.pop("command")
            e1, e2 = m1.pop("environment"), m2.pop("environment")
            env = "identical" if e1 == e2 else "; ".join(f"{k}: {e1.get(k)!r} vs {e2.get(k)!r}" for k in e1 if e1.get(k) != e2.get(k))
            same = same and m1 == m2
            ok &= same
        else:
            ok &= not (out / "q5e_predictions.csv").exists() and not (out / "q5e_metrics.csv").exists()
        all_ok &= ok
        results.append({"case": name, "change": change, "expected_exit": exp, "exit": res.returncode,
                        "stop_message": stop.replace("STOP: ", ""), "outputs_identical": same,
                        "environment_vs_ref": env, "pass": ok})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: exit={res.returncode} {stop}"
              + (f" outputs_identical={same} environment={env}" if exp == 0 else ""))
    with open(base / "q5e_negative_checks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(results)
    print(f"{sum(r['pass'] for r in results)}/{len(results)} cases as expected -> {base / 'q5e_negative_checks.csv'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
