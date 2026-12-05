"""Invariance and negative checks for the Q1(c)/Q1(d) data-access and output-verification fix (r2).

Every script run goes through a probe that logs each zipfile member read and each
pandas.read_csv call (with its usecols) to stderr as DATA_CALL lines, so a case can show
which data calls were or were not reached. Outputs go to <out-dir>/<case>/<script>;
synthetic inputs are built under <out-dir>/<case>/src and deleted after the case.
outputs/ (canonical Q1 dirs) and data/raw are never written.

Synthetic base (built without parsing any holdout field of the real files): data.csv keeps
the 2,654 training lines byte for byte, every validation/test line is replaced by an
artificial line (36 inputs '0', Target 'SynthA'); the membership copy keeps the header and
the training lines byte for byte and rebuilds every holdout line as row_id,split,cv_fold,SynthA
from the metadata (row_id/split/cv_fold read with usecols).

    normal                          canonical inputs                          exit 0; results == outputs/
    synthetic_base                  synthetic base                            exit 0; results == normal
    test_rows_changed               base, test lines: inputs 'CORRUPT',       exit 0; results == normal
                                    Target 'NotALabel'; membership 'SynthB'
    val_rows_changed                same on validation lines                  exit 0; results == normal
    train_input_changed             base, one train 1st-sem grade -> 999      exit 0; results != normal
    train_label_mismatch            base, raw Target of one train line rotated exit 1; Target mismatch
    membership_swap_normal          approved raw zip + membership with one    exit 1; sha256 != approved;
                                    train and one test id swapping split and   no zip member read,
                                    cv_fold (sizes and fold counts kept)       no read_csv call
    membership_swap_synthetic_flag  same, with --synthetic                     same
    membership_swap_synth_archive   synthetic base archive + swapped           exit 1; metadata differs in
                                    membership, --synthetic                    2 rows; no zip member read,
                                                                               read_csv only row_id/split/cv_fold
    oof_tamper_fresh_dir            q1d, one pred_VALID changed after the     exit 1; report status=failed,
                                    OOF write                                  summary null, n_failed == checks CSV
    oof_tamper_rerun_same_dir       clean q1d run, then the tampered run into exit 0 then 1; earlier report
                                    the same directory                         removed; report status=failed

Usage:
    python scripts/q1cd_negative_checks.py --out-dir DIR
Writes DIR/q1cd_negative_checks.csv. Exit status 1 if any case does not behave as expected.
"""
import argparse
import csv
import filecmp
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ceng463 import config as C  # noqa: E402

PY = sys.executable
SCRIPT_DIR = ROOT / "scripts"
SCRIPTS = {"q1c": SCRIPT_DIR / "check_preprocessing.py", "q1d": SCRIPT_DIR / "q1d_leakage_demo.py"}
CANON = {"q1c": ROOT / "outputs" / "preprocessing", "q1d": ROOT / "outputs" / "q1d_leakage"}
RESULT_FILES = {
    "q1c": ["q1c_fold_checks.csv", "q1c_fold_summary.csv", "q1c_feature_names.csv"],
    "q1d": ["q1d_oof_predictions.csv", "q1d_fold_scores.csv", "q1d_paired_differences.csv", "q1d_summary.csv",
            "q1d_fit_log.csv", "q1d_input_columns.csv"],
}
REPORT = {"q1c": "q1c_report.json", "q1d": "q1d_report.json"}
INPUT_FIELDS = {"inputs_sha256", "data_access", "synthetic_inputs"}   # differ for synthetic copies
META_COLS = ["row_id", "split", "cv_fold"]
ROTATE = {"Dropout": "Enrolled", "Enrolled": "Graduate", "Graduate": "Dropout"}
SRC = C.SOURCES["student"]
RAW_ZIP = C.RAW_DIR / SRC["zip_name"]
MEMBERSHIP = C.SPLIT_DIR / "student_splits.csv"

PROBE = r"""
import runpy, sys, zipfile
import pandas as pd
sys.path.insert(0, {scripts!r})
_zread, _rcsv = zipfile.ZipFile.read, pd.read_csv
def zread(self, name, *a, **k):
    print(f"DATA_CALL zip.read {{name}}", file=sys.stderr, flush=True)
    return _zread(self, name, *a, **k)
def rcsv(*a, **k):
    u = k.get("usecols")
    u = "callable" if callable(u) else (list(u) if u is not None else None)
    print(f"DATA_CALL read_csv usecols={{u}}", file=sys.stderr, flush=True)
    return _rcsv(*a, **k)
zipfile.ZipFile.read, pd.read_csv = zread, rcsv
{body}
"""
RUN_BODY = "sys.argv = [{script!r}, *sys.argv[1:]]\nrunpy.run_path({script!r}, run_name='__main__')"
TAMPER_BODY = r"""
import q1d_leakage_demo as M
orig = M.write_oof
def tampered(df, path):
    orig(df, path)
    t = _rcsv(path, dtype=str)
    old = t.loc[0, "pred_VALID"]
    t.loc[0, "pred_VALID"] = {rot!r}[old]
    t.to_csv(path, index=False)
    print(f"TAMPER row_id={{t.loc[0, 'row_id']}} pred_VALID {{old}} -> {{t.loc[0, 'pred_VALID']}}")
M.write_oof = tampered
sys.exit(M.main(sys.argv[1:]))
"""

results = []


def record(case, script, ok, expected, observed):
    results.append({"case": case, "script": script, "pass": bool(ok), "expected": expected, "observed": observed})
    print(f"[{'PASS' if ok else 'FAIL'}] {case} / {script}: {observed}")


def run(script, out, extra=(), tamper=False):
    body = TAMPER_BODY.format(rot=ROTATE) if tamper else RUN_BODY.format(script=str(SCRIPTS[script]))
    code = PROBE.format(scripts=str(SCRIPT_DIR), body=body)
    p = subprocess.run([PY, "-c", code, "--out-dir", str(out), *extra], cwd=ROOT, capture_output=True, text=True)
    log = p.stdout + p.stderr
    calls = [l[len("DATA_CALL "):] for l in log.splitlines() if l.startswith("DATA_CALL ")]
    return p.returncode, log, calls


def last_error(log):
    return next((l.strip() for l in reversed(log.splitlines()) if l.startswith("ValueError:")), "")


# ---- synthetic inputs ----------------------------------------------------------------------------------------------
def metadata():
    m = pd.read_csv(MEMBERSHIP, usecols=META_COLS)[META_COLS]
    return {int(r.row_id): (r.split, int(r.cv_fold)) for r in m.itertuples()}


def artificial_line(n_fields, inputs, target):
    return ";".join([inputs] * (n_fields - 1) + [target]).encode()


def build_src(src, meta, holdout=None, mem_holdout=None, train_raw_edit=None, swap=None):
    """Synthetic raw zip + membership copy. holdout: {split: (input text, Target text)} for raw holdout lines;
    mem_holdout: {split: Target text} for membership holdout lines; train_raw_edit: (row_id, column, fn) on a
    training line; swap: (train_id, test_id) exchanging split and cv_fold in the membership copy."""
    holdout = {"val": ("0", "SynthA"), "test": ("0", "SynthA"), **(holdout or {})}
    mem_holdout = {"val": "SynthA", "test": "SynthA", **(mem_holdout or {})}
    src.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(RAW_ZIP) as zf:
        raw = zf.read(SRC["member"])
    lines = raw.split(b"\r\n")
    head = [h.decode("utf-8-sig").strip().strip('"').strip() for h in lines[0].split(b";")]
    target_pos = head.index(C.TARGET)
    assert target_pos == len(head) - 1
    for rid, (split, _) in meta.items():
        if split != "train":                                   # holdout line replaced, never split into fields
            lines[rid + 1] = artificial_line(len(head), *holdout[split])
    if train_raw_edit:
        rid, col, fn = train_raw_edit
        assert meta[rid][0] == "train"
        f = lines[rid + 1].split(b";")
        f[head.index(col)] = fn(f[head.index(col)].decode()).encode()
        lines[rid + 1] = b";".join(f)
    zpath = src / SRC["zip_name"]
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(SRC["member"], b"\r\n".join(lines))

    mem = MEMBERSHIP.read_text().splitlines(keepends=True)
    split_of = {r: list(v) for r, v in meta.items()}
    if swap:
        a, b = swap
        split_of[a], split_of[b] = split_of[b], split_of[a]
    out = [mem[0]]
    for rid in range(len(meta)):
        s, k = split_of[rid]
        if meta[rid][0] == "train" and (s, k) == meta[rid]:
            out.append(mem[rid + 1])                           # training line kept byte for byte
        else:                                                  # holdout (or swapped) line rebuilt from metadata
            out.append(f"{rid},{s},{k},{mem_holdout.get(meta[rid][0], 'SynthA')}\n")
    mpath = src / "student_splits.csv"
    mpath.write_text("".join(out))
    return zpath, mpath


def same_files(a, b, names):
    return {n: (a / n).exists() and (b / n).exists() and filecmp.cmp(a / n, b / n, shallow=False) for n in names}


def report_minus_inputs(path):
    return {k: v for k, v in json.loads(path.read_text()).items() if k not in INPUT_FIELDS}


def strict(path):
    def bad(x):
        raise ValueError(x)
    return json.loads(path.read_text(), parse_constant=bad)


def failed_in_checks_csv(path):
    c = pd.read_csv(path)
    return int((~c["pass"]).sum()), list(c.loc[~c["pass"], "check"])


# ---- cases ---------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    out = ap.parse_args().out_dir
    if out.resolve() in {p.resolve() for p in CANON.values()} or out.resolve() == (ROOT / "outputs").resolve():
        ap.error("use a separate --out-dir")
    out.mkdir(parents=True, exist_ok=True)
    meta = metadata()
    train_ids = sorted(r for r, (s, _) in meta.items() if s == "train")
    test_ids = sorted(r for r, (s, _) in meta.items() if s == "test")
    syn = ["--synthetic"]

    # normal: approved inputs pass
    for s in SCRIPTS:
        code, log, calls = run(s, out / "normal" / s)
        same = same_files(CANON[s], out / "normal" / s, RESULT_FILES[s])
        rep = strict(out / "normal" / s / REPORT[s]) if code == 0 else {}
        ok = code == 0 and all(same.values()) and rep.get("n_failed") == 0 and \
            rep["data_access"]["membership"]["approved_sha256_matched"] and \
            (s == "q1c" or (rep.get("status") == "passed" and [r["n_folds_positive"] for r in rep["summary"]]
                            == [None, None, 5, None, None, 5]))
        record("normal", s, ok, "exit 0; result files == outputs/; strict JSON report, n_failed 0, approved membership",
               f"exit {code}; identical {sum(same.values())}/{len(same)}; n_failed={rep.get('n_failed')}; "
               f"status={rep.get('status', '-')}; zip reads={sum(c.startswith('zip.read') for c in calls)}")

    # synthetic copies whose holdout lines are artificial from the start
    variants = {
        "synthetic_base": {},
        "test_rows_changed": {"holdout": {"test": ("CORRUPT", "NotALabel")}, "mem_holdout": {"test": "SynthB"}},
        "val_rows_changed": {"holdout": {"val": ("CORRUPT", "NotALabel")}, "mem_holdout": {"val": "SynthB"}},
    }
    for case, kw in variants.items():
        zp, mp = build_src(out / case / "src", meta, **kw)
        for s in SCRIPTS:
            code, log, calls = run(s, out / case / s, ["--raw-zip", str(zp), "--membership", str(mp), *syn])
            same = same_files(out / "normal" / s, out / case / s, RESULT_FILES[s])
            rep_same = code == 0 and report_minus_inputs(out / "normal" / s / REPORT[s]) == \
                report_minus_inputs(out / case / s / REPORT[s])
            record(case, s, code == 0 and all(same.values()) and rep_same,
                   "exit 0; result files == normal; report == normal apart from input hashes/flag",
                   f"exit {code}; identical {sum(same.values())}/{len(same)}; report rest equal={rep_same}")
        shutil.rmtree(out / case / "src")

    rid = train_ids[0]
    zp, mp = build_src(out / "train_input_changed" / "src", meta,
                       train_raw_edit=(rid, "Curricular units 1st sem (grade)", lambda v: "999"))
    for s in SCRIPTS:
        code, log, calls = run(s, out / "train_input_changed" / s, ["--raw-zip", str(zp), "--membership", str(mp), *syn])
        changed = [n for n, v in same_files(out / "normal" / s, out / "train_input_changed" / s,
                                            RESULT_FILES[s]).items() if not v]
        record("train_input_changed", s, code == 0 and bool(changed), "exit 0; some result file != normal",
               f"row_id {rid}; exit {code}; changed files={changed}")
    shutil.rmtree(out / "train_input_changed" / "src")

    zp, mp = build_src(out / "train_label_mismatch" / "src", meta, train_raw_edit=(rid, C.TARGET, ROTATE.get))
    for s in SCRIPTS:
        o = out / "train_label_mismatch" / s
        code, log, calls = run(s, o, ["--raw-zip", str(zp), "--membership", str(mp), *syn])
        err = last_error(log)
        record("train_label_mismatch", s, code != 0 and "Target disagrees" in err and not o.exists(),
               "exit != 0 with Target mismatch; no output dir",
               f"row_id {rid}; exit {code}; {err}; out dir exists={o.exists()}")
    shutil.rmtree(out / "train_label_mismatch" / "src")

    # membership with one train <-> test id swap (sizes and fold counts kept)
    swap = (train_ids[0], test_ids[0])
    zp, mp = build_src(out / "membership_swap" / "src", meta, swap=swap)
    m = pd.read_csv(mp, usecols=META_COLS)
    sizes_kept = m.split.value_counts().to_dict() == pd.Series([v[0] for v in meta.values()]).value_counts().to_dict()
    folds_kept = m[m.split == "train"].cv_fold.value_counts().sort_index().tolist() == \
        pd.Series([k for s_, k in meta.values() if s_ == "train"]).value_counts().sort_index().tolist()
    swap_desc = (f"train {swap[0]} <-> test {swap[1]}; split sizes kept={sizes_kept}; "
                 f"train fold counts kept={folds_kept}")
    swap_cases = {
        "membership_swap_normal": (RAW_ZIP, []),
        "membership_swap_synthetic_flag": (RAW_ZIP, syn),
        "membership_swap_synth_archive": (zp, syn),
    }
    for case, (raw, flag) in swap_cases.items():
        for s in SCRIPTS:
            o = out / case / s
            code, log, calls = run(s, o, ["--raw-zip", str(raw), "--membership", str(mp), *flag])
            err = last_error(log)
            zip_reads = [c for c in calls if c.startswith("zip.read")]
            csv_calls = [c for c in calls if c.startswith("read_csv")]
            if raw == RAW_ZIP:
                calls_ok = not zip_reads and not csv_calls and "!= approved" in err
                expect = "exit 1 on membership sha256 before any data call (no zip member read, no read_csv)"
            else:
                calls_ok = not zip_reads and all(c == f"read_csv usecols={META_COLS}" for c in csv_calls) \
                    and "differs from the approved membership in 2 rows" in err
                expect = "exit 1 on membership metadata; no zip member read; read_csv only row_id/split/cv_fold"
            record(case, s, code == 1 and calls_ok and sizes_kept and folds_kept and not o.exists(), expect,
                   f"{swap_desc}; exit {code}; zip member reads={len(zip_reads)}; read_csv calls={csv_calls}; "
                   f"{err[:160]}")
    shutil.rmtree(out / "membership_swap" / "src")

    # OOF file changed after writing: fresh directory and rerun into a directory holding a passed report
    def tamper_case(case, o, pre_log=""):
        code, log, calls = run("q1d", o, tamper=True)
        rep = strict(o / "q1d_report.json") if (o / "q1d_report.json").exists() else {}
        n_csv, failed_csv = failed_in_checks_csv(o / "q1d_checks.csv")
        tline = next((l for l in log.splitlines() if l.startswith("TAMPER")), "")
        removed = "removed earlier q1d_report.json" in log
        ok = (code == 1 and bool(tline) and rep.get("status") == "failed" and rep.get("summary") is None
              and rep.get("n_failed") == n_csv > 0 and rep.get("failed_checks") == failed_csv
              and any(c.startswith("written OOF file read back") for c in failed_csv) and "stop_reason" in rep)
        return code, ok, f"{pre_log}{tline}; exit {code}; earlier report removed={removed}; report status=" \
                         f"{rep.get('status')}, n_failed={rep.get('n_failed')} (checks CSV {n_csv}), " \
                         f"summary={rep.get('summary', 'absent')}", removed

    code, ok, obs, _ = tamper_case("oof_tamper_fresh_dir", out / "oof_tamper_fresh_dir" / "q1d")
    record("oof_tamper_fresh_dir", "q1d", ok,
           "exit 1; report status=failed, no summary, n_failed == failing rows of q1d_checks.csv", obs)

    o = out / "oof_tamper_rerun_same_dir" / "q1d"
    code0, log0, _ = run("q1d", o)
    rep0 = strict(o / "q1d_report.json")
    pre = f"clean run exit {code0}, status={rep0.get('status')}, n_failed={rep0.get('n_failed')}; "
    code, ok, obs, removed = tamper_case("oof_tamper_rerun_same_dir", o, pre)
    record("oof_tamper_rerun_same_dir", "q1d",
           code0 == 0 and rep0.get("status") == "passed" and rep0.get("n_failed") == 0 and ok and removed,
           "clean run exit 0 (passed); tampered rerun exit 1, earlier report removed, report status=failed "
           "consistent with q1d_checks.csv", obs)

    with open(out / "q1cd_negative_checks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case", "script", "pass", "expected", "observed"], lineterminator="\n")
        w.writeheader()
        w.writerows(results)
    n_ok = sum(r["pass"] for r in results)
    print(f"\n{n_ok}/{len(results)} cases behaved as expected")
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
