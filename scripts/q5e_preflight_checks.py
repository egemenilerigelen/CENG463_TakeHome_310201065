"""Final-path preflight, contract, membership and synthetic checks for scripts/q5e_final.py (task 25 fixes).

The real final mode is never run and the test split is never parsed. The module is imported in-process and
its data loaders are wrapped with counters (read_raw, Q4E.parse_split, Q5B.build), so every refusal case
can show that no archive byte was read, no split was parsed and no model was built. Freeze / membership
copies live under <out-dir>/<case>/ and are deleted after each case; outputs/q5e_final is never created.

    cli_final_without_confirm            CLI --mode final without opt-in -> exit 2, nothing created
    preflight_final_*                    opt-in, canonical manifest path, approved SHA-256, canonical output dir
    preflight_final_approved_plan        approved inputs -> plan accepted, outputs/q5e_final still absent
    reserve_final_dir_once               atomic reservation in a scratch directory: first ok, second refused
    contract_*                           changed candidate setting / reporting contract / selection -> stop pre-fit
    membership_*                         count-preserving split swap, cv_fold change -> stop before parsing
    final_pre_data_stage_approved        steps 2-4 on the approved freeze with the final plan: pass, no data read
    final_split_plan_metadata            train+val 3,539 / test 885 from membership metadata only
    synthetic_three_split_common_path    combine + fit + predict + score on synthetic train/val/test frames
    synthetic_adjacent_float_auc_roundtrip  two students with adjacent float p_Dropout (one ulp apart) that the
                                         default CSV parser merges: score_and_write's AUC from the written file
                                         == in-memory AUC (round_trip read-back); the default read would differ

Usage: python scripts/q5e_preflight_checks.py --out-dir DIR
"""
import argparse
import copy
import csv
import hashlib
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import q5e_final as F  # noqa: E402
from ceng463 import config as C  # noqa: E402

FINAL_DIR = ROOT / F.CANONICAL_FINAL_DIR
FREEZE = F.CANONICAL_FREEZE
COUNT = {"read_raw": 0, "parse_split": 0, "build": 0}


def counted(name, fn):
    def wrap(*a, **k):
        COUNT[name] += 1
        return fn(*a, **k)
    return wrap


F.read_raw = counted("read_raw", F.read_raw)
F.Q4E.parse_split = counted("parse_split", F.Q4E.parse_split)
F.Q5B.build = counted("build", F.Q5B.build)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def reset():
    F.checks.clear()
    for k in COUNT:
        COUNT[k] = 0


def no_data():
    return all(v == 0 for v in COUNT.values())


def write_copy(case, fz):
    case.mkdir(parents=True, exist_ok=True)
    p = case / "q5e_frozen_manifest.json"
    p.write_text(json.dumps(fz, indent=2) + "\n")
    return p


def membership_copy(case, fz, edit):
    src = F.resolve(fz["data"]["membership"]["path"])
    lines = src.read_text().splitlines(keepends=True)
    note = edit(lines)
    p = case / "student_splits.csv"
    p.write_text("".join(lines))
    fz["data"]["membership"] = {"path": str(p), "sha256": sha(p)}
    return note


def expect_refused(fn):
    try:
        fn()
    except F.Refused as e:
        return True, str(e)
    return False, "accepted"


def expect_stop(fn):
    try:
        fn()
    except F.CheckFailed as e:
        return True, str(e)
    return False, "no stop"


# ---- cases -------------------------------------------------------------------------------------------------
def cli_final_without_confirm(case):
    existed = FINAL_DIR.exists()
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "q5e_final.py"), "--mode", "final"],
                       capture_output=True, text=True, cwd=ROOT)
    msg = r.stderr.strip().splitlines()[-1] if r.stderr.strip() else ""
    ok = r.returncode == 2 and "--confirm-final-test" in msg and not existed and not FINAL_DIR.exists()
    return ok, f"exit={r.returncode}; {msg}"


def preflight_final_without_confirm(case):
    ok, msg = expect_refused(lambda: F.preflight("final", FREEZE, None, False))
    return ok and "--confirm-final-test" in msg, msg


def preflight_final_noncanonical_out_dir(case):
    ok, msg = expect_refused(lambda: F.preflight("final", FREEZE, str(case / "q5e_final"), True))
    return ok and "writes only to" in msg and not (case / "q5e_final").exists(), msg


def preflight_final_noncanonical_manifest_path(case):
    case.mkdir(parents=True, exist_ok=True)
    p = case / "q5e_frozen_manifest.json"
    shutil.copy2(FREEZE, p)                   # byte-identical copy: same SHA-256, different path
    ok, msg = expect_refused(lambda: F.preflight("final", p, None, True))
    return ok and "canonical freeze file" in msg and sha(p) == F.APPROVED_FREEZE_SHA256, msg


def preflight_final_modified_manifest(case):
    fz = json.loads(FREEZE.read_text())
    next(c for c in fz["candidates"] if c["candidate_id"] == "lr_C0.1_cwbalanced")["params"]["C"] = 1.0
    p = write_copy(case, fz)                  # declared canonical for the test; SHA-256 differs from approval
    ok, msg = expect_refused(lambda: F.preflight("final", p, None, True, canonical_freeze=p))
    return ok and "!= approved" in msg, msg


def preflight_final_approved_plan(case):
    plan = F.preflight("final", FREEZE, None, True)
    ok = (plan["approved_freeze"] and plan["out_dir"] == FINAL_DIR.resolve() and plan["cfg"]["fit_splits"] == ["train", "val"]
          and plan["cfg"]["eval_split"] == "test" and not FINAL_DIR.exists())
    return ok, f"approved={plan['approved_freeze']} out={F.rel(plan['out_dir'])} exists={FINAL_DIR.exists()}"


def reserve_final_dir_once(case):
    case.mkdir(parents=True, exist_ok=True)
    d = case / "q5e_final"
    F.reserve_final_dir(d)
    first = d.is_dir()
    ok2, msg = expect_refused(lambda: F.reserve_final_dir(d))
    return first and ok2, f"first reserve created={first}; second: {msg}"


def contract_case(mutate, token):
    def run(case):
        fz = json.loads(FREEZE.read_text())
        note = mutate(fz)
        p = write_copy(case, fz)
        plan = F.preflight("rehearsal", p, str(case / "out"), False)
        ok, msg = expect_stop(lambda: F.pre_data_checks(plan))
        return ok and token in msg, f"{note}; STOP {msg}"
    return run


def m_param(fz):
    next(c for c in fz["candidates"] if c["candidate_id"] == "lr_C0.1_cwbalanced")["params"]["C"] = 1.0
    return "LR C 0.1 -> 1.0"


def m_zero(fz):
    fz["reporting"]["zero_division"] = 1
    return "reporting.zero_division 0 -> 1"


def m_proba(fz):
    fz["evaluation"]["probability_method"] = "Pipeline.decision_function"
    return "probability_method -> Pipeline.decision_function"


def m_selected(fz):
    fz["selected_candidate_id"] = "gb_n200_lr0.1"
    return "selected_candidate_id -> gb_n200_lr0.1"


def m_outdir(fz):
    fz["evaluation"]["final"]["output_dir"] = "outputs/q5e_final_b"
    return "final output_dir -> outputs/q5e_final_b"


def swap_val_test(lines):
    iv = next(i for i, l in enumerate(lines[1:], 1) if l.split(",", 2)[1] == "val")
    it = next(i for i, l in enumerate(lines[1:], 1) if l.split(",", 2)[1] == "test")
    rv, _, restv = lines[iv].split(",", 2)
    rt, _, restt = lines[it].split(",", 2)
    lines[iv], lines[it] = f"{rv},test,{restv}", f"{rt},val,{restt}"
    return f"row_id {rv} val -> test, row_id {rt} test -> val (counts unchanged)"


def change_fold(lines):
    i = next(i for i, l in enumerate(lines[1:], 1) if l.split(",", 3)[1] == "train")
    rid, split, fold, rest = lines[i].split(",", 3)
    new = (int(fold) + 1) % 5
    lines[i] = f"{rid},{split},{new},{rest}"
    return f"row_id {rid} cv_fold {fold} -> {new}"


def membership_case(edit, final_plan):
    def run(case):
        fz = json.loads(FREEZE.read_text())
        case.mkdir(parents=True, exist_ok=True)
        note = membership_copy(case, fz, edit)
        p = write_copy(case, fz)
        plan = F.preflight("rehearsal", p, str(case / "out"), False)
        if final_plan:                        # final split plan on the copy (preflight would refuse the copy itself)
            plan["mode"], plan["cfg"] = "final", fz["evaluation"]["final"]
        ok, msg = expect_stop(lambda: F.pre_data_checks(plan))
        counts_ok = any(c["check"].startswith("membership: split counts") and c["pass"] for c in F.checks)
        return ok and "approved canonical membership" in msg and counts_ok, f"{note}; counts check passed={counts_ok}; STOP {msg}"
    return run


def final_pre_data_stage_approved(case):
    plan = F.preflight("rehearsal", FREEZE, str(case / "out"), False)
    plan["mode"], plan["cfg"], plan["fz"] = "final", plan["fz"]["evaluation"]["final"], plan["fz"]
    pre = F.pre_data_checks(plan)
    ok = len(pre["fit_ids"]) == 3539 and len(pre["eval_ids"]) == 885 and all(c["pass"] for c in F.checks)
    return ok, f"{len(F.checks)} checks passed; fit={len(pre['fit_ids'])} eval={len(pre['eval_ids'])}"


def final_split_plan_metadata(case):
    fz = json.loads(FREEZE.read_text())
    mem = F.read_membership_prefix(F.resolve(fz["data"]["membership"]["path"]))
    fit_ids, eval_ids = F.split_plan(mem, fz["evaluation"]["final"])
    tv = set(mem.row_id[mem.split.isin(["train", "val"])])
    te = set(mem.row_id[mem.split == "test"])
    ok = (len(fit_ids) == 3539 and len(eval_ids) == 885 and set(fit_ids) == tv and set(eval_ids) == te
          and not set(fit_ids) & set(eval_ids) and len(set(fit_ids) | set(eval_ids)) == len(mem) == 4424)
    return ok, (f"fit train+val={len(fit_ids)} sha256={F.sha256_ids(fit_ids)[:16]}...; "
                f"eval test={len(eval_ids)} sha256={F.sha256_ids(eval_ids)[:16]}...; union={len(set(fit_ids) | set(eval_ids))}")


def synthetic_frames(n=(240, 80, 80), seed=463):
    rng = np.random.default_rng(seed)
    N = sum(n)
    ids = rng.permutation(N)
    split_of = np.repeat(["train", "val", "test"], n)
    X = {}
    for col in C.FEATURES_MAIN:
        if col in C.NOMINAL:
            X[col] = rng.integers(1, 6, N).astype(float)
        elif col in C.BINARY:
            X[col] = rng.integers(0, 2, N).astype(float)
        elif col in C.ORDINAL:
            X[col] = rng.integers(1, 7, N).astype(float)
        else:
            X[col] = rng.normal(10, 3, N)
    df = pd.DataFrame(X)
    z = df["Curricular units 1st sem (approved)"] - 10 + rng.normal(0, 2, N)
    df[C.TARGET] = np.where(z < -1.5, "Dropout", np.where(z < 1.5, "Enrolled", "Graduate"))
    for col in ("Admission grade", "Curricular units 1st sem (grade)"):
        df.loc[rng.choice(N, 6, replace=False), col] = np.nan
    df.insert(0, "row_id", ids)
    df["split"] = split_of
    frames = {s: g.drop(columns="split").set_index("row_id", drop=False) for s, g in df.groupby("split")}
    return frames, df


def synthetic_three_split_common_path(case):
    fz = json.loads(FREEZE.read_text())
    frames, df = synthetic_frames()
    cfg = dict(fz["evaluation"]["final"], fit_rows=320, eval_rows=80)
    fit_ids = np.sort(df.row_id[df.split.isin(["train", "val"])].to_numpy())
    eval_ids = np.sort(df.row_id[df.split == "test"].to_numpy())
    out = case / "out"
    out.mkdir(parents=True)
    classes, rep = fz["data"]["class_order"], fz["reporting"]
    pred, fit_log, fit, ev = F.fit_and_predict(frames, cfg, fz["candidates"], classes, fz["data"]["feature_columns"],
                                               "final", fit_ids, eval_ids)
    rank = pd.read_csv(F.resolve(F.Q5D_CRITERIA)).set_index("candidate_id").rank_baseline
    F.score_and_write(pred, fit_log, fit, ev, fz["candidates"], classes, rep, rank, fz["selected_candidate_id"],
                      "final", out)
    mem = pd.read_csv(out / "q5e_fit_membership.csv")
    p = pd.read_csv(out / "q5e_predictions.csv")
    met = pd.read_csv(out / "q5e_metrics.csv").set_index("candidate_id")
    cm = pd.read_csv(out / "q5e_confusion_matrices.csv")
    diffs = []
    for cid, s in p.groupby("candidate_id"):        # independent recount from the written predictions
        t, q = s.y_true.to_numpy(), s.y_pred.to_numpy()
        f1s = []
        for c in classes:
            tp, fp, fn = ((q == c) & (t == c)).sum(), ((q == c) & (t != c)).sum(), ((q != c) & (t == c)).sum()
            f1s.append(0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn))
        diffs += [abs(np.mean(f1s) - met.macro_f1[cid]), abs((t == q).mean() - met.accuracy[cid])]
        sub = cm[cm.candidate_id == cid]
        diffs.append(0.0 if list(sub.true.unique()) == classes and list(sub.predicted[:3]) == classes else 1.0)
    ok = (set(mem.row_id[mem.role == "fit"]) == set(fit_ids) and set(mem.row_id[mem.role == "evaluate"]) == set(eval_ids)
          and len(p) == 7 * 80 and set(p.row_id) == set(eval_ids) and max(diffs) <= 1e-12
          and all(r["n_fit"] == 320 for r in fit_log) and all(c["pass"] for c in F.checks))
    return ok, (f"synthetic train/val/test 240/80/80; fit rows == train+val ids (320), eval == test ids (80); "
                f"{len(p)} predictions; recount max|d|={max(diffs):.1e}; {len(F.checks)} checks passed")


def adjacent_pair(seed=463):
    """First x in [0.2, 0.8] whose one-ulp neighbour the default pandas float parser merges with it or swaps."""
    rng = np.random.default_rng(seed)
    for _ in range(10000):
        x = float(rng.uniform(0.2, 0.8))
        y = float(np.nextafter(x, 1.0))
        d = pd.read_csv(io.StringIO(f"a\n{x:.17g}\n{y:.17g}\n")).a.to_numpy()
        if not d[0] < d[1]:
            return x, y, d
    raise RuntimeError("no adjacent pair found")


def synthetic_adjacent_float_auc_roundtrip(case):
    fz = json.loads(FREEZE.read_text())
    classes, rep, cands = fz["data"]["class_order"], fz["reporting"], fz["candidates"]
    x, y, d = adjacent_pair()
    rows = [  # row_id, y_true, probabilities (Dropout, Enrolled, Graduate)
        (101, "Dropout", (y, (1 - y) / 2, (1 - y) / 2)),        # student A: higher p_Dropout by one ulp
        (102, "Enrolled", (x, (1 - x) / 2, (1 - x) / 2)),       # student B: lower p_Dropout, different student
        (103, "Dropout", (0.90, 0.05, 0.05)),
        (104, "Enrolled", (0.10, 0.80, 0.10)),
        (105, "Graduate", (0.10, 0.10, 0.80)),
        (106, "Graduate", (0.05, 0.15, 0.80)),
    ]
    pc = F.proba_cols(classes)
    one = pd.DataFrame([{"row_id": r, "y_true": t, "y_pred": classes[int(np.argmax(P))], **dict(zip(pc, P))}
                        for r, t, P in rows])
    pred = pd.concat([one.assign(candidate_id=c["candidate_id"]) for c in cands], ignore_index=True)
    pred = pred[["candidate_id", "row_id", "y_true", "y_pred"] + pc]
    from sklearn.metrics import roc_auc_score
    auc_mem = roc_auc_score(one.y_true, one[pc].to_numpy(), multi_class="ovr", average="macro", labels=classes)
    out = case / "out"
    out.mkdir(parents=True)
    pred.to_csv(case / "default_read_probe.csv", index=False, float_format="%.17g")
    dflt = pd.read_csv(case / "default_read_probe.csv")
    s0 = dflt[dflt.candidate_id == cands[0]["candidate_id"]]
    auc_default = roc_auc_score(s0.y_true, s0[pc].to_numpy(), multi_class="ovr", average="macro", labels=classes)
    (case / "default_read_probe.csv").unlink()
    rank = pd.read_csv(F.resolve(F.Q5D_CRITERIA)).set_index("candidate_id").rank_baseline
    fit = pd.DataFrame({"row_id": np.arange(1, 11)})
    ev = pd.DataFrame({"row_id": one.row_id.to_numpy()})
    F.score_and_write(pred, [], fit, ev, cands, classes, rep, rank, fz["selected_candidate_id"], "final", out)
    back = pd.read_csv(out / "q5e_predictions.csv", float_precision="round_trip")
    b0 = back[back.candidate_id == cands[0]["candidate_id"]].set_index("row_id")
    met = pd.read_csv(out / "q5e_metrics.csv", float_precision="round_trip")
    d_file = float(np.abs(met.macro_ovr_roc_auc - auc_mem).max())
    ok = (b0.loc[101, "p_Dropout"] == y and b0.loc[102, "p_Dropout"] == x and d_file <= 1e-12
          and abs(auc_default - auc_mem) > 1e-12 and all(c["pass"] for c in F.checks))
    return ok, (f"p_Dropout A={y!r} B={x!r} (one ulp apart); default parser read them as {d[1]!r} / {d[0]!r}; "
                f"in-memory AUC={auc_mem!r}; default-read AUC={auc_default!r} (|d|={abs(auc_default - auc_mem):.1e}); "
                f"score_and_write file AUC max|d|={d_file:.1e}; round_trip recovered both values exactly")


CASES = [
    ("cli_final_without_confirm", "preflight", cli_final_without_confirm),
    ("preflight_final_without_confirm", "preflight", preflight_final_without_confirm),
    ("preflight_final_noncanonical_out_dir", "preflight", preflight_final_noncanonical_out_dir),
    ("preflight_final_noncanonical_manifest_path", "preflight", preflight_final_noncanonical_manifest_path),
    ("preflight_final_modified_manifest", "preflight", preflight_final_modified_manifest),
    ("preflight_final_approved_plan", "preflight", preflight_final_approved_plan),
    ("reserve_final_dir_once", "reservation", reserve_final_dir_once),
    ("contract_candidate_param_changed", "contract", contract_case(m_param, "Q5(a) manifest")),
    ("contract_zero_division_changed", "contract", contract_case(m_zero, "reporting.zero_division")),
    ("contract_probability_method_changed", "contract", contract_case(m_proba, "evaluation.probability_method")),
    ("contract_selected_changed", "contract", contract_case(m_selected, "Q5(d) baseline rank 1")),
    ("contract_final_output_dir_changed", "contract", contract_case(m_outdir, "evaluation.final.output_dir")),
    ("membership_val_test_swap", "membership", membership_case(swap_val_test, False)),
    ("membership_val_test_swap_final_plan", "membership", membership_case(swap_val_test, True)),
    ("membership_cv_fold_changed", "membership", membership_case(change_fold, False)),
    ("final_pre_data_stage_approved", "metadata", final_pre_data_stage_approved),
    ("final_split_plan_metadata", "metadata", final_split_plan_metadata),
    ("synthetic_three_split_common_path", "synthetic", synthetic_three_split_common_path),
    ("synthetic_adjacent_float_auc_roundtrip", "synthetic", synthetic_adjacent_float_auc_roundtrip),
]
DATA_FREE = {"preflight", "reservation", "contract", "membership", "metadata"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", required=True)
    base = Path(ap.parse_args().out_dir).resolve()
    protected = {FINAL_DIR.resolve(), FREEZE.parent.resolve(), (ROOT / "outputs" / "q5e_rehearsal").resolve()}
    if base in protected:
        sys.exit("refusing to write into a protected Q5(e) directory")
    if FINAL_DIR.exists():
        sys.exit("outputs/q5e_final exists; these checks expect it to be absent")
    base.mkdir(parents=True, exist_ok=True)
    results, all_ok = [], True
    for name, stage, fn in CASES:
        case = base / name
        if case.exists():
            shutil.rmtree(case)
        reset()
        try:
            ok, detail = fn(case)
        except Exception as e:  # noqa: BLE001
            ok, detail = False, f"unexpected {type(e).__name__}: {e}"
        counts = dict(COUNT)
        if stage in DATA_FREE:
            ok = ok and no_data()
        ok = ok and not FINAL_DIR.exists()
        all_ok &= ok
        if case.exists():
            for p in list(case.rglob("*.json")) + list(case.rglob("student_splits.csv")):
                p.unlink()
        results.append({"case": name, "stage": stage, "detail": detail, "read_raw_calls": counts["read_raw"],
                        "parse_split_calls": counts["parse_split"], "build_calls": counts["build"],
                        "final_dir_exists": FINAL_DIR.exists(), "pass": ok})
        print(f"[{'PASS' if ok else 'FAIL'}] {name} ({stage}) raw={counts['read_raw']} parse={counts['parse_split']} "
              f"build={counts['build']} :: {detail[:200]}")
    with open(base / "q5e_preflight_checks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(results)
    print(f"{sum(r['pass'] for r in results)}/{len(results)} cases as expected -> {base / 'q5e_preflight_checks.csv'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
