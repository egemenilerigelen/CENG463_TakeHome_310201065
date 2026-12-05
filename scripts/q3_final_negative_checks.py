"""Preflight, reservation-order and tamper checks for scripts/q3_final.py, without loading real concrete data.

The real final mode is never run. zipfile.ZipFile, pandas.read_excel and q3_final.load_final_data are wrapped
with counters for the whole session; any call outside the reservation-order probe fails the run.

Scratch roots (<out-dir>/work/<case>/) hold copies of the freeze manifest and its decision sources, a
placeholder archive (not the real ZIP) and a membership file reduced to the five metadata columns, with the
manifest re-hashed accordingly. Each scratch root is deleted after its case; outputs/q3_final is never created.

    canonical_metadata_plan            real root, rehearsal preflight: 824 fit / 206 evaluation IDs from metadata
    scratch_final_preflight_ok         approved scratch copy + confirm flag: plan accepted, nothing created
    manifest_sha_mismatch              wrong approved manifest SHA-256 (real root) and edited scratch manifest
    decision_source_sha_mismatch       one byte appended to q3c_selection.json
    raw_archive_sha_mismatch           placeholder archive bytes changed after hashing
    membership_group_swap_stale_hash   whole train/test split_groups of equal size swapped, hash not updated
                                       (structural checks alone would accept it)
    membership_row_swap_rehashed       one train and one test row swap split labels, counts kept, re-hashed
    membership_group_overlap_rehashed  one test row moved into a train mix/split group, counts kept, re-hashed
    final_without_confirm              in-process and CLI (exit 2, nothing created)
    rehearsal_with_confirm             --confirm-final-test outside final mode
    final_dir_exists                   scratch outputs/q3_final already present
    final_noncanonical_out_dir         final mode pointed at another directory
    rehearsal_into_final_dir           rehearsal pointed at outputs/q3_final or below
    reservation_before_workbook        scratch final run: probe loader sees the reservation record, then stops;
                                       reservation and failed run manifest are kept; a second reservation fails
    inrun_written_prediction_changed   synthetic run where one written prediction is edited before read-back
    posthoc_prediction_changed         copy of outputs/q3_rehearsal: unchanged passes --verify; +0.5 MPa on one
                                       prediction fails; residual-preserving mirror edit fails on SHA-256

Usage: python scripts/q3_final_negative_checks.py --out-dir outputs/q3_rehearsal_checks [--rehearsal-dir DIR]
"""
import argparse
import io
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import q3_final as F  # noqa: E402

CALLS = {"ZipFile": 0, "read_excel": 0, "load_final_data": 0}
_orig_zip, _orig_read_excel = zipfile.ZipFile, pd.read_excel


def _count(name, func):
    def wrapper(*args, **kwargs):
        CALLS[name] += 1
        raise RuntimeError(f"guard: {name} called during negative checks")
    return wrapper


zipfile.ZipFile = _count("ZipFile", _orig_zip)
F.zipfile.ZipFile = zipfile.ZipFile
pd.read_excel = _count("read_excel", _orig_read_excel)
F.pd.read_excel = pd.read_excel
F.load_final_data = _count("load_final_data", F.load_final_data)

results = []


def record(case, passed, detail):
    results.append({"case": case, "pass": bool(passed), "detail": str(detail)})
    print(f"[{'PASS' if passed else 'FAIL'}] {case}: {detail}")


def refused(func, *args, expect=None, **kwargs):
    """Return (True, message) if func raises (with `expect` in the message when given)."""
    try:
        func(*args, **kwargs)
    except (ValueError, OSError, KeyError) as exc:
        return (expect is None or expect in str(exc)), f"{type(exc).__name__}: {exc}"
    return False, "no refusal"


def scratch_root(work, case):
    """Copy of the frozen inputs with a placeholder archive and a metadata-only membership; returns (root, sha)."""
    root = work / case
    if root.exists():
        shutil.rmtree(root)
    frozen = json.loads((ROOT / F.MANIFEST_REL).read_bytes())
    for name in frozen["decision_sources_sha256"]:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, root / name)
    archive = root / frozen["raw_archive"]["path"]
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_bytes(b"placeholder for the concrete archive; not a ZIP and not real data\n")
    mem_path = root / frozen["membership"]["path"]
    mem_path.parent.mkdir(parents=True, exist_ok=True)
    pd.read_csv(ROOT / frozen["membership"]["path"], usecols=F.META)[F.META].to_csv(mem_path, index=False)
    return root, rehash(root)


def rehash(root, skip=()):
    """Point the scratch manifest at the current scratch file hashes; returns the new manifest SHA-256."""
    path = root / F.MANIFEST_REL
    frozen = json.loads((ROOT / F.MANIFEST_REL).read_bytes()) if not path.exists() else json.loads(path.read_bytes())
    for name in frozen["decision_sources_sha256"]:
        if name not in skip:
            frozen["decision_sources_sha256"][name] = F.sha((root / name).read_bytes())
    for key in ("raw_archive", "membership"):
        if key not in skip:
            frozen[key]["sha256"] = F.sha((root / frozen[key]["path"]).read_bytes())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    return F.sha(path.read_bytes())


def membership_of(root):
    return pd.read_csv(root / "outputs/splits/concrete_splits.csv")


def write_membership(root, frame):
    frame.to_csv(root / "outputs/splits/concrete_splits.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--rehearsal-dir", type=Path, default=ROOT / "outputs/q3_rehearsal")
    args = parser.parse_args()
    out = args.out_dir.resolve()
    if out.exists():
        sys.exit(f"output directory already exists: {out}")
    work = out / "work"
    work.mkdir(parents=True)
    canonical_final = ROOT / F.FINAL_REL
    assert not canonical_final.exists(), "outputs/q3_final must not exist before these checks"

    # canonical_metadata_plan
    pre = F.preflight("rehearsal", False, out_dir=work / "never_created")
    plan = pre["final_plan"]
    record("canonical_metadata_plan", (plan["fit_ids"], plan["evaluation_ids"]) == (824, 206)
           and not (work / "never_created").exists(),
           f"fit={plan['fit_ids']} eval={plan['evaluation_ids']} fields={plan['real_membership_fields_read']}")

    # scratch_final_preflight_ok
    root, msha = scratch_root(work, "ok")
    pre = F.preflight("final", True, root=root, manifest_sha=msha)
    record("scratch_final_preflight_ok", pre["dest"] == root / F.FINAL_REL and not pre["dest"].exists()
           and (pre["final_plan"]["fit_ids"], pre["final_plan"]["evaluation_ids"]) == (824, 206),
           "approved scratch inputs accepted; scratch outputs/q3_final not created")
    shutil.rmtree(root)

    # manifest_sha_mismatch
    ok1, d1 = refused(F.preflight, "rehearsal", False, out_dir=work / "x", manifest_sha="0" * 64, expect="SHA-256")
    root, msha = scratch_root(work, "manifest")
    m = root / F.MANIFEST_REL
    m.write_text(m.read_text().replace('"max_depth": 12', '"max_depth": 11'))
    ok2, d2 = refused(F.preflight, "final", True, root=root, manifest_sha=msha, expect="SHA-256")
    record("manifest_sha_mismatch", ok1 and ok2, f"real root: {d1} | edited scratch: {d2.split(':')[0]}")
    shutil.rmtree(root)

    # decision_source_sha_mismatch
    root, msha = scratch_root(work, "source")
    with open(root / "outputs/q3c/q3c_selection.json", "ab") as fh:
        fh.write(b" ")
    ok, d = refused(F.preflight, "final", True, root=root, manifest_sha=msha, expect="q3c_selection.json")
    record("decision_source_sha_mismatch", ok, d.replace(str(root), "<scratch>"))
    shutil.rmtree(root)

    # raw_archive_sha_mismatch
    root, msha = scratch_root(work, "archive")
    (root / "data/raw/uci165_concrete.zip").write_bytes(b"different placeholder bytes\n")
    ok, d = refused(F.preflight, "final", True, root=root, manifest_sha=msha, expect="uci165_concrete.zip")
    record("raw_archive_sha_mismatch", ok, d.replace(str(root), "<scratch>"))
    shutil.rmtree(root)

    # membership_group_swap_stale_hash
    root, msha = scratch_root(work, "group_swap")
    mem = membership_of(root)
    sizes = mem.groupby("split_group").size()
    first = mem.groupby("split_group").first()
    train_g = first[first.split == "train"].index
    test_g = first[first.split == "test"].index
    pair = next((a, b) for a in train_g for b in test_g if sizes[a] == sizes[b] == 1)
    a_rows, b_rows = mem.split_group == pair[0], mem.split_group == pair[1]
    fold = mem.loc[a_rows, "cv_fold"].iloc[0]
    mem.loc[a_rows, ["split", "cv_fold"]] = ["test", -1]
    mem.loc[b_rows, ["split", "cv_fold"]] = ["train", fold]
    write_membership(root, mem)
    try:
        F.partition(mem, {"train": 618, "test": 206, "val": 206})
        structural = "structural checks alone accept the swap"
    except ValueError as exc:
        structural = f"structural checks refuse too ({exc})"
    ok, d = refused(F.preflight, "final", True, root=root, manifest_sha=msha, expect="concrete_splits.csv")
    record("membership_group_swap_stale_hash", ok,
           f"split_groups {pair} swapped (sizes 1/1); {structural}; preflight: {d.split(':')[0]} SHA-256 mismatch")
    shutil.rmtree(root)

    # membership_row_swap_rehashed
    root, _ = scratch_root(work, "row_swap")
    mem = membership_of(root)
    sizes = mem.groupby("split_group").size()
    tr = mem[(mem.split == "train") & mem.split_group.map(sizes).gt(1)].index[0]
    te = mem[(mem.split == "test") & mem.split_group.map(sizes).gt(1)].index[0]
    mem.loc[tr, ["split", "cv_fold"]] = ["test", -1]
    mem.loc[te, ["split", "cv_fold"]] = ["train", int(membership_of(root).loc[tr, "cv_fold"])]
    write_membership(root, mem)
    msha = rehash(root)
    ok, d = refused(F.preflight, "final", True, root=root, manifest_sha=msha, expect="crosses a split boundary")
    record("membership_row_swap_rehashed", ok and mem.split.value_counts().to_dict() == {"train": 618, "test": 206, "val": 206},
           f"row_ids {int(mem.row_id[tr])}<->{int(mem.row_id[te])}, counts 618/206/206 kept; {d}")
    shutil.rmtree(root)

    # membership_group_overlap_rehashed
    root, _ = scratch_root(work, "overlap")
    mem = membership_of(root)
    t = mem[mem.split == "test"].index[0]
    donor = mem[mem.split == "train"].iloc[0]
    mem.loc[t, ["mix_group", "split_group"]] = [donor.mix_group, donor.split_group]
    write_membership(root, mem)
    msha = rehash(root)
    ok, d = refused(F.preflight, "final", True, root=root, manifest_sha=msha, expect="crosses a split boundary")
    record("membership_group_overlap_rehashed", ok,
           f"test row {int(mem.row_id[t])} given train group mix={donor.mix_group}/split={donor.split_group}; {d}")
    shutil.rmtree(root)

    # final_without_confirm
    ok1, d1 = refused(F.preflight, "final", False, expect="--confirm-final-test")
    cli = subprocess.run([sys.executable, str(ROOT / "scripts/q3_final.py"), "--mode", "final"],
                         capture_output=True, text=True, cwd=ROOT)
    record("final_without_confirm", ok1 and cli.returncode == 2 and not canonical_final.exists(),
           f"{d1} | CLI exit {cli.returncode}: {cli.stderr.strip()} | outputs/q3_final exists={canonical_final.exists()}")

    # rehearsal_with_confirm
    ok, d = refused(F.preflight, "rehearsal", True, out_dir=work / "x", expect="only for final mode")
    record("rehearsal_with_confirm", ok, d)

    # final_dir_exists
    root, msha = scratch_root(work, "exists")
    (root / F.FINAL_REL).mkdir(parents=True)
    ok, d = refused(F.preflight, "final", True, root=root, manifest_sha=msha, expect="already exists")
    record("final_dir_exists", ok, d.replace(str(root), "<scratch>"))
    shutil.rmtree(root)

    # final_noncanonical_out_dir
    root, msha = scratch_root(work, "noncanonical")
    ok, d = refused(F.preflight, "final", True, out_dir=root / "outputs/q3_final_alt", root=root,
                    manifest_sha=msha, expect="final mode writes only to")
    record("final_noncanonical_out_dir", ok, d.replace(str(root), "<scratch>"))
    shutil.rmtree(root)

    # rehearsal_into_final_dir
    ok1, d1 = refused(F.preflight, "rehearsal", False, out_dir=canonical_final, expect="final directory")
    ok2, d2 = refused(F.preflight, "rehearsal", False, out_dir=canonical_final / "sub", expect="final directory")
    record("rehearsal_into_final_dir", ok1 and ok2 and not canonical_final.exists(), f"{d1} (also for a subdirectory)")

    # reservation_before_workbook
    root, msha = scratch_root(work, "order")
    pre = F.preflight("final", True, root=root, manifest_sha=msha)
    seen = {}
    guarded_loader = F.load_final_data

    def probe(frozen, probe_root=None):
        seen["reservation_present"] = (pre["dest"] / "q3_reservation.json").exists()
        seen["run_manifest_present"] = (pre["dest"] / "q3_run_manifest.json").exists()
        raise RuntimeError("probe stop: real workbook not opened")

    F.load_final_data = probe
    F.reserve_output(pre["dest"], "final", "probe", msha)
    rc = F.run(pre, "final", "probe", ["scripts/q3_final.py", "--mode", "final", "--confirm-final-test", "(scratch probe)"])
    F.load_final_data = guarded_loader
    run_manifest = json.loads((pre["dest"] / "q3_run_manifest.json").read_text())
    again, d_again = refused(F.reserve_output, pre["dest"], "final", "probe", msha)
    kept = sorted(p.name for p in pre["dest"].iterdir())
    record("reservation_before_workbook",
           rc == 1 and seen == {"reservation_present": True, "run_manifest_present": True}
           and run_manifest["status"] == "failed" and "probe stop" in run_manifest["error"]
           and "q3_reservation.json" in kept and again and not canonical_final.exists(),
           f"loader saw reservation={seen.get('reservation_present')}; exit {rc}; kept {kept}; "
           f"second reservation: {d_again.split(':')[0]}")
    shutil.rmtree(root)

    # inrun_written_prediction_changed
    dest = work / "inrun"
    dest.mkdir()
    frozen = json.loads((ROOT / F.MANIFEST_REL).read_bytes())
    frame, members = F.synthetic_data(frozen["feature_columns"], frozen["target"]["column"])
    original_read = F.read_predictions

    def edit_then_read(path):
        text = Path(path).read_text().splitlines()
        cells = text[1].split(",")
        cells[5] = repr(float(cells[5]) + 0.5)
        text[1] = ",".join(cells)
        Path(path).write_text("\n".join(text) + "\n")
        return original_read(path)

    F.read_predictions = edit_then_read
    checks = []
    try:
        F.evaluate(frozen, frame, members, "rehearsal", dest, checks, F.SYNTHETIC_SIZES)
        outcome = "no failure"
    except ValueError as exc:
        outcome = str(exc)
    F.read_predictions = original_read
    record("inrun_written_prediction_changed", "read back (round_trip) identical" in outcome
           and checks[-1]["pass"] is False and not (dest / "q3_metrics.csv").exists(),
           f"stopped at '{outcome}'; q3_metrics.csv not written")

    # posthoc_prediction_changed
    copies = {}
    for name in ("unchanged", "plus_half", "mirror"):
        copies[name] = work / f"verify_{name}"
        shutil.copytree(args.rehearsal_dir, copies[name])
    base = F.verify_outputs(copies["unchanged"])
    p = copies["plus_half"] / "q3_predictions.csv"
    df = F.read_predictions(p)
    df.loc[0, "y_pred_mpa"] += 0.5
    df.to_csv(p, index=False, float_format="%.17g")
    plus = F.verify_outputs(copies["plus_half"])
    p = copies["mirror"] / "q3_predictions.csv"
    df = F.read_predictions(p)
    i = df.index[df.model == "tree"][0]
    df.loc[i, "y_pred_mpa"] = 2 * df.loc[i, "y_true_mpa"] - df.loc[i, "y_pred_mpa"]
    df.loc[i, "residual_mpa"] = df.loc[i, "y_true_mpa"] - df.loc[i, "y_pred_mpa"]
    df.to_csv(p, index=False, float_format="%.17g")
    mirror = F.verify_outputs(copies["mirror"])
    fails = lambda rows: [r["check"] for r in rows if not r["pass"]]  # noqa: E731
    record("posthoc_prediction_changed",
           not fails(base) and len(fails(plus)) >= 3 and fails(mirror) and "q3_predictions.csv SHA-256" in fails(mirror)[0],
           f"unchanged {len(base) - len(fails(base))}/{len(base)} pass; +0.5 MPa fails {fails(plus)}; "
           f"mirror edit fails {fails(mirror)}")

    shutil.rmtree(work)
    record("no real workbook read", CALLS == {"ZipFile": 0, "read_excel": 0, "load_final_data": 0}
           and not canonical_final.exists(), f"calls={CALLS}; outputs/q3_final exists={canonical_final.exists()}")
    table = pd.DataFrame(results)
    table.to_csv(out / "q3_final_negative_checks.csv", index=False)
    failed = int((~table["pass"]).sum())
    print(f"negative checks: {len(table) - failed}/{len(table)} passed, {out}")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
