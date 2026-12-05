"""Training-only data access for Q1(c) and Q1(d).

`load_train_frame(features)` returns the 2,654 training rows with the requested raw
inputs, Target, split and cv_fold. What is read from each file:

    both files           read once as bytes and hashed first; approval (see approve_inputs:
                         pinned raw archive + approved membership sha256) before any parsing
    student_splits.csv   every line: row_id, split, cv_fold (membership metadata);
                         Target only on the training lines (second, line-filtered read)
    raw archive          data.csv lines of the training rows only, and only the requested
                         input columns + Target

Validation and test lines of data.csv are skipped by the parser (`skiprows`), so their
inputs and labels are never split into fields; their Target in the membership file is
never read. The raw-vs-membership label comparison covers the training lines only.
Hashes cover whole files as bytes and do not parse any field.

Row identity: row_id = 0-based record index of data.csv, i.e. line row_id + 1 after the
header (same convention as ceng463.data.load_student). Checked by requiring exactly one
line per membership record and row_id == 0..n-1 in file order.

ceng463/data.py is left unchanged (it is bound by the Q5(e) freeze manifest).
"""
import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ceng463 import config as C

RAW_ZIP = C.RAW_DIR / C.SOURCES["student"]["zip_name"]
RAW_MEMBER = C.SOURCES["student"]["member"]
RAW_SHA256 = C.SOURCES["student"]["zip_sha256"]
MEMBERSHIP = C.SPLIT_DIR / "student_splits.csv"
MEMBERSHIP_SHA256 = "b6333eae2973a0357b610db97cc4ba7a1f6fb415e714694150e005ece4e38032"   # approved (Q1b, Q5e freeze)
META_COLS = ["row_id", "split", "cv_fold"]
SPLITS = {"train", "val", "test"}


def rel(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(C.ROOT))
    except ValueError:
        return str(path)


def add_cli(ap, default_out):
    """Shared options: separate output directory and controlled input copies for tests."""
    ap.add_argument("--out-dir", type=Path, default=default_out, help=f"output directory (default: {rel(default_out)})")
    ap.add_argument("--raw-zip", type=Path, default=RAW_ZIP, help="raw student archive (default: pinned project copy)")
    ap.add_argument("--membership", type=Path, default=MEMBERSHIP, help="split membership file")
    ap.add_argument("--synthetic", action="store_true",
                    help="test copies only: accept a synthetic raw archive whose membership metadata equals the "
                         "approved membership; needs a non-default --out-dir")


def parse_cli(ap, default_out, argv=None):
    args = ap.parse_args(argv)
    if args.synthetic and args.out_dir.resolve() == Path(default_out).resolve():
        ap.error("--synthetic writes test outputs and needs a separate --out-dir")
    return args


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def read_membership(path=MEMBERSHIP, data=None) -> pd.DataFrame:
    """row_id, split, cv_fold of every record (the Target column is not converted)."""
    src = io.BytesIO(data) if data is not None else path
    mem = pd.read_csv(src, usecols=META_COLS)[META_COLS]
    if not np.array_equal(mem.row_id.to_numpy(), np.arange(len(mem))):
        raise ValueError(f"{rel(path)}: row_id must be 0..n-1 in file order (unique, no gaps)")
    if set(mem.split) - SPLITS:
        raise ValueError(f"{rel(path)}: unknown split values {sorted(set(mem.split) - SPLITS)}")
    tr = mem.split == "train"
    if not mem.loc[tr, "cv_fold"].isin(range(C.N_FOLDS)).all() or not (mem.loc[~tr, "cv_fold"] == -1).all():
        raise ValueError(f"{rel(path)}: cv_fold must be 0..{C.N_FOLDS - 1} on train rows and -1 elsewhere")
    return mem


def approve_inputs(raw_zip, membership, synthetic=False):
    """Byte-level approval of the two input files before any data field is parsed.

    Returns (zip bytes, membership bytes, record). Each file is read once as bytes; the
    hashes and all later parsing use those same bytes.

        normal run                    raw zip sha256 == pinned and membership sha256 == approved
        --synthetic, approved raw zip membership sha256 == approved (a changed membership is
                                      refused with the real archive, flag or not)
        --synthetic, other raw zip    row_id -> split, cv_fold of the membership copy must equal the
                                      approved membership (read as metadata only; holdout Target
                                      text of the copy may differ)

    In the first two rows a refusal happens before any CSV field is parsed; in the third only
    row_id/split/cv_fold of the two membership files are parsed before a refusal.
    """
    zip_bytes, mem_bytes = Path(raw_zip).read_bytes(), Path(membership).read_bytes()
    raw_sha, mem_sha = _sha(zip_bytes), _sha(mem_bytes)
    real_raw = raw_sha == RAW_SHA256
    if not synthetic and not real_raw:
        raise ValueError(f"{rel(raw_zip)}: sha256 {raw_sha} != pinned {RAW_SHA256}")
    if real_raw and mem_sha != MEMBERSHIP_SHA256:
        raise ValueError(f"{rel(membership)}: sha256 {mem_sha} != approved {MEMBERSHIP_SHA256}; "
                         f"the pinned raw archive is only read with the approved membership"
                         f"{' (--synthetic does not lift this)' if synthetic else ''}")
    if real_raw:
        rule = "raw archive sha256 == pinned and membership sha256 == approved"
    else:
        ref_bytes = MEMBERSHIP.read_bytes()
        if _sha(ref_bytes) != MEMBERSHIP_SHA256:
            raise ValueError(f"{rel(MEMBERSHIP)}: approved membership file changed on disk")
        ref = read_membership(MEMBERSHIP, ref_bytes)
        cand = read_membership(membership, mem_bytes)
        n_diff = len(ref) if len(ref) != len(cand) else int((ref != cand).any(axis=1).sum())
        if n_diff:
            raise ValueError(f"{rel(membership)}: row_id -> split/cv_fold differs from the approved membership "
                             f"in {n_diff} rows (synthetic archive)")
        rule = "synthetic raw archive; membership row_id -> split/cv_fold == approved membership"
    record = {
        "raw_archive": {"path": rel(raw_zip), "sha256": raw_sha, "pinned_sha256_matched": bool(real_raw)},
        "membership": {"path": rel(membership), "sha256": mem_sha,
                       "approved_sha256_matched": mem_sha == MEMBERSHIP_SHA256},
        "approval_rule": rule,
    }
    return zip_bytes, mem_bytes, record


def load_train_frame(features, raw_zip=RAW_ZIP, membership=MEMBERSHIP, synthetic=False):
    """(train frame, data-access record) for the given raw input columns."""
    features = list(features)
    wanted = set(features) | {C.TARGET}
    zip_bytes, mem_bytes, approval = approve_inputs(raw_zip, membership, synthetic)
    mem = read_membership(membership, mem_bytes)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        raw = zf.read(RAW_MEMBER)
    n_lines = raw.count(b"\n")
    if n_lines != len(mem) + 1:
        raise ValueError(f"data.csv has {n_lines} lines, expected header + {len(mem)} records")

    train_pos = np.flatnonzero(mem.split.to_numpy() == "train")
    train_ids = mem.row_id.to_numpy()[train_pos]
    keep_lines = set((train_ids + 1).tolist())            # data.csv line of record r is r + 1
    df = pd.read_csv(io.BytesIO(raw), sep=";", encoding="utf-8-sig",
                     usecols=lambda col: col.strip() in wanted,
                     skiprows=lambda i: i > 0 and i not in keep_lines)
    df.columns = [c.strip() for c in df.columns]
    if set(df.columns) != wanted or len(df.columns) != len(wanted):
        raise ValueError(f"parsed columns {sorted(df.columns)} != requested {sorted(wanted)}")
    if len(df) != len(train_ids):
        raise ValueError(f"parsed {len(df)} training lines, expected {len(train_ids)}")
    df.insert(0, "row_id", train_ids)

    keep_mem = set((train_pos + 1).tolist())              # membership line of position p is p + 1
    mlab = pd.read_csv(io.BytesIO(mem_bytes), usecols=["row_id", C.TARGET],
                       skiprows=lambda i: i > 0 and i not in keep_mem)
    if not np.array_equal(mlab.row_id.to_numpy(), train_ids):
        raise ValueError(f"{rel(membership)}: Target read-back covers row_ids other than the training rows")
    if not (mlab[C.TARGET].to_numpy() == df[C.TARGET].to_numpy()).all():
        raise ValueError(f"{rel(membership)}: Target disagrees with the raw file on training rows")

    df = df.merge(mem.iloc[train_pos], on="row_id", how="left", validate="one_to_one")
    df = df[["row_id", *features, C.TARGET, "split", "cv_fold"]]

    info = {
        **approval,
        "sha256_scope": "whole-file byte digests for integrity, taken before parsing; no field is parsed "
                        "by hashing; parsing uses the same bytes",
        "membership_fields_read_all_rows": META_COLS,
        "membership_target_read": f"train lines only ({len(train_ids)} rows), compared with raw Target",
        "raw_lines_parsed": f"train rows only ({len(df)} of {len(mem)} records); val/test lines skipped",
        "raw_columns_parsed": [*features, C.TARGET],
        "splits_parsed": ["train"],
        "n_records_metadata": {s: int((mem.split == s).sum()) for s in ("train", "val", "test")},
    }
    return df, info
