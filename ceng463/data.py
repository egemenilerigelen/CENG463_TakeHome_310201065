"""Loading helpers. Every loader reads the pinned raw zip and verifies its hash."""
import hashlib
import io
import json
import re
import zipfile

import numpy as np
import pandas as pd

from . import config as C


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_member(name: str) -> bytes:
    src = C.SOURCES[name]
    path = C.RAW_DIR / src["zip_name"]
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run scripts/fetch_data.py first")
    digest = sha256_file(path)
    if digest != src["zip_sha256"]:
        raise ValueError(f"{path.name}: sha256 {digest} != pinned {src['zip_sha256']}")
    with zipfile.ZipFile(path) as zf:
        return zf.read(src["member"])


def load_student() -> pd.DataFrame:
    """Raw student table in original row order; `row_id` = 0-based raw row index.

    Header clean-up only: strip the UTF-8 BOM and the stray tab in
    'Daytime/evening attendance\\t'. Values are not modified.
    """
    raw = _read_member("student")
    df = pd.read_csv(io.BytesIO(raw), sep=";", encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    df.insert(0, "row_id", range(len(df)))
    return df


def load_concrete() -> pd.DataFrame:
    """Raw concrete table with short column names; `row_id` = 0-based raw row index."""
    raw = _read_member("concrete")
    df = pd.read_excel(io.BytesIO(raw), engine="xlrd")
    if df.shape[1] != len(C.CONCRETE_COLS):
        raise ValueError(f"unexpected concrete columns: {list(df.columns)}")
    original = list(df.columns)
    df.columns = C.CONCRETE_COLS
    df.insert(0, "row_id", range(len(df)))
    df.attrs["original_columns"] = original
    return df


def concrete_mix_groups(df: pd.DataFrame) -> pd.Series:
    """Integer group id per row: rows with identical 7 component amounts share a group.

    Components are compared after rounding to 2 decimals (the file's precision),
    which only removes binary floating-point noise; 2 decimals and the raw
    floats give the same 428 groups. Ids are assigned in order of first
    appearance so they are stable across runs.
    """
    key = df[C.CONCRETE_COMPONENTS].round(2).apply(tuple, axis=1)
    return pd.Series(pd.factorize(key)[0], index=df.index, name="mix_group")


def concrete_split_groups(df: pd.DataFrame, mix_group: pd.Series, tol: float) -> pd.Series:
    """Connected components of exact mix groups whose 7 components all differ by <= tol kg/m^3.

    Every exact mix group lies inside one split group, so splitting by split
    group still keeps identical mixes together; in addition it keeps
    near-identical (re-rounded) records of the same mix on the same side.
    Ids are numbered by the smallest member mix_group, so they are stable.
    """
    comp = df[C.CONCRETE_COMPONENTS].round(2).groupby(mix_group.values).first()
    X = comp.to_numpy()
    parent = list(range(len(X)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    D = np.abs(X[:, None, :] - X[None, :, :]).max(axis=2)
    for i, j in zip(*np.where(np.triu(D <= tol + 1e-9, k=1))):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    roots = np.array([find(i) for i in range(len(X))])
    root_to_id = {r: k for k, r in enumerate(sorted(set(roots)))}
    gid = pd.Series([root_to_id[r] for r in roots], index=comp.index)
    return pd.Series(mix_group.map(gid).to_numpy(), index=df.index, name="split_group")


def student_metadata() -> dict:
    with open(C.RAW_DIR / C.SOURCES["student"]["meta_name"], encoding="utf-8") as f:
        return json.load(f)["data"]


_CODE_RE = re.compile(r"(?:^|[\s;])(\d+)\s+[–\-]\s+")


def parse_code_list(description: str) -> dict:
    """Parse '1 - single 2 - married ...' style UCI descriptions into {code: label}."""
    matches = list(_CODE_RE.finditer(description))
    codes = {}
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(description)
        label = description[m.end():end].strip().strip(";").strip()
        codes[int(m.group(1))] = label
    return codes


# UCI metadata uses slightly different names for a few columns
_META_NAME_FIX = {"Marital Status": "Marital status"}


def documented_codes() -> dict:
    """{column: {code: label}} for the nominal/binary student columns, from UCI metadata."""
    out = {}
    for v in student_metadata()["variables"]:
        name = _META_NAME_FIX.get(v["name"], v["name"]).strip()
        if name in C.NOMINAL or name in C.BINARY:
            out[name] = parse_code_list(v["description"] or "")
    return out


def load_student_with_splits() -> pd.DataFrame:
    """Raw student table joined with the saved split/fold membership (by row_id).

    Fails if the saved Target disagrees with the raw file, so a stale split file
    cannot be paired silently with different data.
    """
    df = load_student()
    path = C.SPLIT_DIR / "student_splits.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run scripts/make_splits.py first")
    sp = pd.read_csv(path)
    out = df.merge(sp, on="row_id", how="left", validate="one_to_one", suffixes=("", "_split"))
    if out["split"].isna().any() or not (out[C.TARGET] == out[C.TARGET + "_split"]).all():
        raise ValueError("student_splits.csv does not match the raw student table")
    return out.drop(columns=[C.TARGET + "_split"])


def student_train_folds(df: pd.DataFrame):
    """Yield (fold, fit_row_ids, eval_row_ids) for the 5 saved folds of the train split.

    Only rows with split == 'train' are ever returned; validation and test rows
    are never part of a fit or evaluation set here.
    """
    tr = df[df["split"] == "train"]
    for k in range(C.N_FOLDS):
        yield (k, tr.loc[tr["cv_fold"] != k, "row_id"].to_numpy(),
               tr.loc[tr["cv_fold"] == k, "row_id"].to_numpy())


def load_concrete_membership() -> pd.DataFrame:
    """Saved concrete split/fold membership only (no strength or age columns are read)."""
    path = C.SPLIT_DIR / "concrete_splits.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run scripts/make_splits.py first")
    return pd.read_csv(path, usecols=C.CONCRETE_MEMBERSHIP_COLS)[C.CONCRETE_MEMBERSHIP_COLS]


def concrete_train_folds(membership: pd.DataFrame):
    """Yield (fold, fit_row_ids, cv_row_ids) for the 5 saved group folds of the concrete train split.

    Only rows with split == 'train' are returned; validation and test rows never
    enter a fit or CV evaluation set here.
    """
    tr = membership[membership["split"] == "train"]
    for k in range(C.N_FOLDS):
        yield (k, tr.loc[tr["cv_fold"] != k, "row_id"].to_numpy(),
               tr.loc[tr["cv_fold"] == k, "row_id"].to_numpy())
