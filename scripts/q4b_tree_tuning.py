"""Q4(b) single decision tree: split criterion x max_depth x min_samples_leaf x ccp_alpha on the 5 saved train folds.

Grid (192 candidates x 5 folds = 960 CV fits):
    criterion          gini, entropy
    max_depth          2, 3, 5, 8, 12, None
    min_samples_leaf   1, 5, 15, 30
    ccp_alpha          0.0, 0.0005, 0.002, 0.005
class_weight=None, random_state=463, every other parameter at the Q4(a)
DecisionTreeClassifier default. Every fit builds a new Pipeline
(make_preprocessor("tree") -> DecisionTreeClassifier), so median / most-frequent
imputation and one-hot categories are learned on that fold's fit rows only.

Rows. Only the 2,654 train rows are parsed from the raw archive (the CSV reader
skips every other line before field parsing) and only the 24 fixed inputs and
Target are kept. From the membership file only row_id, split, cv_fold are read
for all rows, and Target only for train rows (consistency check). Validation and
final-test inputs and labels are never read.

Recorded per fit: fit-row and out-of-fold Macro-F1 / Accuracy, realised depth and
number of leaves. Summary per candidate: unweighted 5-fold mean and sample SD
(ddof=1). Gini vs entropy is paired on the same fold with the other three
settings fixed.

Selection: highest mean CV Macro-F1. Candidates within 1e-12 of the best are
ordered by fewer mean leaves, smaller max_depth (None last), larger
min_samples_leaf, larger ccp_alpha, then gini. The gini/None/1/0.0 candidate
must reproduce the Q4(a) decision-tree OOF predictions and fold scores exactly.

Explanation tree: gini, max_depth=3, min_samples_leaf=5, ccp_alpha=0.0, fit once on
the 2,654 train rows; node table, the three leaves with the largest training
support (tie -> smaller node id) with their full root-to-leaf conditions in raw
field terms, and a PNG/PDF drawing. Descriptive only; not a selected model.

Separate validation (Q4(e)), Q4(c-d), timing and the final test are out of scope.

Usage: python scripts/q4b_tree_tuning.py [--out-dir DIR]   (default: outputs/q4b)
Exit status 1 if any check fails.
"""
import argparse
import io
import itertools
import json
import math
import platform
import sys
import textwrap
import warnings
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ceng463 import config as C  # noqa: E402
from ceng463 import data as D  # noqa: E402
from ceng463.preprocess import feature_blocks, make_preprocessor  # noqa: E402

FEATURES = list(C.FEATURES_MAIN)
BLOCKS = feature_blocks(FEATURES)
CLASSES = list(C.CLASS_ORDER)
ALLOWED = set(FEATURES) | {C.TARGET}
SPLITS = C.SPLIT_DIR / "student_splits.csv"
Q4A = C.OUT_DIR / "q4a"

CRITERIA = ["gini", "entropy"]
DEPTHS = [2, 3, 5, 8, 12, None]
LEAVES = [1, 5, 15, 30]
ALPHAS = [0.0, 0.0005, 0.002, 0.005]
TIE_TOL = 1e-12
BASELINE = {"criterion": "gini", "max_depth": None, "min_samples_leaf": 1, "ccp_alpha": 0.0}
EXPLAIN = {"criterion": "gini", "max_depth": 3, "min_samples_leaf": 5, "ccp_alpha": 0.0}
EXCLUDED = C.TIER_SEM2 + C.TIER_AMBIGUOUS + ["row_id", "split", "cv_fold"]

checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def cand_id(c):
    return (f"dt_{c['criterion']}_d{'None' if c['max_depth'] is None else c['max_depth']}"
            f"_leaf{c['min_samples_leaf']}_ccp{c['ccp_alpha']:g}")


def depth_label(d):
    return "None" if d is None else int(d)


def depth_key(d):
    return math.inf if d in (None, "None") else int(d)


def grid():
    cands = []
    for cr, d, l, a in itertools.product(CRITERIA, DEPTHS, LEAVES, ALPHAS):
        c = {"criterion": cr, "max_depth": d, "min_samples_leaf": l, "ccp_alpha": a}
        cands.append({"candidate_id": cand_id(c), "grid_order": len(cands), **c})
    return cands


def make_model(c):
    return Pipeline([("prep", make_preprocessor("tree", FEATURES)),
                     ("clf", DecisionTreeClassifier(criterion=c["criterion"], max_depth=c["max_depth"],
                                                    min_samples_leaf=c["min_samples_leaf"],
                                                    ccp_alpha=c["ccp_alpha"], class_weight=None,
                                                    random_state=C.SEED))])


# ---- data: train rows and allowed columns only ------------------------------------------------------
def load_train_frame():
    """Parse only the train rows (24 inputs + Target) from the pinned raw archive."""
    mem = pd.read_csv(SPLITS, usecols=["row_id", "split", "cv_fold"])
    train_pos = set(np.flatnonzero(mem.split.to_numpy() == "train"))
    train_ids = np.sort(mem.loc[mem.split == "train", "row_id"].to_numpy())

    src = C.SOURCES["student"]
    path = C.RAW_DIR / src["zip_name"]
    digest = D.sha256_file(path)
    if digest != src["zip_sha256"]:
        raise ValueError(f"{path.name}: sha256 {digest} != pinned")
    with zipfile.ZipFile(path) as zf:
        raw = zf.read(src["member"])
    n_lines = raw.count(b"\n")                       # header + one line per record (row_id = line - 1)
    tid = set(train_ids.tolist())
    df = pd.read_csv(io.BytesIO(raw), sep=";", encoding="utf-8-sig",
                     usecols=lambda col: col.strip() in ALLOWED,
                     skiprows=lambda i: i > 0 and (i - 1) not in tid)
    df.columns = [c.strip() for c in df.columns]
    if len(df) != len(train_ids):
        raise ValueError(f"parsed {len(df)} rows, expected {len(train_ids)}")
    df.insert(0, "row_id", train_ids)
    df = df.merge(mem[["row_id", "cv_fold"]], on="row_id", how="left", validate="one_to_one")
    # train labels from the membership file, only train lines parsed
    lab = pd.read_csv(SPLITS, usecols=["row_id", "Target"], skiprows=lambda i: i > 0 and (i - 1) not in train_pos)
    info = {"raw_sha256": digest, "raw_lines": n_lines, "membership": mem, "train_ids": train_ids,
            "membership_train_labels": lab.set_index("row_id")["Target"]}
    return df.set_index("row_id", drop=False), info


def scores(y, pred):
    return {"macro_f1": f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0),
            "accuracy": accuracy_score(y, pred)}


def mode_min(s):
    return s.mode().min()


def fold_reference_stats(Xfit):
    """Expected learned statistics for a fit set (median, modes, one-hot categories)."""
    return {"median": Xfit[BLOCKS["numeric"]].median().to_numpy(),
            "nom_mode": [mode_min(Xfit[c]) for c in BLOCKS["nominal"]],
            "nom_cats": [np.sort(Xfit[c].fillna(mode_min(Xfit[c])).unique()) for c in BLOCKS["nominal"]],
            "bin_mode": [mode_min(Xfit[c]) for c in BLOCKS["binary"]]}


def prep_learned_from(prep, ref):
    num = prep.named_transformers_["num"].named_steps["impute"].statistics_
    nom = prep.named_transformers_["nom"]
    binp = prep.named_transformers_["bin"].named_steps["impute"].statistics_
    return (np.allclose(num, ref["median"])
            and all(a == b for a, b in zip(nom.named_steps["impute"].statistics_, ref["nom_mode"]))
            and all(np.array_equal(a, b) for a, b in zip(nom.named_steps["onehot"].categories_, ref["nom_cats"]))
            and all(a == b for a, b in zip(binp, ref["bin_mode"])))


# ---- explanation tree helpers ----------------------------------------------------------------------
def describe_condition(feat, thr, go_left, codes, integer_cols):
    """Raw-field meaning of `feat <= thr` (go_left) or `feat > thr` for a tree-profile column."""
    block, rest = feat.split("__", 1)
    if block == "num":
        if rest in integer_cols:
            k = math.floor(thr)
            return f"{rest} <= {k}" if go_left else f"{rest} >= {k + 1}"
        return f"{rest} <= {thr:.4f}" if go_left else f"{rest} > {thr:.4f}"
    if block == "nom":
        col, code = rest.rsplit("_", 1)
        code_i = int(float(code))
        label = codes.get(col, {}).get(code_i, "undocumented code")
        return f"{col} != {code_i} ({label})" if go_left else f"{col} = {code_i} ({label})"
    label = codes.get(rest, {})
    if go_left:
        return f"{rest} = 0 ({label.get(0, '0')})"
    return f"{rest} = 1 ({label.get(1, '1')})"


def simplify_path(steps, integer_cols):
    """Merge repeated numeric bounds of one root-to-leaf path into one interval per field."""
    lo, hi, other, order = {}, {}, [], []
    for feat, thr, go_left, cond in steps:
        block, col = feat.split("__", 1)
        if block != "num":
            other.append(cond)
            continue
        if col not in order:
            order.append(col)
        if go_left:
            hi[col] = min(hi.get(col, math.inf), thr)
        else:
            lo[col] = max(lo.get(col, -math.inf), thr)
    parts = []
    for col in order:
        isint = col in integer_cols
        a = (f"{math.floor(lo[col]) + 1} <= " if isint else f"{lo[col]:.4f} < ") if col in lo else ""
        b = (f" <= {math.floor(hi[col])}" if isint else f" <= {hi[col]:.4f}") if col in hi else ""
        parts.append(f"{a}{col}{b}")
    return " AND ".join(parts + other)


def draw_tree(nodes, path_png, path_pdf, title):
    """Box drawing of the explanation tree from the node table (left edge = condition true)."""
    t = nodes.set_index("node_id")
    leaves = [n for n in t.index if t.at[n, "is_leaf"]]
    order = []

    def inorder(n):
        if t.at[n, "is_leaf"]:
            order.append(n)
            return
        inorder(int(t.at[n, "left_child"]))
        inorder(int(t.at[n, "right_child"]))
    inorder(0)
    pos = {n: (i, -int(t.at[n, "depth"])) for i, n in enumerate(order)}

    def place(n):
        if n in pos:
            return pos[n][0]
        x = (place(int(t.at[n, "left_child"])) + place(int(t.at[n, "right_child"]))) / 2
        pos[n] = (x, -int(t.at[n, "depth"]))
        return x
    place(0)

    fig, ax = plt.subplots(figsize=(2.6 * len(leaves), 2.2 * (t.depth.max() + 1)))
    for n in t.index:
        x, yv = pos[n]
        counts = f"D {t.at[n, 'n_Dropout']} / E {t.at[n, 'n_Enrolled']} / G {t.at[n, 'n_Graduate']}"
        if t.at[n, "is_leaf"]:
            txt = f"leaf #{n}\nn = {t.at[n, 'n_samples']}\n{counts}\npredict: {t.at[n, 'predicted']}"
            fc = "#eef3f8"
        else:
            cond = "\n".join(textwrap.wrap(t.at[n, "left_condition_raw"], 26))
            txt = f"node #{n}  (n = {t.at[n, 'n_samples']})\n{cond} ?\n{counts}"
            fc = "#ffffff"
        ax.text(x, yv, txt, ha="center", va="center", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.4", fc=fc, ec="#555555", lw=0.8))
        if not t.at[n, "is_leaf"]:
            for side, lab in (("left_child", "yes"), ("right_child", "no")):
                ch = int(t.at[n, side])
                cx, cy = pos[ch]
                ax.annotate("", xy=(cx, cy + 0.28), xytext=(x, yv - 0.28),
                            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.8))
                ax.text((x + cx) / 2, (yv + cy) / 2, lab, fontsize=8, color="#444444", ha="center",
                        bbox=dict(fc="white", ec="none", pad=0.5))
    ax.set_xlim(-0.7, len(leaves) - 0.3)
    ax.set_ylim(-t.depth.max() - 0.6, 0.6)
    ax.axis("off")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path_png, dpi=200)
    fig.savefig(path_pdf, metadata={"CreationDate": None})
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=C.OUT_DIR / "q4b", help="output directory (default: outputs/q4b)")
    out = ap.parse_args().out_dir
    out.mkdir(parents=True, exist_ok=True)

    tr, info = load_train_frame()
    mem, train_ids = info["membership"], info["train_ids"]
    non_train = set(mem.loc[mem.split != "train", "row_id"])
    check("raw archive hash pinned; one line per record (4,424 + header)",
          info["raw_lines"] == 4425, f"lines={info['raw_lines']}")
    check("analysis frame = the 2,654 train rows only; columns = 24 inputs + Target (+ row_id, cv_fold)",
          len(tr) == 2654 and not set(tr.row_id) & non_train
          and set(tr.columns) == ALLOWED | {"row_id", "cv_fold"} and (tr.cv_fold.between(0, 4)).all())
    lab = info["membership_train_labels"]
    check("raw train labels == membership-file train labels (only train lines of the membership file parsed)",
          len(lab) == 2654 and (lab.reindex(tr.row_id).to_numpy() == tr[C.TARGET].to_numpy()).all())
    check("no excluded field (2nd semester, ambiguous-time, row_id, split, cv_fold, Target) is a model input",
          not (set(EXCLUDED) | {C.TARGET}) & set(FEATURES) and len(FEATURES) == 24
          and FEATURES == C.TIER_ENROLLMENT + C.TIER_SEM1)
    check("no missing input value in the train rows (imputers are inert here)",
          int(tr[FEATURES].isna().sum().sum()) == 0)

    X, y = tr[FEATURES], tr[C.TARGET]
    cands = grid()
    folds = list(D.student_train_folds(tr.assign(split="train")))
    check("5 folds: sizes 531/531/531/531/530, every train row held out once, fit/eval disjoint",
          [len(e) for _, _, e in folds] == [531, 531, 531, 531, 530]
          and np.array_equal(np.sort(np.concatenate([e for _, _, e in folds])), train_ids)
          and all(not set(f) & set(e) for _, f, e in folds))

    # ---- 960 CV fits ---------------------------------------------------------------------------------
    fold_rows, oof_pred, oof_proba = [], {}, {}
    for k, fit_ids, ev_ids in folds:
        Xf, yf, Xe, ye = X.loc[fit_ids], y.loc[fit_ids], X.loc[ev_ids], y.loc[ev_ids].to_numpy()
        ref = fold_reference_stats(Xf)
        for c in cands:
            model = make_model(c)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                model.fit(Xf, yf)
                pf = model.predict(Xf)
                pe = model.predict(Xe)
                pr = model.predict_proba(Xe)
            prep, clf = model.named_steps["prep"], model.named_steps["clf"]
            order = [list(clf.classes_).index(cl) for cl in CLASSES]
            sf, se = scores(yf.to_numpy(), pf), scores(ye, pe)
            fold_rows.append({
                "candidate_id": c["candidate_id"], "grid_order": c["grid_order"], "fold": k,
                "criterion": c["criterion"], "max_depth": depth_label(c["max_depth"]),
                "min_samples_leaf": c["min_samples_leaf"], "ccp_alpha": c["ccp_alpha"],
                "n_fit": len(fit_ids), "n_eval": len(ev_ids),
                "fit_macro_f1": sf["macro_f1"], "fit_accuracy": sf["accuracy"],
                "cv_macro_f1": se["macro_f1"], "cv_accuracy": se["accuracy"],
                "depth": int(clf.get_depth()), "n_leaves": int(clf.get_n_leaves()),
                "root_samples": int(clf.tree_.n_node_samples[0]),
                "min_leaf_samples": int(clf.tree_.n_node_samples[clf.tree_.children_left == -1].min()),
                "fit_eval_overlap": len(set(fit_ids) & set(ev_ids)),
                "rows_outside_train": len((set(fit_ids) | set(ev_ids)) - set(train_ids)),
                "n_raw_inputs": len(prep.feature_names_in_),
                "raw_inputs_fixed_order": list(prep.feature_names_in_) == FEATURES,
                "prep_learned_from_fit_rows": prep_learned_from(prep, ref),
                "n_model_columns": int(clf.n_features_in_),
                "classes_cover_order": set(clf.classes_) == set(CLASSES),
                "pred_equals_argmax_proba": bool(np.array_equal(np.array(CLASSES)[pr[:, order].argmax(1)], pe)),
                "n_warnings": len(w)})
            oof_pred.setdefault(c["candidate_id"], {})[k] = (ev_ids, pe)
            oof_proba.setdefault(c["candidate_id"], {})[k] = pr[:, order]
        print(f"fold {k}: {len(cands)} candidates done")
    fold_df = pd.DataFrame(fold_rows)

    # ---- summary per candidate --------------------------------------------------------------------------
    keys = ["candidate_id", "grid_order", "criterion", "max_depth", "min_samples_leaf", "ccp_alpha"]
    g = fold_df.groupby("candidate_id", sort=False)
    summ = pd.DataFrame([{**{kk: c[kk] for kk in keys}, "max_depth": depth_label(c["max_depth"]),
                          "cv_macro_f1_mean": gg.cv_macro_f1.mean(), "cv_macro_f1_sd": gg.cv_macro_f1.std(ddof=1),
                          "cv_accuracy_mean": gg.cv_accuracy.mean(), "cv_accuracy_sd": gg.cv_accuracy.std(ddof=1),
                          "fit_macro_f1_mean": gg.fit_macro_f1.mean(), "fit_accuracy_mean": gg.fit_accuracy.mean(),
                          "fit_minus_cv_macro_f1": gg.fit_macro_f1.mean() - gg.cv_macro_f1.mean(),
                          "depth_mean": gg.depth.mean(), "depth_min": gg.depth.min(), "depth_max": gg.depth.max(),
                          "leaves_mean": gg.n_leaves.mean(), "leaves_min": gg.n_leaves.min(),
                          "leaves_max": gg.n_leaves.max(), "n_folds": len(gg)}
                         for c in cands for gg in [g.get_group(c["candidate_id"])]])
    summ["cv_macro_f1_rank"] = summ.cv_macro_f1_mean.rank(ascending=False, method="min").astype(int)

    # ---- selection --------------------------------------------------------------------------------------
    best = summ.cv_macro_f1_mean.max()
    tied = summ[summ.cv_macro_f1_mean >= best - TIE_TOL].copy()
    tied["_depth_key"] = tied.max_depth.apply(depth_key)
    tied["_gini_first"] = (tied.criterion != "gini").astype(int)
    tied = tied.sort_values(["leaves_mean", "_depth_key", "min_samples_leaf", "ccp_alpha", "_gini_first"],
                            ascending=[True, True, False, False, True])
    sel = tied.iloc[0]
    sel_id = sel.candidate_id
    second = summ[summ.cv_macro_f1_mean < best - TIE_TOL].cv_macro_f1_mean.max()
    best_per_crit = {}
    for cr in CRITERIA:
        s = summ[summ.criterion == cr]
        b = s.cv_macro_f1_mean.max()
        tt = s[s.cv_macro_f1_mean >= b - TIE_TOL].copy()
        tt["_depth_key"] = tt.max_depth.apply(depth_key)
        tt = tt.sort_values(["leaves_mean", "_depth_key", "min_samples_leaf", "ccp_alpha"],
                            ascending=[True, True, False, False])
        best_per_crit[cr] = tt.iloc[0]

    # ---- gini vs entropy paired on fold + other three settings --------------------------------------------
    piv_keys = ["max_depth", "min_samples_leaf", "ccp_alpha", "fold"]
    fd = fold_df
    gi = fd[fd.criterion == "gini"].set_index(piv_keys)
    en = fd[fd.criterion == "entropy"].set_index(piv_keys)
    pair = pd.DataFrame({"gini_cv_macro_f1": gi.cv_macro_f1, "entropy_cv_macro_f1": en.cv_macro_f1,
                         "gini_cv_accuracy": gi.cv_accuracy, "entropy_cv_accuracy": en.cv_accuracy,
                         "gini_leaves": gi.n_leaves, "entropy_leaves": en.n_leaves,
                         "gini_depth": gi.depth, "entropy_depth": en.depth}).reset_index()
    pair["diff_macro_f1_entropy_minus_gini"] = pair.entropy_cv_macro_f1 - pair.gini_cv_macro_f1
    pair["diff_accuracy_entropy_minus_gini"] = pair.entropy_cv_accuracy - pair.gini_cv_accuracy
    sk = ["max_depth", "min_samples_leaf", "ccp_alpha"]
    pair_set = (pair.groupby(sk, sort=False)
                .agg(gini_cv_macro_f1_mean=("gini_cv_macro_f1", "mean"),
                     entropy_cv_macro_f1_mean=("entropy_cv_macro_f1", "mean"),
                     diff_macro_f1_mean=("diff_macro_f1_entropy_minus_gini", "mean"),
                     diff_macro_f1_sd=("diff_macro_f1_entropy_minus_gini", lambda s: s.std(ddof=1)),
                     folds_entropy_higher=("diff_macro_f1_entropy_minus_gini", lambda s: int((s > 0).sum())),
                     folds_equal=("diff_macro_f1_entropy_minus_gini", lambda s: int((s == 0).sum())),
                     folds_gini_higher=("diff_macro_f1_entropy_minus_gini", lambda s: int((s < 0).sum())),
                     diff_accuracy_mean=("diff_accuracy_entropy_minus_gini", "mean"),
                     gini_leaves_mean=("gini_leaves", "mean"), entropy_leaves_mean=("entropy_leaves", "mean"))
                .reset_index())
    d = pair.diff_macro_f1_entropy_minus_gini
    pair_overall = {"n_pairs": int(len(pair)), "n_settings": int(len(pair_set)),
                    "mean_diff_macro_f1_entropy_minus_gini": float(d.mean()),
                    "median_diff_macro_f1": float(d.median()),
                    "pairs_entropy_higher": int((d > 0).sum()), "pairs_equal": int((d == 0).sum()),
                    "pairs_gini_higher": int((d < 0).sum()),
                    "settings_mean_entropy_higher": int((pair_set.diff_macro_f1_mean > 0).sum()),
                    "settings_mean_equal": int((pair_set.diff_macro_f1_mean == 0).sum()),
                    "settings_mean_gini_higher": int((pair_set.diff_macro_f1_mean < 0).sum())}
    by_depth = (pair.groupby("max_depth", sort=False).diff_macro_f1_entropy_minus_gini
                .agg(["mean", lambda s: int((s > 0).sum()), lambda s: int((s < 0).sum())]))
    by_depth.columns = ["mean_diff", "pairs_entropy_higher", "pairs_gini_higher"]
    pair_overall["by_max_depth"] = {str(i): r.to_dict() for i, r in by_depth.iterrows()}

    # ---- OOF tables for baseline and selected --------------------------------------------------------------
    def oof_table(cid):
        rows = []
        for k in range(C.N_FOLDS):
            ids, pe = oof_pred[cid][k]
            P = oof_proba[cid][k]
            rows.append(pd.DataFrame({"candidate_id": cid, "row_id": ids, "cv_fold": k,
                                      "y_true": y.loc[ids].to_numpy(), "y_pred": pe,
                                      **{f"p_{cl}": P[:, j] for j, cl in enumerate(CLASSES)}}))
        return pd.concat(rows).sort_values("row_id").reset_index(drop=True)
    base_id = cand_id(BASELINE)
    oof_out = pd.concat([oof_table(base_id)] + ([oof_table(sel_id)] if sel_id != base_id else []))

    # ---- explanation tree ---------------------------------------------------------------------------------
    ex = make_model(EXPLAIN).fit(X, y)
    prep, tree = ex.named_steps["prep"], ex.named_steps["clf"]
    names = prep.get_feature_names_out()
    Xt = prep.transform(X)
    T = tree.tree_
    codes = D.documented_codes()
    integer_cols = {c for c in BLOCKS["numeric"] if (X[c] % 1 == 0).all()}
    dp = tree.decision_path(Xt).tocsc()
    yv = y.to_numpy()
    parent, side = {0: None}, {0: None}
    for n in range(T.node_count):
        for ch, sd in ((T.children_left[n], "left"), (T.children_right[n], "right")):
            if ch != -1:
                parent[ch], side[ch] = n, sd
    depth_of = {0: 0}
    for n in range(1, T.node_count):
        p, dd = n, 0
        while parent[p] is not None:
            p, dd = parent[p], dd + 1
        depth_of[n] = dd
    node_rows = []
    for n in range(T.node_count):
        rows_in = dp[:, n].nonzero()[0]
        cnt = {cl: int((yv[rows_in] == cl).sum()) for cl in CLASSES}
        leaf = T.children_left[n] == -1
        feat = None if leaf else names[T.feature[n]]
        node_rows.append({
            "node_id": n, "depth": depth_of[n], "is_leaf": bool(leaf), "parent": parent[n], "side": side[n],
            "left_child": None if leaf else int(T.children_left[n]),
            "right_child": None if leaf else int(T.children_right[n]),
            "feature_transformed": feat, "threshold": None if leaf else float(T.threshold[n]),
            "left_condition_raw": None if leaf else describe_condition(feat, T.threshold[n], True, codes,
                                                                       integer_cols),
            "right_condition_raw": None if leaf else describe_condition(feat, T.threshold[n], False, codes,
                                                                        integer_cols),
            "n_samples": int(T.n_node_samples[n]), "n_rows_counted": len(rows_in),
            **{f"n_{cl}": cnt[cl] for cl in CLASSES},
            "gini": float(T.impurity[n]), "predicted": CLASSES[int(np.argmax([cnt[cl] for cl in CLASSES]))]})
    nodes = pd.DataFrame(node_rows)
    leaves = nodes[nodes.is_leaf].sort_values(["n_samples", "node_id"], ascending=[False, True])
    top = leaves.head(3)
    path_rows, leaf_rows = [], []
    nd = nodes.set_index("node_id")
    leaf_of_row = tree.apply(Xt)
    pred_rows = tree.predict(Xt)
    for rank, (_, lf) in enumerate(top.iterrows(), start=1):
        chain, n = [], int(lf.node_id)
        while parent[n] is not None:
            chain.append((parent[n], side[n]))
            n = parent[n]
        chain = chain[::-1]
        conds, steps = [], []
        for step, (pn, sd) in enumerate(chain, start=1):
            r = nd.loc[pn]
            cond = r.left_condition_raw if sd == "left" else r.right_condition_raw
            conds.append(cond)
            steps.append((r.feature_transformed, r.threshold, sd == "left", cond))
            path_rows.append({"leaf_rank": rank, "leaf_node": int(lf.node_id), "step": step, "node_id": int(pn),
                              "feature_transformed": r.feature_transformed, "threshold": r.threshold,
                              "branch": "<=" if sd == "left" else ">", "condition_raw": cond})
        in_leaf = leaf_of_row == lf.node_id
        leaf_rows.append({"leaf_rank": rank, "leaf_node": int(lf.node_id), "support": int(lf.n_samples),
                          "support_share": lf.n_samples / len(X),
                          **{f"n_{cl}": int(lf[f"n_{cl}"]) for cl in CLASSES},
                          **{f"share_{cl}": lf[f"n_{cl}"] / lf.n_samples for cl in CLASSES},
                          "predicted": lf.predicted,
                          "predict_matches_tree": bool((pred_rows[in_leaf] == lf.predicted).all()),
                          "path": " AND ".join(conds),
                          "path_simplified": simplify_path(steps, integer_cols)})
    paths, leaf_tab = pd.DataFrame(path_rows), pd.DataFrame(leaf_rows)
    ex_scores = scores(yv, pred_rows)
    draw_tree(nodes, out / "q4b_small_tree.png", out / "q4b_small_tree.pdf",
              "Explanation tree (descriptive, not the selected model): criterion=gini, max_depth=3, "
              "min_samples_leaf=5, ccp_alpha=0.0\nfit once on the 2,654 train rows; "
              "'yes' = condition in the box holds; D/E/G = Dropout/Enrolled/Graduate training counts")

    # ---- integrity checks ---------------------------------------------------------------------------------
    check("192 candidates x 5 folds = 960 fits; every candidate has the same 5 fold evaluation sets",
          len(fold_df) == 960 and (summ.n_folds == 5).all()
          and all(np.array_equal(oof_pred[c["candidate_id"]][k][0], folds[k][2]) for c in cands for k in range(5)))
    check("every fit: fit/eval disjoint, 0 rows outside train, root saw all fit rows",
          (fold_df.fit_eval_overlap == 0).all() and (fold_df.rows_outside_train == 0).all()
          and (fold_df.root_samples == fold_df.n_fit).all())
    check("every pipeline saw exactly the 24 raw inputs in fixed order; one-hot width from fit-row categories",
          (fold_df.n_raw_inputs == 24).all() and fold_df.raw_inputs_fixed_order.all()
          and fold_df.groupby("fold").n_model_columns.nunique().eq(1).all(),
          dict(fold_df.groupby("fold").n_model_columns.first()))
    check("imputation statistics and one-hot categories learned from each fit's rows (960/960)",
          fold_df.prep_learned_from_fit_rows.all())
    check("classes cover CLASS_ORDER; prediction == argmax of re-ordered probabilities; no warnings",
          fold_df.classes_cover_order.all() and fold_df.pred_equals_argmax_proba.all()
          and (fold_df.n_warnings == 0).all())
    check("realised depth <= max_depth; smallest leaf >= min_samples_leaf",
          (fold_df.depth <= fold_df.max_depth.apply(depth_key)).all()
          and (fold_df.min_leaf_samples >= fold_df.min_samples_leaf).all())
    q4a_oof = pd.read_csv(Q4A / "q4a_oof_predictions.csv", float_precision="round_trip")
    q4a_oof = q4a_oof[q4a_oof.model == "decision_tree"].sort_values("row_id")
    bo = oof_table(base_id)
    pc = [f"p_{cl}" for cl in CLASSES]
    check("gini/None/1/0.0 reproduces Q4(a) decision-tree OOF predictions and probabilities exactly",
          np.array_equal(bo.row_id, q4a_oof.row_id) and np.array_equal(bo.cv_fold, q4a_oof.cv_fold)
          and (bo.y_pred.to_numpy() == q4a_oof.y_pred.to_numpy()).all()
          and np.array_equal(bo[pc].to_numpy(), q4a_oof[pc].to_numpy()))
    q4a_f = pd.read_csv(Q4A / "q4a_fold_scores.csv")
    q4a_f = q4a_f[q4a_f.model == "decision_tree"].sort_values("fold")
    bf = fold_df[fold_df.candidate_id == base_id].sort_values("fold")
    check("gini/None/1/0.0 fold Macro-F1 / Accuracy == Q4(a) decision-tree fold scores (exact)",
          np.array_equal(bf.cv_macro_f1.to_numpy(), q4a_f.macro_f1.to_numpy())
          and np.array_equal(bf.cv_accuracy.to_numpy(), q4a_f.accuracy.to_numpy()))
    check("selection: best mean CV Macro-F1 with the documented tie order",
          sel.cv_macro_f1_mean == best and len(tied) >= 1,
          f"{sel_id} mean={best:.6f} ties={len(tied)} gap_to_next={best - second:.6f}")

    # write, then re-read for reproduction checks
    fold_df.to_csv(out / "q4b_fold_scores.csv", index=False)
    summ.to_csv(out / "q4b_grid_summary.csv", index=False)
    pair.to_csv(out / "q4b_criterion_paired_folds.csv", index=False)
    pair_set.to_csv(out / "q4b_criterion_paired_settings.csv", index=False)
    oof_out.to_csv(out / "q4b_oof_predictions.csv", index=False, float_format="%.17g")
    nodes.to_csv(out / "q4b_small_tree_nodes.csv", index=False)
    paths.to_csv(out / "q4b_small_tree_paths.csv", index=False)
    leaf_tab.to_csv(out / "q4b_small_tree_top_leaves.csv", index=False)
    oo = pd.read_csv(out / "q4b_oof_predictions.csv", float_precision="round_trip")
    so = oo[oo.candidate_id == sel_id]
    re_f = so.groupby("cv_fold").apply(lambda q: pd.Series(scores(q.y_true, q.y_pred)), include_groups=False)
    sf = fold_df[fold_df.candidate_id == sel_id].set_index("fold").sort_index()
    check("selected candidate: 2,654 unique OOF rows; fold scores and mean/SD recomputed from the saved OOF file",
          len(so) == 2654 and so.row_id.is_unique and set(so.row_id) == set(train_ids)
          and (so.y_true.to_numpy() == y.loc[so.row_id].to_numpy()).all()
          and np.allclose(re_f.macro_f1.to_numpy(), sf.cv_macro_f1.to_numpy(), atol=1e-12)
          and np.allclose(re_f.accuracy.to_numpy(), sf.cv_accuracy.to_numpy(), atol=1e-12)
          and np.isclose(re_f.macro_f1.mean(), sel.cv_macro_f1_mean, atol=1e-12)
          and np.isclose(re_f.macro_f1.std(ddof=1), sel.cv_macro_f1_sd, atol=1e-12))
    re_s = fold_df.groupby("candidate_id").cv_macro_f1.agg(["mean", lambda s: s.std(ddof=1)])
    re_s.columns = ["m", "s"]
    sm = summ.set_index("candidate_id")
    check("grid summary mean / sample SD reproduce from the fold table (192 candidates)",
          np.allclose(re_s.loc[sm.index, "m"], sm.cv_macro_f1_mean) and np.allclose(re_s.loc[sm.index, "s"],
                                                                                     sm.cv_macro_f1_sd))
    check("gini/entropy pairing: 96 settings x 5 folds, same fold rows, diffs reproduce",
          len(pair) == 480 and len(pair_set) == 96 and pair.notna().all().all()
          and np.allclose(pair_set.diff_macro_f1_mean,
                          pair_set.entropy_cv_macro_f1_mean - pair_set.gini_cv_macro_f1_mean))
    check("explanation tree: node counts from data == n_node_samples; leaf predictions == majority class",
          (nodes.n_rows_counted == nodes.n_samples).all()
          and (nodes[[f"n_{cl}" for cl in CLASSES]].sum(axis=1) == nodes.n_samples).all()
          and leaf_tab.predict_matches_tree.all() and int(tree.get_depth()) <= 3
          and int(nodes[nodes.is_leaf].n_samples.min()) >= 5,
          f"depth={tree.get_depth()} leaves={tree.get_n_leaves()}")
    check("three top leaves distinct, ordered by support (tie -> smaller node id), full root-to-leaf paths",
          leaf_tab.leaf_node.is_unique and len(leaf_tab) == 3
          and all(len(paths[paths.leaf_rank == r]) == nd.at[int(leaf_tab.leaf_node[r - 1]), "depth"]
                  for r in (1, 2, 3)))

    def rec(r):
        return {kk: (None if (kk == "max_depth" and r[kk] == "None") else
                     (int(r[kk]) if kk in ("max_depth", "min_samples_leaf", "grid_order") else r[kk]))
                for kk in keys} | {
            "cv_macro_f1_mean": float(r.cv_macro_f1_mean), "cv_macro_f1_sd": float(r.cv_macro_f1_sd),
            "cv_accuracy_mean": float(r.cv_accuracy_mean), "cv_accuracy_sd": float(r.cv_accuracy_sd),
            "fit_macro_f1_mean": float(r.fit_macro_f1_mean), "leaves_mean": float(r.leaves_mean),
            "depth_mean": float(r.depth_mean)}
    n_fail = sum(not c["pass"] for c in checks)
    selection = {
        "question": "Q4(b) single decision tree grid on the 5 saved train folds",
        "command": "python scripts/q4b_tree_tuning.py" + ("" if out == C.OUT_DIR / "q4b" else f" --out-dir {out}"),
        "grid": {"criterion": CRITERIA, "max_depth": DEPTHS, "min_samples_leaf": LEAVES, "ccp_alpha": ALPHAS,
                 "fixed": {"class_weight": None, "random_state": C.SEED, "other": "DecisionTreeClassifier defaults"}},
        "n_candidates": len(cands), "n_fits": len(fold_df),
        "rows_used": "train split only (2,654 rows parsed from the raw archive), 5 saved folds; "
                     "validation and final-test inputs/labels not read",
        "selection_rule": "highest mean CV Macro-F1; within 1e-12 of the best: fewer mean leaves, smaller max_depth "
                          "(None last), larger min_samples_leaf, larger ccp_alpha, then gini",
        "selected": rec(sel), "n_within_tol_of_best": int(len(tied)),
        "tied_candidates": tied.candidate_id.tolist(), "gap_to_next_best": float(best - second),
        "best_per_criterion": {cr: rec(r) for cr, r in best_per_crit.items()},
        "baseline_q4a": rec(summ[summ.candidate_id == base_id].iloc[0]),
        "criterion_pairing": pair_overall,
        "explanation_tree": {**EXPLAIN, "fit_rows": 2654, "depth": int(tree.get_depth()),
                             "leaves": int(tree.get_n_leaves()), "train_fit_scores": ex_scores,
                             "top_leaves": leaf_tab.drop(columns=["predict_matches_tree"]).to_dict("records")},
        "n_checks": len(checks), "n_failed": n_fail,
        "inputs_sha256": {"raw_zip": info["raw_sha256"], "student_splits.csv": D.sha256_file(SPLITS),
                          "q4a_oof_predictions.csv": D.sha256_file(Q4A / "q4a_oof_predictions.csv"),
                          "q4a_fold_scores.csv": D.sha256_file(Q4A / "q4a_fold_scores.csv")},
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
    }
    with open(out / "q4b_selection.json", "w", encoding="utf-8") as f:
        json.dump(selection, f, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    pd.DataFrame(checks).to_csv(out / "q4b_checks.csv", index=False)

    pd.set_option("display.width", 220)
    cols = ["candidate_id", "cv_macro_f1_mean", "cv_macro_f1_sd", "cv_accuracy_mean", "fit_macro_f1_mean",
            "leaves_mean", "depth_mean"]
    print("\nTop 10 by mean CV Macro-F1:\n", summ.sort_values("cv_macro_f1_mean", ascending=False)[cols].head(10)
          .round(4).to_string(index=False))
    print("\nBaseline:\n", summ[summ.candidate_id == base_id][cols].round(4).to_string(index=False))
    print(f"\nSelected: {sel_id}  (ties within 1e-12: {len(tied)})")
    print("\nCriterion pairing:", {k: v for k, v in pair_overall.items() if k != "by_max_depth"})
    print("\nTop leaves:\n", leaf_tab.round(3).to_string(index=False))
    print(f"\n{len(checks) - n_fail}/{len(checks)} checks passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
