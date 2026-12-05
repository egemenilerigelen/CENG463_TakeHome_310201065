"""Q1(e) report assets: dataset audit table and experimental-protocol diagram (LaTeX).

Every number is recomputed from the pinned raw data and the saved split/fold
files, then cross-checked against the stage-1 audit outputs and the Q1(c)/Q1(d)
outputs. The script stops (exit 1) on any mismatch, so the LaTeX files can only
be written from verified numbers.

Writes
    report_assets/q1e_audit_table.tex        table environment (needs booktabs)
    report_assets/q1e_protocol_diagram.tex   standalone TikZ picture -> compile to PDF
    report_assets/q1e_protocol_figure.tex    figure environment including the PDF (needs graphicx)
    report_assets/q1e_numbers.json           every number used, with its source

Usage
    .venv/bin/python scripts/q1e_report_assets.py
    tectonic --outdir report_assets report_assets/q1e_protocol_diagram.tex
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ceng463 import config as C  # noqa: E402
from ceng463.data import load_student_with_splits  # noqa: E402

OUT = C.ROOT / "report_assets"
AUD = C.AUDIT_DIR / "student"
FOLD_COL = "cv_fold"
ACADEMIC = C.TIER_SEM1 + C.TIER_SEM2
fails = []


def same(name, computed, *refs):
    """Record a check that `computed` equals every reference value."""
    ok = all(computed == r for r in refs)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {computed}" + ("" if ok else f" refs={refs}"))
    if not ok:
        fails.append(name)
    return computed


def fmt(n):
    return f"{n:,}"


def numbers():
    df = load_student_with_splits()
    summ = json.loads((AUD / "audit_summary.json").read_text())
    cons = pd.read_csv(AUD / "consistency_checks.csv").set_index("check").n_rows
    counts = pd.read_csv(C.SPLIT_DIR / "student_class_counts_by_subset.csv").set_index("subset")
    unseen = pd.read_csv(C.SPLIT_DIR / "student_unseen_categories.csv")
    q1c = pd.read_csv(C.OUT_DIR / "preprocessing" / "q1c_fold_summary.csv")
    q1d = pd.read_csv(C.OUT_DIR / "q1d_leakage" / "q1d_summary.csv")
    preds = [c for c in df.columns if c not in ("row_id", C.TARGET, "split", FOLD_COL)]
    n = {}

    n["n_rows"] = same("records", len(df), summ["n_rows"], 4424)
    n["n_predictors"] = same("raw predictors", len(preds), summ["n_features"], 36)
    n["types"] = same("raw predictor types (nominal, binary, ordinal, numeric)",
                      (len(C.NOMINAL), len(C.BINARY), len(C.ORDINAL), len(C.NUMERIC)), (9, 8, 1, 18))
    same("typed lists cover the raw predictors exactly",
         sorted(C.NOMINAL + C.BINARY + C.ORDINAL + C.NUMERIC) == sorted(preds), True)
    cc = df[C.TARGET].value_counts()
    n["class_counts"] = same("class counts", {c: int(cc[c]) for c in C.CLASS_ORDER}, summ["class_counts"],
                             {"Dropout": 1421, "Enrolled": 794, "Graduate": 2209})
    n["class_pct"] = {c: round(100 * cc[c] / len(df), 2) for c in C.CLASS_ORDER}
    same("class percentages", n["class_pct"], summ["class_percent"])
    n["missing_cells"] = same("missing cells", int(df[preds + [C.TARGET]].isna().sum().sum()),
                              summ["total_missing_cells"], 0)
    n["undocumented_codes"] = same("undocumented codes", len(summ["undocumented_codes_present"]), 0)
    coded_missing = pd.DataFrame({
        f"{parent}'s {field}": df[f"{parent}'s {field}"].eq(code)
        for parent in ("Mother", "Father")
        for field, code in (("qualification", 34), ("occupation", 99))
    })
    n["coded_missing_cells"] = int(coded_missing.sum().sum())
    n["coded_missing_students"] = int(coded_missing.any(axis=1).sum())
    n["dup_rows"] = same("duplicate rows", int(df.duplicated(subset=preds + [C.TARGET]).sum()),
                         summ["duplicates"]["full_row_duplicates_incl_target"], 0)
    n["dup_vec_36"] = same("duplicate 36-predictor vectors", int(df.duplicated(subset=preds).sum()),
                           summ["duplicates"]["duplicate_feature_vectors_all36"], 0)
    n["dup_vec_24"] = same("duplicate 24-predictor vectors", int(df.duplicated(subset=C.FEATURES_MAIN).sum()),
                           summ["duplicates"]["duplicate_feature_vectors_main_set"], 0)
    fo = df["Father's occupation"].value_counts()
    n["father_occ_codes"] = same("father's occupation codes observed", int(len(fo)), 46)
    n["father_occ_rare"] = same("father's occupation codes with < 10 records", int((fo < 10).sum()), 32)
    u = unseen.groupby("evaluated_on")[["n_unseen_codes", "n_rows_with_unseen"]].sum()
    n["unseen_val"] = (int(u.loc["val", "n_unseen_codes"]), int(u.loc["val", "n_rows_with_unseen"]))
    n["unseen_test"] = (int(u.loc["test", "n_unseen_codes"]), int(u.loc["test", "n_rows_with_unseen"]))
    # recompute unseen val/test codes (nominal codes absent from the training partition)
    tr = df[df.split == "train"]
    for part, key in (("val", "unseen_val"), ("test", "unseen_test")):
        p = df[df.split == part]
        codes = sum(len(set(p[c]) - set(tr[c])) for c in C.NOMINAL)
        unknown = pd.DataFrame({c: ~p[c].isin(tr[c]) for c in C.NOMINAL})
        cells = int(unknown.sum().sum())
        same(f"nominal codes in {part} absent from training (field-code pairs, cells)", (codes, cells), n[key])
        n[key + "_students"] = int(unknown.any(axis=1).sum())
    n["app_order_0"] = same("application order == 0", int((df["Application order"] == 0).sum()),
                            int(cons["Application order == 0"]), 1)
    n["app_order_9"] = same("application order == 9", int((df["Application order"] == 9).sum()),
                            int(cons["Application order == 9"]), 1)
    allzero = (df[ACADEMIC] == 0).all(axis=1)
    n["allzero_records"] = same("all 12 academic fields zero", int(allzero.sum()),
                                int(cons["1st & 2nd semester records both empty"]), 180)
    n["allzero_course171"] = same("... of which in course 171", int((allzero & (df.Course == 171)).sum()),
                                  int(cons["1st empty record & Course==171"]), 180)
    n["course171_total"] = same("students in course 171", int((df.Course == 171).sum()), 215)
    g0 = df["Curricular units 1st sem (grade)"] == 0
    n["grade0"] = same("first-semester grade == 0", int(g0.sum()),
                       int(cons["1st: grade == 0 (structural zero: no approved unit)"]), 718)
    same("grade == 0 rows all have 0 approved units",
         bool((df.loc[g0, "Curricular units 1st sem (approved)"] == 0).all()), True)
    n["grade0_with_eval"] = same("grade == 0 rows with >= 1 evaluation",
                                 int((df.loc[g0, "Curricular units 1st sem (evaluations)"] > 0).sum()), 369)
    grades = df["Curricular units 1st sem (grade)"]
    approved = df["Curricular units 1st sem (approved)"]
    unusual = grades[(grades > 0) & (grades < 10) & (approved > 0)]
    same("positive grade below 10 with an approved unit", unusual.tolist(), [9.8])
    same("recorded count for positive grade below 10 with approval", len(unusual),
         int(cons["1st: 0 < grade < 10 & approved > 0"]))
    n["feature_tiers"] = same("tiers (enrollment, sem1, ambiguous, sem2)",
                              (len(C.TIER_ENROLLMENT), len(C.TIER_SEM1), len(C.TIER_AMBIGUOUS),
                               len(C.TIER_SEM2)), (18, 6, 6, 6))
    same("tiers partition the 36 predictors",
         sorted(C.TIER_ENROLLMENT + C.TIER_SEM1 + C.TIER_AMBIGUOUS + C.TIER_SEM2) == sorted(preds), True)
    main = C.FEATURES_MAIN
    n["main_types"] = same("main-set types (nominal, binary, ordinal, numeric)",
                           tuple(sum(f in L for f in main) for L in (C.NOMINAL, C.BINARY, C.ORDINAL, C.NUMERIC)),
                           (9, 5, 1, 9))
    sizes = df.split.value_counts()
    n["split"] = same("split sizes (train, val, test)",
                      (int(sizes["train"]), int(sizes["val"]), int(sizes["test"])),
                      tuple(int(counts.loc[s, "n"]) for s in ("train", "val", "test")), (2654, 885, 885))
    folds = tr[FOLD_COL].value_counts().sort_index()
    n["fold_eval"] = (int(folds.min()), int(folds.max()))
    n["fold_fit"] = (int(len(tr) - folds.max()), int(len(tr) - folds.min()))
    same("fold held-out / fit sizes", (n["fold_eval"], n["fold_fit"]), ((530, 531), (2123, 2124)))
    same("q1c fit/eval sizes agree", (int(q1c.n_eval.min()), int(q1c.n_eval.max()),
                                      int(q1c.n_fit.min()), int(q1c.n_fit.max())), (530, 531, 2123, 2124))
    same("val/test rows carry no fold id", bool((df.loc[df.split != "train", FOLD_COL] == -1).all()), True)
    n["onehot_cols"] = (int(q1c[q1c.profile == "scaled"].n_out_cols.min()),
                        int(q1c[q1c.profile == "scaled"].n_out_cols.max()))
    same("one-hot profile width", n["onehot_cols"], (193, 205))
    d = q1d.set_index(["metric", "quantity"])
    n["q1d_macro_f1"] = (round(float(d.loc[("macro_f1", "VALID"), "mean"]), 4),
                         round(float(d.loc[("macro_f1", "INVALID_SEM2"), "mean"]), 4))
    same("Q1(d) macro-F1 means (valid, invalid)", n["q1d_macro_f1"], (0.6116, 0.6637))
    n["seed"] = C.SEED
    return n


AUDIT_TABLE = r"""% Generated by scripts/q1e_report_assets.py from outputs/audit, outputs/splits and the
% pinned raw data. Do not edit numbers by hand; rerun the script. Requires booktabs only.
\begin{table}[htbp]
\centering
\caption{Dataset audit of the student data (UCI 697) and the decision applied to each
finding. Counts refer to all <N> records unless stated otherwise.}
\label{tab:q1e-audit}
\small
\newcommand*{\qeR}{\raggedright\let\\\tabularnewline}% local: ragged-right cells, no extra package
\begin{tabular}{@{}p{0.17\linewidth}p{0.43\linewidth}p{0.34\linewidth}@{}}
\toprule
Audit item & Finding & Decision applied \\
\midrule
\qeR Size and schema &
\qeR <N> students; <P> raw predictors (<NOM> nominal, <BIN> binary, <ORD> ordinal,
<NUM> numeric) and a three-class target. &
\qeR All records retained. The row identifier is not a model input. \\
\addlinespace
\qeR Class distribution &
\qeR Dropout <D> (<DP>\%), Enrolled <E> (<EP>\%), Graduate <G> (<GP>\%).
\emph{Enrolled} is the smallest class. &
\qeR Stratified 60/20/20 split (<TR>/<VA>/<TE>) and stratified five-fold CV within
training; Macro-F1 is the selection metric. \\
\addlinespace
\qeR Missing values &
\qeR No empty cells. Documented unknown qualification or blank occupation codes
occur in <MISS> cells across <AFFECTED> students. &
\qeR Keep these codes as nominal categories. Fold-fitted imputers fill actual
missing values (Q1(c)). \\
\addlinespace
\qeR Duplicates &
\qeR No duplicate records; no duplicate predictor vectors in the <P> raw or the
24 main predictors. &
\qeR No de-duplication required. \\
\addlinespace
\qeR Rare and unseen categories &
\qeR <FR> of the <FC> observed father's-occupation codes occur fewer than ten times.
Validation has <UVC> unseen field--code pairs across <UVS> students. Test has
<UTC> across <UTS> students. The reference vocabulary is the training partition. &
\qeR One-hot encoding fitted per fold with \texttt{handle\_unknown='ignore'}; rare
codes are not merged. \\
\addlinespace
\qeR Unusual values &
\qeR Application order 0 and 9 occur once each. &
\qeR Retained; both lie in the documented 0--9 range. \\
\addlinespace
\qeR All-zero academic records &
\qeR All 12 first- and second-semester academic fields are zero for <AZ> records,
all in course 171 (<AZ> of its <CT> students). The cause cannot be established
from the released data. &
\qeR Retain all records and use the same preprocessing for every course.
A flag computed from all 12 fields would cross the prediction cutoff. \\
\addlinespace
\qeR First-semester grades &
\qeR <G0> records have a first-semester grade average of 0; all have zero approved
units and <G0E> have at least one evaluation. One record has a 9.8 average
and at least one approved unit. &
\qeR Preserve the recorded grades and approvals, including structural zeros. \\
\addlinespace
\qeR Feature availability (<P> $\rightarrow$ 24) &
\qeR We assign <T1> fields to enrollment and <T2> to the first semester based on their meanings.
The reference dates of three financial-status
and three macroeconomic fields could not be established. <T4> second-semester
fields are recorded after the prediction cutoff. &
\qeR Main set of 24 predictors (<MNOM> nominal, <MBIN> binary, <MORD> ordinal,
<MNUM> numeric). The <T3> ambiguously dated fields are excluded. The
second-semester fields appear only in the deliberately invalid Q1(d)
condition \texttt{INVALID\_SEM2}. \\
\bottomrule
\end{tabular}
\end{table}
"""

DIAGRAM = r"""% Generated by scripts/q1e_report_assets.py. Compile:
%   tectonic --outdir report_assets report_assets/q1e_protocol_diagram.tex
\documentclass[tikz,border=4pt]{standalone}
\usetikzlibrary{positioning,arrows.meta,fit,backgrounds,calc}
\begin{document}
\sffamily\small
\begin{tikzpicture}[
  node distance=5mm and 6mm,
  >={Stealth[length=2.2mm]},
  box/.style={draw, rounded corners=2pt, align=center, inner sep=3pt, fill=white},
  done/.style={box, thick},
  plan/.style={box, dashed, draw=black!60, text=black!75},
  bad/.style={box, very thick, draw=red!70!black, text=red!50!black, fill=red!4},
  part/.style={done, minimum width=28mm, minimum height=10mm},
  cell/.style={minimum width=34mm},
  lab/.style={font=\scriptsize, align=center, text=black!70},
  arr/.style={->, thick},
  parr/.style={->, thick, dashed, draw=black!60},
  barr/.style={->, very thick, draw=red!70!black},
]
% ---------------- raw data, audit, split ---------------------------------------
\node[done, minimum width=80mm] (raw) {UCI 697 archive, SHA-256 pinned\\<N> students, <P> raw predictors, 3 classes};
\node[done, minimum width=80mm, below=of raw] (audit) {Q1(a) audit and prediction-time cutoff\\
  24 main predictors: 18 enrollment-time + 6 first-semester};
\node[box, right=8mm of audit, font=\scriptsize, align=left] (excl)
  {Not in the main set:\\6 ambiguously dated fields (excluded)\\6 second-semester fields (Q1(d) only)};
\node[done, minimum width=80mm, below=of audit] (split) {Q1(b) stratified split, seed <SEED>\\fixed before any fitting};
\draw[arr] (raw) -- (audit);
\draw[arr] (audit) -- (split);
\draw[->, thick, black!60] (audit) -- (excl);

\node[part, below=12mm of split] (val) {Validation\\<VA> students};
\node[part, left=30mm of val] (train) {Training\\<TR> students};
\node[part, right=30mm of val] (test) {Test\\<TE> students};
\foreach \p in {train,val,test} \draw[arr] (split.south) -- (\p.north);

% ---------------- cross-validation inside training only -------------------------
\node[done, below=9mm of train] (folds) {Five stratified folds, seed <SEED>\\built from the training partition only};
\draw[arr] (train) -- (folds);

\node[box, cell, below left=9mm and -17mm of folds] (fit) {Fit rows\\4 folds, <FF> students};
\node[box, cell, below right=9mm and -17mm of folds] (held) {Held-out fold\\<FE> students};
\node[done, cell, below=6mm of fit] (pipe) {New pipeline per fold:\\\texttt{fit} imputation,\\encoding, scaling\\and model};
\node[done, cell, below=6mm of held] (pred) {\texttt{transform} and\\\texttt{predict} only};
\draw[arr] (folds) -- (fit);
\draw[arr] (folds) -- (held);
\draw[arr] (fit) -- (pipe);
\draw[arr] (held) -- (pred);
\draw[arr] (pipe) -- node[lab, above] {fitted\\state} (pred);
\node[done, cell, below=6mm of pred] (oof) {Fold scores and\\out-of-fold predictions};
\draw[arr] (pred) -- (oof);
\begin{scope}[on background layer]
  \node[draw, rounded corners=4pt, fill=black!4, inner xsep=5pt, inner ysep=4pt,
        fit=(fit)(held)(pipe)(pred)(oof)] (loop) {};
\end{scope}
\node[lab, anchor=south west, align=left] at ($(loop.north west)+(0,0.5mm)$) {repeated for each\\fold $k=0,\dots,4$};

% ---------------- valid branch: model development ------------------------------
\node[plan, cell, below=9mm of oof] (tune) {Valid inputs (24)\\tuning and candidate\\comparison (Q2, Q4)};
\draw[parr] (oof) -- (tune);

% ---------------- invalid branch: Q1(d) only -----------------------------------
\node[bad, cell, below=9mm of loop.south -| pipe] (inv) {\textbf{INVALID\_SEM2}\\24 + 6 second-semester\\fields; same folds\\and pipeline};
\node[bad, cell, below=5mm of inv] (invend) {Q1(d) demonstration only\\Macro-F1 <QV> $\rightarrow$ <QI>\\never a candidate};
\draw[barr] (loop.south -| pipe) -- (inv.north);
\draw[barr] (inv) -- (invend);
\node[red!60!black, font=\bfseries, below=1.5mm of invend] {$\otimes$ ends here};

% ---------------- validation and test roles -----------------------------------
\node[plan, below=9mm of val] (valuse) {Error analysis,\\robustness and\\model selection\\(Q2, Q4, Q5)};
\node[plan, below=9mm of test] (testuse) {Refit on train + validation\\and evaluate each frozen\\candidate once (Q5)};
\draw[parr] (val) -- (valuse);
\draw[parr] (test) -- (testuse);
\draw[parr] (tune.east) -| node[lab, pos=0.25, below] {candidates} (valuse.south);
\draw[parr] (valuse.east) -- node[lab, above] {frozen} (testuse.west);

% ---------------- legend --------------------------------------------------------
\node[anchor=south east, align=left, font=\scriptsize, draw=black!30, rounded corners=2pt, inner sep=4pt]
  at (test.east |- invend.south) (leg) {%
  \tikz[baseline=-0.6ex]\draw[thick] (0,0) -- (6mm,0); Q1 audit and pipeline\\[2pt]
  \tikz[baseline=-0.6ex]\draw[thick,dashed,black!60] (0,0) -- (6mm,0); Q2--Q5 development and final evaluation\\[2pt]
  \tikz[baseline=-0.6ex]\draw[very thick,red!70!black] (0,0) -- (6mm,0); deliberately invalid, Q1(d) only};
\end{tikzpicture}
\end{document}
"""

FIGURE = r"""% Generated by scripts/q1e_report_assets.py. Requires graphicx; compile the diagram first.
\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{report_assets/q1e_protocol_diagram.pdf}
\caption{Experimental protocol for the student task. Partitions and folds are fixed
before any fitting. Folds are built from the training partition only, and in each
fold a new pipeline learns preprocessing and model parameters from the fit rows
only. The deliberately invalid \texttt{INVALID\_SEM2} branch ends at the Q1(d)
demonstration. Dashed boxes mark subsequent model development and evaluation.}
\label{fig:q1e-protocol}
\end{figure}
"""


def fill(template, n):
    cp, cc = n["class_pct"], n["class_counts"]
    rep = {
        "<N>": fmt(n["n_rows"]), "<P>": str(n["n_predictors"]),
        "<NOM>": str(n["types"][0]), "<BIN>": str(n["types"][1]), "<ORD>": str(n["types"][2]),
        "<NUM>": str(n["types"][3]),
        "<D>": fmt(cc["Dropout"]), "<E>": fmt(cc["Enrolled"]), "<G>": fmt(cc["Graduate"]),
        "<DP>": f"{cp['Dropout']:.2f}", "<EP>": f"{cp['Enrolled']:.2f}", "<GP>": f"{cp['Graduate']:.2f}",
        "<TR>": fmt(n["split"][0]), "<VA>": fmt(n["split"][1]), "<TE>": fmt(n["split"][2]),
        "<FR>": str(n["father_occ_rare"]), "<FC>": str(n["father_occ_codes"]),
        "<UVC>": str(n["unseen_val"][0]), "<UVS>": str(n["unseen_val_students"]),
        "<MISS>": str(n["coded_missing_cells"]), "<AFFECTED>": str(n["coded_missing_students"]),
        "<UTC>": str(n["unseen_test"][0]), "<UTS>": str(n["unseen_test_students"]),
        "<AZ>": str(n["allzero_records"]), "<CT>": str(n["course171_total"]),
        "<G0>": str(n["grade0"]), "<G0E>": str(n["grade0_with_eval"]),
        "<T1>": str(n["feature_tiers"][0]), "<T2>": str(n["feature_tiers"][1]),
        "<T3>": str(n["feature_tiers"][2]), "<T4>": str(n["feature_tiers"][3]),
        "<MNOM>": str(n["main_types"][0]), "<MBIN>": str(n["main_types"][1]),
        "<MORD>": str(n["main_types"][2]), "<MNUM>": str(n["main_types"][3]),
        "<SEED>": str(n["seed"]),
        "<FF>": f"{fmt(n['fold_fit'][0])}--{fmt(n['fold_fit'][1])}",
        "<FE>": f"{n['fold_eval'][0]}--{n['fold_eval'][1]}",
        "<QV>": f"{n['q1d_macro_f1'][0]:.4f}", "<QI>": f"{n['q1d_macro_f1'][1]:.4f}",
    }
    for k, v in rep.items():
        template = template.replace(k, v)
    left = re.findall(r"<[A-Z0-9]+>", template)
    if left:
        raise ValueError(f"unfilled placeholders: {left}")
    return template


def main():
    n = numbers()
    if fails:
        print(f"\n{len(fails)} check(s) failed; LaTeX files not written: {fails}")
        return 1
    OUT.mkdir(exist_ok=True)
    (OUT / "q1e_audit_table.tex").write_text(fill(AUDIT_TABLE, n), encoding="utf-8")
    (OUT / "q1e_protocol_diagram.tex").write_text(fill(DIAGRAM, n), encoding="utf-8")
    (OUT / "q1e_protocol_figure.tex").write_text(FIGURE, encoding="utf-8")
    sources = {
        "raw": "data/raw/uci697_student_dropout.zip (sha256 pinned in ceng463/config.py)",
        "audit": ["outputs/audit/student/audit_summary.json", "outputs/audit/student/consistency_checks.csv"],
        "splits": ["outputs/splits/student_splits.csv", "outputs/splits/student_class_counts_by_subset.csv",
                   "outputs/splits/student_unseen_categories.csv"],
        "q1c": "outputs/preprocessing/q1c_fold_summary.csv",
        "q1d": "outputs/q1d_leakage/q1d_summary.csv",
    }
    (OUT / "q1e_numbers.json").write_text(json.dumps({"numbers": n, "sources": sources}, indent=2,
                                                     ensure_ascii=False), encoding="utf-8")
    print(f"\nAll checks passed; wrote {OUT.relative_to(C.ROOT)}/q1e_*.tex and q1e_numbers.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
