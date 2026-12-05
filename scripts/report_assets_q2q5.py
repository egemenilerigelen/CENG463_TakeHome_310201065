"""Format saved Q2–Q5 results for the report. No fitting or scoring."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "report_assets"
CLASSES = ("Dropout", "Enrolled", "Graduate")
MODELS = {
    "majority_dummy": "Dummy", "logreg": "LR", "logreg_ref": "LR ref.",
    "gnb": "GNB", "knn": r"$k$-NN", "decision_tree": "DT",
    "random_forest": "RF", "adaboost": "AdaBoost", "gradient_boosting": "GB",
    "dummy_mean": "Dummy mean", "ols": "OLS", "ridge": "Ridge",
    "lasso": "Lasso", "tree": "Depth-12 tree", "ridge_a1": "Ridge",
    "lasso_a0.1": "Lasso", "tree_d4": "Depth-4 tree",
}
SOURCES = {}
TABLES = []


def read(section, name):
    path = ROOT / "outputs" / section / name
    raw = path.read_bytes()
    SOURCES[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
    return list(csv.DictReader(raw.decode("utf-8").splitlines()))


def rows(name, data):
    body = "".join(" & ".join(map(str, row)) + r" \\" + "\n" for row in data)
    TABLES.append("\\newcommand{\\" + name + "}{%\n" + body + "}\n")


def fmt(row, *keys, digits=4):
    return tuple(f"{float(row[k]):.{digits}f}" if row[k] else "--" for k in keys)


def spread(row, mean, sd, digits=4):
    a, b = fmt(row, mean, sd, digits=digits)
    return rf"${a} \pm {b}$"


def timing(row, median, iqr, digits):
    a, b = fmt(row, median, iqr, digits=digits)
    return f"{a} ({b})"


def class_detail(name, models, per_class, confusion):
    rows(name, (
        (model if cls == CLASSES[0] else "", cls,
         *fmt(per_class[key, cls], "precision", "recall", "f1"),
         per_class[key, cls]["support"], *confusion[key, cls])
        for key, model in models
        for cls in CLASSES
    ))


def draw_explanation_tree():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nodes = {int(r["node_id"]): r for r in read("q4b", "q4b_small_tree_nodes.csv")}
    leaves = iter(range(sum(r["is_leaf"] == "True" for r in nodes.values())))
    positions = {}

    def place(node_id):
        node = nodes[node_id]
        if node["is_leaf"] == "True":
            x = next(leaves)
        else:
            x = sum(place(int(float(node[side]))) for side in ("left_child", "right_child")) / 2
        positions[node_id] = (x, -int(node["depth"]))
        return x

    place(0)
    fig = plt.figure(figsize=(6.3, 3.05))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(-0.51, 7.51), ylim=(-3.37, 0.35))
    ax.axis("off")
    colors = {"Dropout": "#f8e8e1", "Enrolled": "#f8f0d4", "Graduate": "#e0edf5"}
    fields = {"Curricular units 1st sem (approved)": "Approved units",
              "Curricular units 1st sem (enrolled)": "Enrolled units",
              "Age at enrollment": "Enrollment age"}
    for node_id, node in nodes.items():
        x, y = positions[node_id]
        counts = "/".join(node["n_" + c] for c in CLASSES)
        if node["is_leaf"] == "True":
            label = f"Leaf {node_id}\n{node['predicted']}\n{counts}"
            fill = colors[node["predicted"]]
        else:
            field, limit = node["left_condition_raw"].split(" <= ")
            label = f"{fields[field]} ≤ {limit}?\n{counts}"
            fill = "white"
            for side, branch in (("left_child", "Yes"), ("right_child", "No")):
                cx, cy = positions[int(float(node[side]))]
                ax.plot([x, cx], [y - 0.13, cy + 0.22], color="#7b8792", lw=0.75, zorder=1)
                ax.text((x + cx) / 2, (y + cy) / 2 + 0.02, branch, fontsize=7,
                        ha="center", va="center", color="#334554", zorder=2,
                        bbox={"fc": "white", "ec": "none", "pad": 0.6})
        ax.text(x, y, label, ha="center", va="center", fontsize=7.3, linespacing=1.11,
                color="#172530", zorder=3,
                bbox={"boxstyle": "round,pad=0.32", "fc": fill, "ec": "#687785", "lw": 0.65})
    fig.savefig(ASSETS / "q4b_small_tree.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    q2a = read("q2a", "q2a_summary.csv")
    baseline = {(r["model"], r["metric"]): r for r in q2a}
    rows("StudentBaselines", (
        (MODELS[m], *(spread(baseline[m, k], "mean", "sd_sample")
                      for k in ("macro_f1", "accuracy")))
        for m in dict.fromkeys(r["model"] for r in q2a)
    ))
    selected = read("q2b", "q2b_selected.csv")
    rows("StudentSelected", (
        (MODELS[r["family"]], spread(r, "macro_f1_mean", "macro_f1_sd_sample"),
         spread(r, "accuracy_mean", "accuracy_sd_sample")) for r in selected
    ))
    q2c = read("q2c", "q2c_metrics.csv")
    rows("StudentValidation", (
        (MODELS[r["model"]], *fmt(r, "macro_f1", "accuracy", "macro_ovr_roc_auc"))
        for r in q2c
    ))
    class_detail("StudentValidationClasses",
                 [(r["model"], MODELS[r["model"]]) for r in q2c],
                 {(r["model"], r["class"]): r for r in read("q2c", "q2c_per_class_metrics.csv")},
                 {(r["model"], r["true_class"]): tuple(r["pred_" + c] for c in CLASSES)
                  for r in read("q2c", "q2c_confusion_matrices.csv")})
    rows("WeightingClasses", (
        (r["class"], r["n_correct_cw_None"], r["n_correct_cw_balanced"],
         *fmt(r, "precision_cw_None", "precision_cw_balanced",
              "recall_cw_None", "recall_cw_balanced", "f1_cw_None", "f1_cw_balanced"))
        for r in read("q2d", "q2d_pooled_change_balanced_minus_None.csv")
    ))
    rows("StudentErrors", (
        (r["row_id"], r["y_true"], r["y_pred"], r["kind"], *fmt(r, "margin", digits=3),
         r["Curricular units 1st sem (enrolled)"], r["Curricular units 1st sem (approved)"],
         *fmt(r, "Curricular units 1st sem (grade)", digits=1))
        for r in read("q2e", "q2e_selected_examples.csv")
    ))

    rows("ConcreteBaselines", (
        (MODELS[r["model"]], *(spread(r, k + "_mean", k + "_sd_sample", 3)
                              for k in ("mae", "rmse", "r2")))
        for r in read("q3b", "q3b_summary.csv")
    ))
    rows("ConcreteCoefficients", (
        (r["field"].replace("_", " ").capitalize(), *fmt(r, "coef_ols", "coef_ridge",
         "coef_lasso", "train_vif", digits=2))
        for r in read("q3d", "q3d_coefficients_standardised.csv")
    ))
    rows("ConcreteValidation", (
        (MODELS[r["model"]], *fmt(r, "val_mae_mpa", "val_rmse_mpa", digits=3),
         *fmt(r, "val_r2"))
        for r in sorted(read("q3e", "q3e_validation_metrics.csv"), key=lambda r: int(r["cv_rank"]))
    ))
    rows("ConcreteResiduals", (
        (r["row_id"], int(float(r["age_days"])), *fmt(r, "cement", "slag", "fly_ash", digits=0),
         *fmt(r, "y_true_mpa", "y_pred_mpa", "residual_mpa", digits=2), r["leaf_n_train_rows"])
        for r in read("q3e", "q3e_tree_top5_residuals.csv")
    ))
    rows("ConcreteTest", (
        (int(r["cv_rank"]), MODELS[r["model"]] + (r"$^\ast$" if r["selected_before_test"] == "True" else ""),
         *fmt(r, "mae_mpa", "rmse_mpa", digits=3), *fmt(r, "r2"))
        for r in sorted(read("q3_final", "q3_metrics.csv"), key=lambda r: int(r["cv_rank"]))
    ))

    rows("TreeBaselines", (
        (MODELS[r["model"]], spread(r, "cv_macro_f1_mean", "cv_macro_f1_sd"),
         *fmt(r, "val_macro_f1", "val_accuracy"))
        for r in read("q4a", "q4a_summary.csv")
    ))
    rows("TreeValidation", (
        (MODELS[r["model"]], *fmt(r, "val_macro_f1", "val_accuracy", "f1_Enrolled"),
         timing(r, "fit_median_s", "fit_iqr_s", 4),
         timing(r, "predict885_median_ms", "predict885_iqr_ms", 2))
        for r in read("q4e", "q4e_summary.csv")
    ))
    rows("TreeImportance", (
        (MODELS[r["model"]], *fmt(r, "perm_drop_mean", "perm_drop_sd"),
         r["perm_rank"], *fmt(r, "builtin_importance"), r["builtin_rank"].removesuffix(".0") or "--")
        for r in read("q4e", "q4e_importance_comparison.csv")
        if r["field"] == "Curricular units 1st sem (approved)"
    ))

    rows("FinalistCV", (
        (MODELS[r["model"]], spread(r, "macro_f1_mean", "macro_f1_sd"),
         spread(r, "accuracy_mean", "accuracy_sd"))
        for r in read("q5a", "q5a_cv_summary.csv")
    ))
    criteria = read("q5d", "q5d_criteria.csv")
    criteria.sort(key=lambda r: int(r["rank_baseline"]))
    rows("SelectionScores", (
        (MODELS[r["model"]], *fmt(r, "clean_macro_f1", "robustness_mean_macro_f1"),
         *fmt(r, "score_interpretability", "score_cost", "score_complexity", digits=3),
         *fmt(r, "total_baseline"))
        for r in criteria
    ))
    q5_times = read("q5d", "q5d_timing_summary.csv")
    q5_time = {(r["model"], r["phase"]): r for r in q5_times}
    rows("SelectionTimings", (
        (MODELS[r["model"]], *(timing(q5_time[r["model"], phase], "median_ms", "iqr_ms", 3)
                              for phase in ("fit", "predict")))
        for r in criteria
    ))
    ids = {r["candidate_id"]: MODELS[r["model"]] for r in criteria}
    q5d = read("q5d", "q5d_scenarios.csv")
    rows("WeightScenarios", (
        (r["scenario"].replace("_", " ").capitalize(),
         "/".join(f"{100 * float(r[key]):.1f}" for key in
                  ("w_clean", "w_robustness", "w_interpretability", "w_cost", "w_complexity")),
         ids[r["first"]], ids[r["second"]], *fmt(r, "gap_first_second"))
        for r in q5d
    ))
    q5e = sorted(read("q5e_final", "q5e_metrics.csv"), key=lambda r: int(r["q5d_baseline_rank"]))
    rows("StudentTest", (
        (r["q5d_baseline_rank"], MODELS[r["model"]] + (r"$^\ast$" if r["selected_by_pretest_freeze"] == "True" else ""),
         *fmt(r, "macro_f1", "accuracy", "macro_ovr_roc_auc"))
        for r in q5e
    ))
    q5e_classes = {(r["candidate_id"], r["class"]): r for r in read("q5e_final", "q5e_per_class.csv")}
    counts = {(r["candidate_id"], r["true"], r["predicted"]): r["count"]
              for r in read("q5e_final", "q5e_confusion_matrices.csv")}
    matrices = {(key, true): tuple(counts[key, true, pred] for pred in CLASSES)
                for key in ids for true in CLASSES}
    lr = q5e[0]["candidate_id"]
    class_detail("SelectedTestClasses", [(lr, ids[lr])], q5e_classes, matrices)
    class_detail("OtherTestClasses", [(r["candidate_id"], MODELS[r["model"]]) for r in q5e[1:]],
                 q5e_classes, matrices)

    draw_explanation_tree()
    (ASSETS / "results_tables.tex").write_text(
        "% Generated by scripts/report_assets_q2q5.py from saved CSV files.\n" + "\n".join(TABLES),
        encoding="utf-8",
    )
    (ASSETS / "results_sources.json").write_text(
        json.dumps(SOURCES, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
