"""Leakage-safe preprocessing for the student dataset (Q1c).

`make_preprocessor(profile)` returns an *unfitted* ColumnTransformer. It is meant
to be the first step of a scikit-learn Pipeline, so every `fit` (inside
cross_val_score, GridSearchCV, ...) learns medians, modes, one-hot categories
and scaler statistics from the fit rows only, and the evaluation rows are only
transformed.

Profiles (decisions recorded in docs/Q1.md under Q1(c)):

    scaled  - Logistic Regression, k-NN
              numeric+ordinal: median impute -> StandardScaler
              nominal:         most-frequent impute -> one-hot (unknown -> all zeros)
              binary:          most-frequent impute, kept as 0/1
    tree    - decision trees, random forest, boosting
              same as `scaled` without the scaler
    gnb     - Gaussian Naive Bayes
              the 10 numeric+ordinal inputs only, median impute, nothing else

Raw zeros are kept as values (they are real "0 units / 0 grade" records, not
missing). Only true NaN is imputed. Columns outside FEATURES_MAIN (Target,
row_id, split, cv_fold, 2nd-semester and ambiguous-time fields) are dropped.

Concrete (Q3): `make_concrete_scaler()` returns an unfitted ColumnTransformer that
selects the eight inputs (CONCRETE_FEATURES) and standardises them; identifier,
group, split, fold and target columns are dropped. Use it as the first step of
the linear-model Pipelines (OLS, Ridge, Lasso) so the scaler is fit on fit rows only.
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C

PROFILES = ("scaled", "tree", "gnb")
PROFILE_MODELS = {
    "scaled": "Logistic Regression, k-NN",
    "tree": "Decision tree, random forest, gradient boosting",
    "gnb": "Gaussian Naive Bayes",
}


def feature_blocks(features=None) -> dict:
    """Split a feature list into numeric(+ordinal), nominal and binary blocks.

    Order inside each block follows the feature list. Raises if a feature has
    no declared type, so a new column cannot slip through untyped.
    """
    features = list(C.FEATURES_MAIN if features is None else features)
    typed = {"numeric": C.NUMERIC + C.ORDINAL, "nominal": C.NOMINAL, "binary": C.BINARY}
    blocks = {name: [f for f in features if f in cols] for name, cols in typed.items()}
    untyped = set(features) - {f for b in blocks.values() for f in b}
    if untyped:
        raise ValueError(f"features without a declared type: {sorted(untyped)}")
    return blocks


def _numeric_pipe(scale: bool) -> Pipeline:
    steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps)


def _nominal_pipe() -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])


def _binary_pipe() -> Pipeline:
    return Pipeline([("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True))])


def make_preprocessor(profile: str, features=None) -> ColumnTransformer:
    """Unfitted ColumnTransformer for one model family (see module docstring)."""
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}, got {profile!r}")
    b = feature_blocks(features)
    if profile == "gnb":
        transformers = [("num", _numeric_pipe(scale=False), b["numeric"])]
    else:
        transformers = [("num", _numeric_pipe(scale=profile == "scaled"), b["numeric"])]
        if b["nominal"]:
            transformers.append(("nom", _nominal_pipe(), b["nominal"]))
        if b["binary"]:
            transformers.append(("bin", _binary_pipe(), b["binary"]))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)


def make_concrete_scaler() -> ColumnTransformer:
    """Unfitted StandardScaler on the eight concrete inputs; all other columns are dropped."""
    return ColumnTransformer([("scale", StandardScaler(), list(C.CONCRETE_FEATURES))],
                             remainder="drop", verbose_feature_names_out=False)
