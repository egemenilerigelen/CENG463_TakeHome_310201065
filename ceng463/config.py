"""Shared configuration for the CENG 463 take-home project.

Everything that later stages must agree on lives here: paths, the global seed,
pinned raw-data sources, the fixed class order and the documented availability
time of each student column.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "outputs"
AUDIT_DIR = OUT_DIR / "audit"
SPLIT_DIR = OUT_DIR / "splits"

SEED = 463

# --------------------------------------------------------------------------
# Raw sources (official UCI Machine Learning Repository downloads).
# sha256 values were recorded on 2026-12-03 from the first download; the fetch
# script refuses to continue if the server later serves different bytes.
# --------------------------------------------------------------------------
SOURCES = {
    "student": {
        "uci_id": 697,
        "doi": "10.24432/C5MC89",
        "zip_url": "https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip",
        "zip_name": "uci697_student_dropout.zip",
        "zip_sha256": "e90e55fd65ec462ae283ebeb2cca409319e3460ed898d8754f62fb35cc83a65d",
        "member": "data.csv",
        "meta_url": "https://archive.ics.uci.edu/api/dataset?id=697",
        "meta_name": "uci697_metadata.json",
        "license": "CC BY 4.0",
    },
    "concrete": {
        "uci_id": 165,
        "doi": "10.24432/C5PK67",
        "zip_url": "https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip",
        "zip_name": "uci165_concrete.zip",
        "zip_sha256": "dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7",
        "member": "Concrete_Data.xls",
        "meta_url": "https://archive.ics.uci.edu/api/dataset?id=165",
        "meta_name": "uci165_metadata.json",
        "license": "CC BY 4.0",
    },
}

# --------------------------------------------------------------------------
# Student dataset
# --------------------------------------------------------------------------
TARGET = "Target"
CLASS_ORDER = ["Dropout", "Enrolled", "Graduate"]  # fixed label order for all stages

# Availability tiers relative to the prediction time (end of 1st semester).
# Evidence: UCI abstract/purpose ("known at the time of student enrollment ...
# academic performance at the end of the first and second semesters") and
# Realinho et al. (2022), Data 7(11):146, Table 1 (attribute classes).
TIER_ENROLLMENT = [
    # Table 1: demographic data
    "Marital status", "Nacionality", "Displaced", "Gender", "Age at enrollment", "International",
    # Table 1: socioeconomic data (family background, fixed at enrollment)
    "Mother's qualification", "Father's qualification", "Mother's occupation",
    "Father's occupation", "Educational special needs",
    # Table 1: academic data at enrollment
    "Application mode", "Application order", "Course", "Daytime/evening attendance",
    "Previous qualification",
    # Not in paper Table 1 but in UCI file; admission-stage grades (0-200 scale)
    "Previous qualification (grade)", "Admission grade",
]
TIER_SEM1 = [
    "Curricular units 1st sem (credited)", "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)", "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)", "Curricular units 1st sem (without evaluations)",
]
# Documented group exists, but the reference date of the value is not stated:
# - Debtor / Tuition fees up to date / Scholarship holder are financial *status*
#   flags taken from the academic management system; the paper lists them as
#   socioeconomic data but gives no snapshot date.
# - Unemployment / Inflation / GDP come from PORDATA, added at merge time; the
#   reference year is not stated (10 distinct triples -> likely cohort-year).
TIER_AMBIGUOUS = [
    "Debtor", "Tuition fees up to date", "Scholarship holder",
    "Unemployment rate", "Inflation rate", "GDP",
]
TIER_SEM2 = [
    "Curricular units 2nd sem (credited)", "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)", "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)", "Curricular units 2nd sem (without evaluations)",
]

FEATURES_MAIN = TIER_ENROLLMENT + TIER_SEM1          # main experiments
FEATURES_AMBIGUOUS = TIER_AMBIGUOUS                  # optional sensitivity add-on
FEATURES_LEAKAGE_ONLY = TIER_SEM2                    # controlled leakage demo only

NOMINAL = [
    "Marital status", "Application mode", "Course", "Previous qualification", "Nacionality",
    "Mother's qualification", "Father's qualification", "Mother's occupation", "Father's occupation",
]
BINARY = [
    "Daytime/evening attendance", "Displaced", "Educational special needs", "Debtor",
    "Tuition fees up to date", "Gender", "Scholarship holder", "International",
]
ORDINAL = ["Application order"]
NUMERIC = [
    "Previous qualification (grade)", "Admission grade", "Age at enrollment",
    *TIER_SEM1, *TIER_SEM2, "Unemployment rate", "Inflation rate", "GDP",
]

# --------------------------------------------------------------------------
# Concrete dataset
# --------------------------------------------------------------------------
CONCRETE_COLS = ["cement", "slag", "fly_ash", "water", "superplasticizer",
                 "coarse_agg", "fine_agg", "age_days", "strength_mpa"]
CONCRETE_COMPONENTS = CONCRETE_COLS[:7]
CONCRETE_TARGET = "strength_mpa"
CONCRETE_FEATURES = CONCRETE_COLS[:8]   # 7 components (kg/m^3) + age_days; the only Q3 model inputs
CONCRETE_MEMBERSHIP_COLS = ["row_id", "mix_group", "split_group", "split", "cv_fold"]
# Split unit for Q3: exact 7-component mix groups, merged when every component
# differs by <= this many kg/m^3 (re-rounded duplicate records of one mix;
# e.g. rows 832/989 share age 28 and strength 19.987909 MPa).
CONCRETE_NEAR_DUP_TOL = 1.0

# Split proportions shared by both datasets (train / validation / test)
SPLIT_FRACTIONS = (0.60, 0.20, 0.20)
N_FOLDS = 5
