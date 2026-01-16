# ===============================================================
# CREATE DATASET WITH ALL PATIENTS (LABS + LABELS + UNLABELED)
# ===============================================================
import duckdb
import pandas as pd
import numpy as np

print("📦 Loading tables...")

# -------------------------
# 1. Load raw input CSV files
# -------------------------
admissions = pd.read_csv("../admissions.csv.gz", compression="gzip", low_memory=False)
patients = pd.read_csv("../patients.csv.gz", compression="gzip", low_memory=False)

# Load Final PE labels
outcome = pd.read_csv("../FinalPElabels.csv", sep=None, engine="python", on_bad_lines="skip")
outcome.columns = outcome.columns.str.strip()

# Create binary label: 1 = PE present, 0 = no PE, NULL = unlabeled
outcome["label"] = np.where(
    outcome["Type_of_PE"].notna() & (outcome["Type_of_PE"].astype(str).str.strip() != ""),
    1,
    0
)

# Convert charttime
outcome["charttime"] = pd.to_datetime(outcome["charttime"], errors="coerce")

# Keep valid entries only
outcome = outcome.loc[outcome["label"].isin([0, 1])].copy()

# Keep only FIRST CTPA per admission
first_ctpa = (
    outcome.sort_values(["subject_id", "hadm_id", "charttime"])
           .groupby(["subject_id", "hadm_id"], as_index=False)
           .first()
)

outcome_labels = (
    first_ctpa[["subject_id", "hadm_id", "label"]]
    .dropna(subset=["hadm_id"])
    .copy()
)

outcome_labels["hadm_id"] = outcome_labels["hadm_id"].astype("int64")
outcome_labels["subject_id"] = outcome_labels["subject_id"].astype("int64")

print(f"✅ Loaded {len(outcome_labels):,} labeled admissions (CTPA).")


# -------------------------
# 2. Define lab item IDs
# -------------------------
cardiac_marker = {51003: "troponin_t", 50911: "ck_mb", 50963: "ntprobnp"}

chemistry = {
    50862: "albumin", 50930: "globulin", 50976: "total_protein",
    50868: "anion_gap", 50882: "bicarbonate", 50893: "calcium",
    50912: "creatinine", 50902: "chloride", 50931: "glucose",
    50971: "potassium", 50983: "sodium", 51006: "bun"
}

coagulation = {51196: "d_dimer", 51214: "fibrinogen", 51297: "thrombin",
               51237: "inr", 51274: "pt", 51275: "ptt"}

blood_count = {
    51221: "hematocrit", 51222: "hemoglobin", 51248: "mch", 51249: "mchc",
    51250: "mcv", 51265: "platelet", 51279: "rbc", 51277: "rdw",
    52159: "rdwsd", 51301: "wbc"
}

enzyme = {
    50861: "alt", 50863: "alp", 50878: "ast", 50867: "amylase",
    50885: "bilirubin_total", 50883: "bilirubin_direct",
    50884: "bilirubin_indirect", 50910: "ck_cpk",
    50927: "ggt", 50954: "ld_ldh"
}

inflammation = {50889: "crp"}

all_lab_items = {
    **cardiac_marker, **chemistry, **coagulation, **blood_count,
    **enzyme, **inflammation
}

target_itemids = list(all_lab_items.keys())


# -------------------------
# 3. Run DuckDB join (includes UNLABELED patients)
# -------------------------
print("🚀 Running DuckDB to build full cohort...")

con = duckdb.connect(database=":memory:")
con.register("admissions", admissions)
con.register("patients", patients)
con.register("outcome", outcome_labels)

query_full = f"""
COPY (
    SELECT
        l.subject_id,
        l.hadm_id,
        l.itemid,
        l.valuenum,
        l.charttime,
        a.admittime,

        o.label,  -- NULL if unlabeled

        CASE l.itemid
            {''.join([f" WHEN {iid} THEN '{name}'" for iid, name in all_lab_items.items()])}
        END AS lab_name,

        CASE WHEN o.label IS NULL THEN 1 ELSE 0 END AS is_unlabeled

    FROM read_csv_auto('../labevents.csv.gz', ignore_errors=True) AS l

    LEFT JOIN admissions AS a
        ON l.hadm_id = a.hadm_id

    LEFT JOIN outcome AS o
        ON l.hadm_id = o.hadm_id
       AND l.subject_id = o.subject_id

    WHERE l.itemid IN ({','.join(map(str, target_itemids))})
      AND l.valuenum IS NOT NULL
)
TO 'all_labs_including_unlabeled.parquet' (FORMAT PARQUET);
"""

con.execute(query_full)

print("🎉 DONE! Saved all_labs_including_unlabeled.parquet.")
