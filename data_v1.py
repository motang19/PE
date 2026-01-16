import duckdb
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------
# 1. Load small tables with pandas
# ---------------------------------------------------------------------
admissions = pd.read_csv("../admissions.csv.gz", compression="gzip", low_memory=False)
patients = pd.read_csv("../patients.csv.gz", compression="gzip", low_memory=False)

# Load outcome (CTPA) file safely
outcome = pd.read_csv("../FinalPElabels.csv", sep=None, engine="python", on_bad_lines="skip")
outcome.columns = outcome.columns.str.strip()

# Create binary label: 1 if Type_of_PE not blank, 0 if blank
outcome["label"] = np.where(
    outcome["Type_of_PE"].notna() & (outcome["Type_of_PE"].astype(str).str.strip() != ""), 1, 0
)

# Ensure datetime for scan time
outcome["charttime"] = pd.to_datetime(outcome["charttime"], errors="coerce")

# Keep only valid labels (0 or 1)
outcome = outcome.loc[outcome["label"].isin([0, 1])].copy()

# Pick the first valid CTPA per admission
first_ctpa = (
    outcome.sort_values(["subject_id", "hadm_id", "charttime"])
           .groupby(["subject_id", "hadm_id"], as_index=False)
           .first()
)

# Keep only needed columns and drop missing IDs
outcome_labels = (
    first_ctpa[["subject_id", "hadm_id", "label"]]
    .dropna(subset=["hadm_id", "label"])
    .copy()
)

# Cast for safe joining
outcome_labels["hadm_id"] = outcome_labels["hadm_id"].astype("int64")
outcome_labels["subject_id"] = outcome_labels["subject_id"].astype("int64")

print(f"✅ Using {len(outcome_labels):,} first-CTPA labels (0/1 only).")


# ---------------------------------------------------------------------
# 2. Define lab item IDs of interest
# ---------------------------------------------------------------------
cardiac_marker = {51003: "troponin_t", 50911: "ck_mb", 50963: "ntprobnp"}
chemistry = {
    50862: "albumin", 50930: "globulin", 50976: "total_protein",
    50868: "anion_gap", 50882: "bicarbonate", 50893: "calcium",
    50912: "creatinine", 50902: "chloride", 50931: "glucose",
    50971: "potassium", 50983: "sodium", 51006: "bun"
}
coagulation = {51196: "d_dimer", 51214: "fibrinogen", 51297: "thrombin", 51237: "inr", 51274: "pt", 51275: "ptt"}
blood_count = {
    51221: "hematocrit", 51222: "hemoglobin", 51248: "mch", 51249: "mchc", 51250: "mcv",
    51265: "platelet", 51279: "rbc", 51277: "rdw", 52159: "rdwsd", 51301: "wbc"
}
enzyme = {
    50861: "alt", 50863: "alp", 50878: "ast", 50867: "amylase",
    50885: "bilirubin_total", 50883: "bilirubin_direct", 50884: "bilirubin_indirect",
    50910: "ck_cpk", 50927: "ggt", 50954: "ld_ldh"
}
inflammation = {50889: "crp"}

all_lab_items = {**cardiac_marker, **chemistry, **coagulation, **blood_count, **enzyme, **inflammation}
target_itemids = list(all_lab_items.keys())


# ---------------------------------------------------------------------
# 3. Join everything in DuckDB
# ---------------------------------------------------------------------
print("🚀 Running full DuckDB pipeline...")

con = duckdb.connect(database=":memory:")
con.register("admissions", admissions)
con.register("patients", patients)
con.register("outcome", outcome_labels)

# Main query: include *all* labs in those admissions, no time filter
query = f"""
COPY (
    SELECT
        l.subject_id,
        l.hadm_id,
        l.itemid,
        l.valuenum,
        l.charttime,
        a.admittime,
        o.label,
        CASE l.itemid
            {''.join([f" WHEN {iid} THEN '{name}'" for iid, name in all_lab_items.items()])}
        END AS lab_name
    FROM read_csv_auto('../labevents.csv.gz', ignore_errors=True) AS l
    LEFT JOIN admissions AS a ON l.hadm_id = a.hadm_id
    LEFT JOIN outcome AS o ON l.hadm_id = o.hadm_id AND l.subject_id = o.subject_id
    WHERE l.itemid IN ({','.join(map(str, target_itemids))})
      AND l.valuenum IS NOT NULL
) TO 'labeled_lab_data_filtered.parquet' (FORMAT 'parquet');
"""

con.execute(query)
print("✅ Saved joined dataset to labeled_lab_data_filtered.parquet")


# ---------------------------------------------------------------------
# 4. Inspect or summarize quickly
# ---------------------------------------------------------------------
print("📊 Previewing results directly from DuckDB...")
summary = con.execute("""
SELECT itemid, COUNT(*) AS n, AVG(valuenum) AS mean_val
FROM 'labeled_lab_data_filtered.parquet'
GROUP BY itemid
ORDER BY n DESC
LIMIT 10;
""").fetch_df()
print(summary)

# ---------------------------------------------------------------------
# 5. Optional pandas sample + label summary
# ---------------------------------------------------------------------
print("📥 Loading small sample into pandas (first 100k rows)...")
lab_diag = con.execute("""
SELECT * FROM 'labeled_lab_data_filtered.parquet' LIMIT 100000
""").fetch_df()
lab_diag["lab_name"] = lab_diag["itemid"].map(all_lab_items)

lab_diag.to_csv("labeled_lab_data_filtered_sample.csv", index=False)
print(f"✅ Saved sample CSV ({len(lab_diag):,} rows) for inspection.")
print("\nLabel counts:")
print(lab_diag["label"].value_counts(dropna=False))

# Label summary
n_total = len(lab_diag)
n_pos = (lab_diag["label"] == 1).sum()
n_neg = (lab_diag["label"] == 0).sum()
n_nan = lab_diag["label"].isna().sum()

print(f"\nTotal rows: {n_total:,}")
print(f"✅ PE-positive (1): {n_pos:,}")
print(f"✅ PE-negative (0): {n_neg:,}")
print(f"⚠️ Unlabeled: {n_nan:,}")
print(f"📊 Percent labeled: {(1 - n_nan/n_total) * 100:.2f}%")
