import duckdb
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------
# 1. Load small tables with pandas
# ---------------------------------------------------------------------
admissions = pd.read_csv("../admissions.csv.gz", compression="gzip", low_memory=False)
patients = pd.read_csv("../patients.csv.gz", compression="gzip", low_memory=False)

# Load outcome file safely (handles messy rows)
outcome = pd.read_csv("../FinalPElabels.csv", sep=None, engine="python", on_bad_lines="skip")
outcome.columns = outcome.columns.str.strip()
outcome['label'] = np.where(
    outcome['Type_of_PE'].notna() &
    (outcome['Type_of_PE'].astype(str).str.strip() != ''), 1, 0
)
outcome_labels = outcome[['subject_id', 'hadm_id', 'label']].drop_duplicates()

# ---------------------------------------------------------------------
# 2. Define all lab item IDs of interest
# ---------------------------------------------------------------------
cardiac_marker = {51003: 'troponin_t', 50911: 'ck_mb', 50963: 'ntprobnp'}
chemistry = {
    50862: 'albumin', 50930: 'globulin', 50976: 'total_protein',
    50868: 'anion_gap', 50882: 'bicarbonate', 50893: 'calcium',
    50912: 'creatinine', 50902: 'chloride', 50931: 'glucose',
    50971: 'potassium', 50983: 'sodium', 51006: 'bun'
}
coagulation = {51196: 'd_dimer', 51214: 'fibrinogen', 51297: 'thrombin', 51237: 'inr', 51274: 'pt', 51275: 'ptt'}
blood_count = {
    51221: 'hematocrit', 51222: 'hemoglobin', 51248: 'mch', 51249: 'mchc', 51250: 'mcv',
    51265: 'platelet', 51279: 'rbc', 51277: 'rdw', 52159: 'rdwsd', 51301: 'wbc'
}
enzyme = {
    50861: 'alt', 50863: 'alp', 50878: 'ast', 50867: 'amylase',
    50885: 'bilirubin_total', 50883: 'bilirubin_direct', 50884: 'bilirubin_indirect',
    50910: 'ck_cpk', 50927: 'ggt', 50954: 'ld_ldh'
}
inflammation = {50889: 'crp'}

all_lab_items = {**cardiac_marker, **chemistry, **coagulation, **blood_count, **enzyme, **inflammation}
target_itemids = list(all_lab_items.keys())
# Drop rows with missing hadm_id first
outcome_labels = outcome_labels.dropna(subset=['hadm_id']).copy()

# Convert to integer safely
outcome_labels['hadm_id'] = outcome_labels['hadm_id'].astype('int64')
outcome_labels['subject_id'] = outcome_labels['subject_id'].astype('int64')


# ---------------------------------------------------------------------
# 3. Query + join everything directly in DuckDB (no big DataFrames)
# ---------------------------------------------------------------------
print("🚀 Running full DuckDB pipeline...")

con = duckdb.connect(database=":memory:")

# Register small pandas tables as DuckDB views
con.register("admissions", admissions)
con.register("patients", patients)
con.register("outcome", outcome_labels)

# Main query: filter labevents + join with admissions & outcomes
query = f"""
COPY (
    SELECT
        l.subject_id,
        l.hadm_id,
        l.itemid,
        l.valuenum,
        l.charttime,
        a.admittime,
        o.label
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
# 4. Inspect or summarize without loading full file into memory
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

print("🧾 admissions dtypes:\n", admissions[['subject_id', 'hadm_id']].dtypes)
print("\n🧾 outcome_labels dtypes:\n", outcome_labels[['subject_id', 'hadm_id']].dtypes)


# ---------------------------------------------------------------------
# 5. If you really need pandas (only small subsets!)
# ---------------------------------------------------------------------
print("📥 Loading small sample into pandas (first 100k rows)...")
lab_diag = con.execute("""
SELECT * FROM 'labeled_lab_data_filtered.parquet' LIMIT 100000
""").fetch_df()
lab_diag["lab_name"] = lab_diag["itemid"].map(all_lab_items)

lab_diag.to_csv("labeled_lab_data_filtered_sample.csv", index=False)
print(f"✅ Saved sample CSV ({len(lab_diag):,} rows) for inspection.")
print(lab_diag['label'].value_counts())

# ---------------------------------------------------------------------
# 6. Label distribution summary
# ---------------------------------------------------------------------
print("\n🔍 Checking label distribution...")

# Count label categories
label_counts = lab_diag['label'].value_counts(dropna=False)

# Extract each type explicitly
n_pos = label_counts.get(1.0, 0) + label_counts.get(1, 0)
n_neg = label_counts.get(0.0, 0) + label_counts.get(0, 0)
n_nan = lab_diag['label'].isna().sum()
n_total = len(lab_diag)

# Print summary
print(f"Total rows in dataset: {n_total:,}")
print(f"✅ PE-positive (label=1): {n_pos:,}")
print(f"✅ PE-negative (label=0): {n_neg:,}")
print(f"⚠️ Unlabeled (label missing): {n_nan:,}")
print(f"📊 Percent labeled: {(1 - n_nan / n_total) * 100:.2f}%")

# Optional small summary DataFrame
summary_df = pd.DataFrame({
    "Label": ["1 (PE-positive)", "0 (PE-negative)", "NaN (unlabeled)"],
    "Count": [n_pos, n_neg, n_nan]
})
print("\nLabel summary:\n", summary_df)
