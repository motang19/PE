# import duckdb
# con = duckdb.connect(database=":memory:")

# hadm_summary = con.execute("""
# SELECT hadm_id,
#        COUNT(DISTINCT label) AS n_label_values,
#        MIN(label) AS min_label,
#        MAX(label) AS max_label
# FROM 'labeled_lab_data_filtered.parquet'
# GROUP BY hadm_id
# HAVING n_label_values > 1
# LIMIT 10;
# """).fetch_df()


# print(hadm_summary)


# import duckdb, pandas as pd

# con = duckdb.connect()
# lab_labeled = con.execute("""
# SELECT *
# FROM 'labeled_lab_data_filtered.parquet'
# WHERE label IN (0,1)
# """).fetch_df()

# print("Lab rows:", len(lab_labeled))
# print("Unique admissions:", lab_labeled['hadm_id'].nunique())
# print(lab_labeled['label'].value_counts())


# import duckdb
# import pandas as pd

# con = duckdb.connect(database=":memory:")

# query = """
# WITH lab AS (
#     SELECT 
#         label,
#         CAST(charttime AS TIMESTAMP) AS charttime,
#         CAST(admittime AS TIMESTAMP) AS admittime
#     FROM 'labeled_lab_data_filtered.parquet'
#     WHERE label IN (0,1)
#       AND charttime IS NOT NULL
#       AND admittime IS NOT NULL
# )
# SELECT 
#     label,
#     COUNT(*) FILTER (
#         WHERE charttime <= admittime + INTERVAL 6 HOUR
#     ) AS n_labs_6h,
#     COUNT(*) FILTER (
#         WHERE charttime <= admittime + INTERVAL 12 HOUR
#     ) AS n_labs_12h,
#     COUNT(*) FILTER (
#         WHERE charttime <= admittime + INTERVAL 18 HOUR
#     ) AS n_labs_18h
# FROM lab
# GROUP BY label
# ORDER BY label;
# """

# lab_window_counts = con.execute(query).fetch_df()
# print("\n🧾 Lab event counts by time window and label:\n")
# print(lab_window_counts)

# ================================================
# 📊 Temporal Lab Sensitivity Analysis (PE+ vs PE−)
# ================================================
import duckdb
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# 1. Load lab mapping dictionary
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

# ---------------------------------------------------------------------
# 2. Run DuckDB query (aggregate within 6h / 12h / 18h)
# ---------------------------------------------------------------------
con = duckdb.connect(database=":memory:")

query = """
WITH labs_cast AS (
    SELECT 
        itemid,
        label,
        CAST(charttime AS TIMESTAMP) AS charttime,
        CAST(admittime AS TIMESTAMP) AS admittime,
        valuenum
    FROM 'labeled_lab_data_filtered.parquet'
    WHERE label IN (0,1)
      AND charttime IS NOT NULL
      AND admittime IS NOT NULL
)
SELECT
    itemid,
    label,
    -- compute average values within each time window
    AVG(CASE WHEN charttime <= admittime + INTERVAL '6 hours' THEN valuenum END)  AS mean_6h,
    AVG(CASE WHEN charttime <= admittime + INTERVAL '12 hours' THEN valuenum END) AS mean_12h,
    AVG(CASE WHEN charttime <= admittime + INTERVAL '18 hours' THEN valuenum END) AS mean_18h,
    COUNT(*) AS n_total
FROM labs_cast
GROUP BY itemid, label
ORDER BY itemid, label;
"""

print("⏳ Running query...")
lab_time_avgs = con.execute(query).fetch_df()
print(f"✅ Retrieved {len(lab_time_avgs):,} aggregated lab × label rows.")

# ---------------------------------------------------------------------
# 3. Add readable lab names and compute PE+−PE− deltas
# ---------------------------------------------------------------------
lab_time_avgs["lab_name"] = lab_time_avgs["itemid"].map(all_lab_items)

# Pivot to compare side by side
avg_wide = lab_time_avgs.pivot(index="lab_name", columns="label",
                               values=["mean_6h","mean_12h","mean_18h"])
avg_wide.columns = [f"{m}_label{l}" for m,l in avg_wide.columns]
avg_wide = avg_wide.reset_index()

# Calculate PE+ − PE− deltas for each window
for t in ["6h","12h","18h"]:
    avg_wide[f"delta_{t}"] = avg_wide[f"mean_{t}_label1"] - avg_wide[f"mean_{t}_label0"]

# Sort by early (6h) difference magnitude
avg_wide = avg_wide.sort_values("delta_6h", ascending=False)

# Save summary
avg_wide.to_csv("lab_mean_trends_by_window.csv", index=False)
print("💾 Saved summary → lab_mean_trends_by_window.csv")

# ---------------------------------------------------------------------
# 4. Display top labs that differ earliest
# ---------------------------------------------------------------------
print("\n🔝 Top 10 labs higher in PE+ within first 6h:")
print(avg_wide[["lab_name","delta_6h","delta_12h","delta_18h"]].head(10))

# ---------------------------------------------------------------------
# 5. Optional: visualize Δ over time for top labs
# ---------------------------------------------------------------------
# ---- Replace the plotting block with this to show PE+ and PE− separately ----

# pick top labs by absolute early separation to avoid bias to only positive deltas
top_labs = (avg_wide.assign(abs_delta_6h=avg_wide["delta_6h"].abs())
                    .nlargest(5, "abs_delta_6h"))

plt.figure(figsize=(9,6))
for _, row in top_labs.iterrows():
    lab = row["lab_name"]
    # PE+ means
    y_pos = [row["mean_6h_label1"], row["mean_12h_label1"], row["mean_18h_label1"]]
    # PE− means
    y_neg = [row["mean_6h_label0"], row["mean_12h_label0"], row["mean_18h_label0"]]

    plt.plot([6,12,18], y_pos, marker='o', label=f"{lab} (PE+)")
    plt.plot([6,12,18], y_neg, marker='s', linestyle='--', label=f"{lab} (PE−)")

plt.title("Per-lab mean values over time: PE+ vs PE−")
plt.xlabel("Hours after admission")
plt.ylabel("Mean lab value")
plt.legend(ncol=2)
plt.grid(True, alpha=0.35)
plt.tight_layout()
plt.show()

