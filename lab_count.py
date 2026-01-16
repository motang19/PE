# # ====================================================
# # 📈 Lab Count Trends by Time Window (6h / 12h / 18h / 24h)
# # ====================================================
# import duckdb
# import pandas as pd
# import matplotlib.pyplot as plt

# # --------------------------------------------
# # 1. Connect & Query
# # --------------------------------------------
# con = duckdb.connect(database=":memory:")

# query = """
# WITH labs_cast AS (
#     SELECT 
#         itemid,
#         CAST(charttime AS TIMESTAMP) AS charttime,
#         CAST(admittime AS TIMESTAMP) AS admittime
#     FROM 'labeled_lab_data_filtered.parquet'
#     WHERE charttime IS NOT NULL
#       AND admittime IS NOT NULL
# )
# SELECT 
#     itemid,
#     COUNT(*) FILTER (WHERE charttime <= admittime + INTERVAL '6 hours')  AS count_6h,
#     COUNT(*) FILTER (WHERE charttime <= admittime + INTERVAL '12 hours') AS count_12h,
#     COUNT(*) FILTER (WHERE charttime <= admittime + INTERVAL '18 hours') AS count_18h,
#     COUNT(*) FILTER (WHERE charttime <= admittime + INTERVAL '24 hours') AS count_24h,
#     COUNT(*) AS total_count
# FROM labs_cast
# GROUP BY itemid
# ORDER BY total_count DESC;
# """

# print("⏳ Counting lab events by time window...")
# lab_counts = con.execute(query).fetch_df()
# print(f"✅ Retrieved {len(lab_counts):,} lab entries")

# # --------------------------------------------
# # 2. Map lab IDs → names
# # --------------------------------------------
# lab_name_map = {
#     51003: "troponin_t", 50911: "ck_mb", 50963: "ntprobnp",
#     50862: "albumin", 50930: "globulin", 50976: "total_protein",
#     50868: "anion_gap", 50882: "bicarbonate", 50893: "calcium",
#     50912: "creatinine", 50902: "chloride", 50931: "glucose",
#     50971: "potassium", 50983: "sodium", 51006: "bun",
#     51196: "d_dimer", 51214: "fibrinogen", 51297: "thrombin",
#     51237: "inr", 51274: "pt", 51275: "ptt",
#     51221: "hematocrit", 51222: "hemoglobin", 51248: "mch",
#     51249: "mchc", 51250: "mcv", 51265: "platelet",
#     51279: "rbc", 51277: "rdw", 52159: "rdwsd", 51301: "wbc",
#     50861: "alt", 50863: "alp", 50878: "ast", 50867: "amylase",
#     50885: "bilirubin_total", 50883: "bilirubin_direct",
#     50884: "bilirubin_indirect", 50910: "ck_cpk",
#     50927: "ggt", 50954: "ld_ldh", 50889: "crp"
# }
# lab_counts["lab_name"] = lab_counts["itemid"].map(lab_name_map)

# # --------------------------------------------
# # 3. Save + print top labs
# # --------------------------------------------
# lab_counts.to_csv("lab_counts_by_time_window.csv", index=False)
# print("💾 Saved → lab_counts_by_time_window.csv")

# print("\n🔝 Top 10 labs by total count:")
# print(lab_counts[["lab_name", "count_6h", "count_12h", "count_18h", "count_24h", "total_count"]].head(10))

# # --------------------------------------------
# # 4. Plot trends over time
# # --------------------------------------------
# plt.figure(figsize=(10, 6))

# # Only plot the top 10 most frequent labs
# top_labs = lab_counts.head(10)

# for _, row in top_labs.iterrows():
#     plt.plot(
#         [6, 12, 18, 24],
#         [row["count_6h"], row["count_12h"], row["count_18h"], row["count_24h"]],
#         marker="o",
#         label=row["lab_name"]
#     )

# plt.title("Cumulative Lab Counts Over Time (Top 10 Labs)")
# plt.xlabel("Hours since admission")
# plt.ylabel("Number of lab results")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ==========================================================
# 📈 Lab Count Trends Before & After Admission (±24h)
# ==========================================================
import duckdb
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------
# 1. Connect & Query Counts
# --------------------------------------------
con = duckdb.connect(database=":memory:")

query = """
WITH labs_cast AS (
    SELECT 
        itemid,
        CAST(charttime AS TIMESTAMP) AS charttime,
        CAST(admittime AS TIMESTAMP) AS admittime
    FROM 'labeled_lab_data_filtered.parquet'
    WHERE charttime IS NOT NULL
      AND admittime IS NOT NULL
)
SELECT 
    itemid,

    -- Pre-admission windows
    COUNT(*) FILTER (WHERE charttime BETWEEN admittime - INTERVAL '24 hours' AND admittime - INTERVAL '18 hours') AS count_m24_m18,
    COUNT(*) FILTER (WHERE charttime BETWEEN admittime - INTERVAL '18 hours' AND admittime - INTERVAL '12 hours') AS count_m18_m12,
    COUNT(*) FILTER (WHERE charttime BETWEEN admittime - INTERVAL '12 hours' AND admittime - INTERVAL '6 hours')  AS count_m12_m6,
    COUNT(*) FILTER (WHERE charttime BETWEEN admittime - INTERVAL '6 hours'  AND admittime)                     AS count_m6_0,

    -- Post-admission windows
    COUNT(*) FILTER (WHERE charttime BETWEEN admittime AND admittime + INTERVAL '6 hours')   AS count_0_6,
    COUNT(*) FILTER (WHERE charttime BETWEEN admittime + INTERVAL '6 hours'  AND admittime + INTERVAL '12 hours') AS count_6_12,
    COUNT(*) FILTER (WHERE charttime BETWEEN admittime + INTERVAL '12 hours' AND admittime + INTERVAL '18 hours') AS count_12_18,
    COUNT(*) FILTER (WHERE charttime BETWEEN admittime + INTERVAL '18 hours' AND admittime + INTERVAL '24 hours') AS count_18_24,

    COUNT(*) AS total_count
FROM labs_cast
GROUP BY itemid
ORDER BY total_count DESC;
"""

print("⏳ Counting labs for pre/post 6h windows...")
lab_counts = con.execute(query).fetch_df()
print(f"✅ Retrieved {len(lab_counts):,} lab items")

# --------------------------------------------
# 2. Map lab IDs → names
# --------------------------------------------
lab_name_map = {
    51003: "troponin_t", 50911: "ck_mb", 50963: "ntprobnp",
    50862: "albumin", 50930: "globulin", 50976: "total_protein",
    50868: "anion_gap", 50882: "bicarbonate", 50893: "calcium",
    50912: "creatinine", 50902: "chloride", 50931: "glucose",
    50971: "potassium", 50983: "sodium", 51006: "bun",
    51196: "d_dimer", 51214: "fibrinogen", 51297: "thrombin",
    51237: "inr", 51274: "pt", 51275: "ptt",
    51221: "hematocrit", 51222: "hemoglobin", 51248: "mch",
    51249: "mchc", 51250: "mcv", 51265: "platelet",
    51279: "rbc", 51277: "rdw", 52159: "rdwsd", 51301: "wbc",
    50861: "alt", 50863: "alp", 50878: "ast", 50867: "amylase",
    50885: "bilirubin_total", 50883: "bilirubin_direct",
    50884: "bilirubin_indirect", 50910: "ck_cpk",
    50927: "ggt", 50954: "ld_ldh", 50889: "crp"
}
lab_counts["lab_name"] = lab_counts["itemid"].map(lab_name_map)

# --------------------------------------------
# 3. Prepare data for plotting
# --------------------------------------------
lab_counts.to_csv("lab_counts_bidirectional_6h_windows.csv", index=False)
print("💾 Saved → lab_counts_bidirectional_6h_windows.csv")

# Define ordered windows (x-axis)
time_bins = [-24, -18, -12, -6, 0, 6, 12, 18, 24]
window_cols = [
    "count_m24_m18", "count_m18_m12", "count_m12_m6", "count_m6_0",
    "count_0_6", "count_6_12", "count_12_18", "count_18_24"
]

# --------------------------------------------
# 4. Plot results
# --------------------------------------------
plt.figure(figsize=(12, 6))
top_labs = lab_counts.head(10)

for _, row in top_labs.iterrows():
    counts = [row[col] for col in window_cols]
    plt.plot(time_bins[:-1], counts, marker="o", label=row["lab_name"])

plt.title("🧪 Lab Collection Frequency (±24h of Admission)")
plt.xlabel("Hours relative to admission")
plt.ylabel("Number of lab results per 6-hour window")
plt.axvline(0, color="red", linestyle="--", label="Admission time")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
