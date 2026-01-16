import duckdb
import pandas as pd

# ============================================================
# 0. CONFIG
# ============================================================
PARQUET_PATH = "labeled_lab_data_filtered.parquet"

print("🚀 Starting lab frequency analysis...")


# ============================================================
# 1. Build 0–24h Window Table (STREAMING FROM PARQUET)
# ============================================================

con = duckdb.connect(database=":memory:")

print("📥 Streaming parquet directly (no full load)...")

con.execute("""
    CREATE TABLE labs_24h AS
    WITH fixed AS (
        SELECT
            subject_id,
            hadm_id,
            itemid,
            lab_name,
            valuenum,
            CAST(admittime AS TIMESTAMP) AS adm,
            CAST(charttime AS TIMESTAMP) AS ct
        FROM read_parquet('labeled_lab_data_filtered.parquet')
    )
    SELECT
        *,
        DATE_DIFF('hour', adm, ct) AS hours_since_admit
    FROM fixed
    WHERE ct >= adm
      AND ct <= adm + INTERVAL '24 hours'
""")

n_rows = con.execute("SELECT COUNT(*) FROM labs_24h").fetchone()[0]
print(f"✅ labs_24h created. Total rows: {n_rows:,}\n")


# ============================================================
# 2. METRIC A — Total number of lab draws per patient
# ============================================================
print("📊 Computing total measurement counts per (subject_id, hadm_id)...")

total_counts = con.execute("""
    SELECT
        subject_id,
        hadm_id,
        COUNT(*) AS n_measurements
    FROM labs_24h
    GROUP BY subject_id, hadm_id
    ORDER BY n_measurements DESC
""").fetch_df()


# ============================================================
# 3. METRIC B — Per-lab measurement count per patient
# ============================================================
print("📊 Computing per-lab measurement counts per patient...")

per_lab_counts = con.execute("""
    SELECT
        subject_id,
        hadm_id,
        lab_name,
        COUNT(*) AS n_times_taken
    FROM labs_24h
    GROUP BY subject_id, hadm_id, lab_name
    ORDER BY lab_name, n_times_taken DESC
""").fetch_df()


# ============================================================
# 4. METRIC C — Percentage of patients with exactly ONE draw per lab
# ============================================================
print("📊 Computing percentage of patients with exactly one draw per lab...")

pct_single = con.execute("""
    SELECT
        lab_name,
        AVG(CASE WHEN n_times_taken = 1 THEN 1 ELSE 0 END) AS pct_single_draw
    FROM (
        SELECT 
            subject_id,
            hadm_id,
            lab_name,
            COUNT(*) AS n_times_taken
        FROM labs_24h
        GROUP BY subject_id, hadm_id, lab_name
    )
    GROUP BY lab_name
    ORDER BY pct_single_draw DESC
""").fetch_df()


# ============================================================
# 5. METRIC D — Hour of day distribution
# ============================================================
print("📊 Computing hour-of-day distribution for all labs...")

hourly_dist = con.execute("""
    SELECT
        lab_name,
        EXTRACT(hour FROM ct) AS hour_of_day,
        COUNT(*) AS n
    FROM labs_24h
    GROUP BY lab_name, hour_of_day
    ORDER BY lab_name, hour_of_day
""").fetch_df()


# ============================================================
# 6. METRIC E — Hours since admission distribution
# ============================================================
print("📊 Computing hours-since-admission histogram...")

hours_since_admit_dist = con.execute("""
    SELECT
        lab_name,
        hours_since_admit,
        COUNT(*) AS n
    FROM labs_24h
    GROUP BY lab_name, hours_since_admit
    ORDER BY lab_name, hours_since_admit
""").fetch_df()


# ============================================================
# 7. METRIC F — Sequence duration per lab (per patient)
# ============================================================
print("📊 Computing sequence duration per lab type...")

sequence_stats = con.execute("""
    SELECT
        subject_id,
        hadm_id,
        lab_name,
        COUNT(*) AS measurement_count,
        MIN(ct) AS first_time,
        MAX(ct) AS last_time,
        (MAX(ct) - MIN(ct)) AS duration
    FROM labs_24h
    GROUP BY subject_id, hadm_id, lab_name
    ORDER BY lab_name
""").fetch_df()


# ============================================================
# 8. METRIC G — Summary table per lab (median counts, median duration)
# ============================================================
print("📊 Building per-lab summary statistics...")

lab_summary = con.execute("""
    WITH freq AS (
        SELECT
            subject_id,
            hadm_id,
            lab_name,
            COUNT(*) AS n_times
        FROM labs_24h
        GROUP BY subject_id, hadm_id, lab_name
    ),
    dur AS (
        SELECT
            subject_id,
            hadm_id,
            lab_name,
            (MAX(ct) - MIN(ct)) AS duration
        FROM labs_24h
        GROUP BY subject_id, hadm_id, lab_name
    )
    SELECT
        f.lab_name,
        MEDIAN(f.n_times) AS median_times_per_patient,
        AVG(f.n_times) AS mean_times_per_patient,
        MEDIAN(d.duration) AS median_duration,
        COUNT(*) AS n_patients_with_lab
    FROM freq f
    LEFT JOIN dur d
        ON f.subject_id = d.subject_id
       AND f.hadm_id = d.hadm_id
       AND f.lab_name = d.lab_name
    GROUP BY f.lab_name
    ORDER BY median_times_per_patient DESC
""").fetch_df()


# ============================================================
# 9. SAVE OUTPUTS
# ============================================================
print("💾 Saving output CSVs...")

total_counts.to_csv("metric_total_counts.csv", index=False)
per_lab_counts.to_csv("metric_per_lab_counts.csv", index=False)
pct_single.to_csv("metric_pct_single_draw.csv", index=False)
hourly_dist.to_csv("metric_hourly_distribution.csv", index=False)
hours_since_admit_dist.to_csv("metric_hours_since_admit_distribution.csv", index=False)
sequence_stats.to_csv("metric_sequence_stats.csv", index=False)
lab_summary.to_csv("metric_lab_summary.csv", index=False)

print("🎉 All metrics computed and saved!")
print("""
Saved files:
- metric_total_counts.csv
- metric_per_lab_counts.csv
- metric_pct_single_draw.csv
- metric_hourly_distribution.csv
- metric_hours_since_admit_distribution.csv
- metric_sequence_stats.csv
- metric_lab_summary.csv
""")
