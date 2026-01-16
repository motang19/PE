import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set(style="whitegrid")

# ============================================================
# Load CSVs
# ============================================================
# ============================================================
# Load CSVs
# ============================================================
total = pd.read_csv("metric_total_counts.csv")
perlab = pd.read_csv("metric_per_lab_counts.csv")
pct_single = pd.read_csv("metric_pct_single_draw.csv")
hourly = pd.read_csv("metric_hourly_distribution.csv")
hours_since = pd.read_csv("metric_hours_since_admit_distribution.csv")
duration = pd.read_csv("metric_sequence_stats.csv")
summary = pd.read_csv("metric_lab_summary.csv")

# --- Fix duration parsing ---
duration["first_time"] = pd.to_datetime(duration["first_time"], errors="coerce")
duration["last_time"] = pd.to_datetime(duration["last_time"], errors="coerce")
duration["duration"] = pd.to_timedelta(duration["duration"], errors="coerce")


os.makedirs("figures", exist_ok=True)

print("📊 Loaded all metric CSVs, generating plots...")


# ============================================================
# 1️⃣ Total lab draws per patient (histogram)
# ============================================================
plt.figure(figsize=(8, 5))
sns.histplot(total["n_measurements"], bins=40, kde=True)
plt.title("Total Lab Measurements per Patient (0–24h)")
plt.xlabel("# of Lab Measurements")
plt.ylabel("Patient Count")
plt.tight_layout()
plt.savefig("figures/total_measurements_hist.png")
plt.close()


# ============================================================
# 2️⃣ Per-lab frequency distribution
# ============================================================
plt.figure(figsize=(8, 5))
sns.histplot(perlab["n_times_taken"], bins=20, kde=True)
plt.title("Frequency of Repeated Lab Draws")
plt.xlabel("Times Same Lab Taken in 24h")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("figures/per_lab_frequency_hist.png")
plt.close()


# ============================================================
# 3️⃣ Percentage of patients with exactly one draw per lab
# ============================================================
plt.figure(figsize=(10, 6))
sns.barplot(
    data=pct_single.sort_values("pct_single_draw", ascending=False),
    y="lab_name",
    x="pct_single_draw",
    palette="viridis",
    hue="lab_name",
    legend=False        # <- fixes seaborn deprecation warning
)
plt.xlabel("Percent of Patients with Exactly 1 Draw")
plt.ylabel("Lab Name")
plt.title("Single-Draw Percentage per Lab")
plt.tight_layout()
plt.savefig("figures/single_draw_percentage.png")
plt.close()


# ============================================================
# 4️⃣ Hour-of-day heatmap
# ============================================================
hourly_pivot = hourly.pivot(index="lab_name", columns="hour_of_day", values="n").fillna(0)

plt.figure(figsize=(14, 6))
sns.heatmap(hourly_pivot, cmap="mako", cbar_kws={"label": "Number of Draws"})
plt.title("Lab Draw Distribution by Hour of Day")
plt.xlabel("Hour")
plt.ylabel("Lab Name")
plt.tight_layout()
plt.savefig("figures/hour_of_day_heatmap.png")
plt.close()


# ============================================================
# 5️⃣ Hours-since-admission distribution (lineplot)
# ============================================================
plt.figure(figsize=(10, 6))
sns.lineplot(data=hours_since, x="hours_since_admit", y="n", hue="lab_name", legend=False)
plt.title("Lab Draw Timing Relative to Admission")
plt.xlabel("Hours Since Admission (0–24)")
plt.ylabel("# Draws")
plt.tight_layout()
plt.savefig("figures/hours_since_admission_line.png")
plt.close()


# ============================================================
# 6️⃣ Sequence duration histogram
# ============================================================
# Convert DuckDB duration → minutes safely
duration_minutes = duration["duration"].dt.total_seconds() / 60

plt.figure(figsize=(8, 5))
sns.histplot(duration_minutes, bins=40)
plt.title("Distribution of Lab Sequence Durations")
plt.xlabel("Duration (minutes)")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("figures/sequence_duration_hist.png")
plt.close()


# ============================================================
# 7️⃣ Median number of draws per lab
# ============================================================
plt.figure(figsize=(10, 6))
sns.barplot(
    data=summary.sort_values("median_times_per_patient", ascending=False),
    y="lab_name",
    x="median_times_per_patient",
    palette="crest",
    hue="lab_name",
    legend=False        # avoids seaborn warning
)
plt.title("Median # of Draws Per Lab Per Patient")
plt.xlabel("Median # of Draws")
plt.ylabel("Lab Name")
plt.tight_layout()
plt.savefig("figures/median_draws_per_lab.png")
plt.close()


print("\n🎉 All plots generated and saved to /figures/")
print("""
Created files:
  - total_measurements_hist.png
  - per_lab_frequency_hist.png
  - single_draw_percentage.png
  - hour_of_day_heatmap.png
  - hours_since_admission_line.png
  - sequence_duration_hist.png
  - median_draws_per_lab.png
""")
