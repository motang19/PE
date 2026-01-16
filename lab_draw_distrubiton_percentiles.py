import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
import os

sns.set(style="whitegrid")

# ============================================================
# Load data
# ============================================================
df = pd.read_csv("metric_per_lab_counts.csv")

print("📥 Loaded metric_per_lab_counts.csv")
print(df.head())

# Make output directory
os.makedirs("figures/lab_draw_histograms_with_percentiles", exist_ok=True)

# PDF to collect all figures
pdf = PdfPages("figures/lab_draw_histograms_with_percentiles/histograms_with_percentiles.pdf")


# ============================================================
# Function to compute percentiles for one lab
# ============================================================
def compute_percentiles(series):
    return {
        "p10": series.quantile(0.10),
        "p25": series.quantile(0.25),
        "p50": series.quantile(0.50),
        "p75": series.quantile(0.75),
        "p90": series.quantile(0.90),
    }


# ============================================================
# Create histogram with percentile lines
# ============================================================
for lab in sorted(df["lab_name"].unique()):
    lab_data = df[df["lab_name"] == lab]["n_times_taken"]

    # Compute percentiles
    perc = compute_percentiles(lab_data)

    plt.figure(figsize=(8, 5))
    sns.histplot(lab_data, bins=range(1, lab_data.max() + 2), kde=False, color="skyblue")

    # Draw percentile lines
    for label, value in perc.items():
        plt.axvline(x=value, color="red", linestyle="--", linewidth=1)
        plt.text(value, plt.ylim()[1] * 0.9, f"{label}: {value:.1f}",
                 rotation=90, verticalalignment="center", color="red", fontsize=8)

    plt.title(f"Distribution of Draw Counts: {lab}")
    plt.xlabel("Number of Times Taken in 24 Hours")
    plt.ylabel("Number of Patients")

    plt.tight_layout()

    # Save PNG
    png_path = f"figures/lab_draw_histograms_with_percentiles/{lab}_hist_percentiles.png"
    plt.savefig(png_path)

    # Add to PDF
    pdf.savefig()
    plt.close()

    print(f"✔ Saved histogram with percentiles for {lab}")

pdf.close()

print("\n🎉 All percentile histograms created!")
print("   → PNGs in: figures/lab_draw_histograms_with_percentiles/")
print("   → Combined PDF: figures/lab_draw_histograms_with_percentiles/histograms_with_percentiles.pdf")
