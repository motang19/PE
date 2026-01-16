import duckdb
import pandas as pd
import numpy as np

# ==========================================================
# Load CTPA Labels
# ==========================================================
outcome = pd.read_csv("../FinalPElabels.csv", sep=None, engine="python", on_bad_lines="skip")
outcome.columns = outcome.columns.str.strip()

# Binary PE label
outcome["label"] = np.where(
    outcome["Type_of_PE"].notna() & (outcome["Type_of_PE"].astype(str).str.strip() != ""),
    1, 0
)

# Convert time + pick first CTPA
outcome["charttime"] = pd.to_datetime(outcome["charttime"], errors="coerce")
first_ctpa = (
    outcome.sort_values(["subject_id", "hadm_id", "charttime"])
           .groupby(["subject_id", "hadm_id"], as_index=False)
           .first()
)

outcome_labels = first_ctpa[["subject_id", "hadm_id", "charttime", "label"]].copy()
outcome_labels.rename(columns={"charttime": "ctpa_time"}, inplace=True)

# Ensure integer keys
outcome_labels = outcome_labels.dropna(subset=["hadm_id"])
outcome_labels["subject_id"] = outcome_labels["subject_id"].astype("int64")
outcome_labels["hadm_id"] = outcome_labels["hadm_id"].astype("int64")

print("Loaded CTPA labels:", outcome_labels.shape)

# ==========================================================
# Feature Extraction Function
# ==========================================================
def extract_features_with_leakage(window_hours, con):

    print(f"\n⏳ Extracting features for window: {window_hours} hours")

    # Register labels
    con.register("outcome_labels", outcome_labels)

    # ------------ KEY FIXES ------------
    # MUST include subject_id, hadm_id
    # Cast times properly
    # Register outcome_labels BEFORE using it
    # -----------------------------------

    df = con.execute(f"""
        WITH base AS (
            SELECT
                subject_id,
                hadm_id,
                itemid,
                valuenum,
                CAST(charttime AS TIMESTAMP) AS charttime,
                CAST(admittime AS TIMESTAMP) AS admittime
            FROM read_parquet('labeled_lab_data_filtered.parquet')
            WHERE charttime IS NOT NULL AND admittime IS NOT NULL
        )
        SELECT
            b.subject_id,
            b.hadm_id,
            b.itemid,
            b.valuenum,
            b.charttime,
            b.admittime,
            -- Mark labs after first CTPA (leakage)
            CASE WHEN b.charttime > o.ctpa_time THEN 1 ELSE 0 END AS is_leakage
        FROM base b
        LEFT JOIN outcome_labels o
            ON b.subject_id = o.subject_id
           AND b.hadm_id   = o.hadm_id
        WHERE b.charttime <= b.admittime + INTERVAL '{window_hours} hours'
    """).fetch_df()

    if df.empty:
        raise ValueError("Returned df is empty — something is wrong with time filters")

    print("✔ Returned rows:", len(df))
    print("✔ Columns:", df.columns.tolist())
    print("✔ Leakage labs:", df.is_leakage.sum())

    # Pivot to wide-format features
    df_features = df.pivot_table(
        index=["subject_id", "hadm_id"],
        columns="itemid",
        values="valuenum",
        aggfunc="mean"
    ).reset_index()

    # Add the outcome PE label
    df_features = df_features.merge(
        outcome_labels[["subject_id", "hadm_id", "label"]],
        on=["subject_id", "hadm_id"],
        how="left"
    )

    return df_features


# ==========================================================
# RUN FOR 6 HOURS
# ==========================================================
con = duckdb.connect(database=":memory:")
for hours in range(6, 24, 6):
    df_features_6h = extract_features_with_leakage(hours, con)

