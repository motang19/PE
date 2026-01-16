import pandas as pd
import numpy as np
import duckdb

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score, confusion_matrix,
    precision_recall_fscore_support, f1_score, precision_score,
    recall_score, brier_score_loss
)

# KS test for selection bias
try:
    from scipy.stats import ks_2samp
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False
    print("⚠️ scipy not installed — skipping KS test.")


# ==========================================================
# 1. LOAD LABELED DATASET
# ==========================================================
print("📥 Loading labeled lab dataset...")

con = duckdb.connect()
df_labeled = con.execute("""
    SELECT *
    FROM 'labeled_lab_data_filtered.parquet'
    WHERE valuenum IS NOT NULL
      AND admittime IS NOT NULL
      AND charttime IS NOT NULL
      AND label IN (0,1)
""").fetch_df()

df_labeled["charttime"] = pd.to_datetime(df_labeled["charttime"])
df_labeled["admittime"] = pd.to_datetime(df_labeled["admittime"])

print(f"✅ Loaded {len(df_labeled):,} rows from LABELED cohort")


# ==========================================================
# 2. FEATURE BUILDER FOR LABELED COHORT
# ==========================================================
def build_features_labeled(df, hours):
    print(f"\n🧪 Building {hours}h features (labeled cohort)…")

    df_win = df[df["charttime"] <= df["admittime"] + pd.Timedelta(hours=hours)].copy()

    df["is_leak"] = df["charttime"] > df["admittime"] + pd.Timedelta(hours=hours)
    leak_count = df.groupby("hadm_id")["is_leak"].sum()
    print(f"⚠️ Leakage labs — mean: {leak_count.mean():.2f}, median: {leak_count.median()}")

    agg = df_win.groupby(["subject_id", "hadm_id", "lab_name"])["valuenum"].mean().reset_index()

    X = agg.pivot_table(
        index=["subject_id", "hadm_id"],
        columns="lab_name",
        values="valuenum"
    )

    labels = df.groupby(["subject_id", "hadm_id"])["label"].first()
    X["label"] = labels

    X = X.reset_index()
    X = X.dropna(subset=["label"])

    return X


# ==========================================================
# 3. TRAIN MODEL ON LABELED 24h FEATURES
# ==========================================================
def train_model_24h(df_features):
    print("\n===============================")
    print("📊 Training Logistic Regression (24h window)")
    print("===============================")

    features = [c for c in df_features.columns if c not in ["subject_id", "hadm_id", "label"]]

    splitter = GroupShuffleSplit(test_size=0.2, random_state=42)
    idx = np.arange(len(df_features))
    train_idx, test_idx = next(splitter.split(idx, groups=df_features["subject_id"]))

    X_train = df_features.iloc[train_idx][features]
    y_train = df_features.iloc[train_idx]["label"]

    X_test = df_features.iloc[test_idx][features]
    y_test = df_features.iloc[test_idx]["label"]

    pipe = Pipeline([
        ("preprocess", ColumnTransformer([
            ("num", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler())
            ]), features)
        ])),
        ("clf", LogisticRegression(max_iter=5000, class_weight="balanced"))
    ])

    pipe.fit(X_train, y_train)

    y_prob = pipe.predict_proba(X_test)[:, 1]
    y_pred = pipe.predict(X_test)

    print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.3f}")
    print(f"PR-AUC:  {average_precision_score(y_test, y_prob):.3f}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print("\n🔍 Confusion Matrix:"); print(cm)

    return pipe, features, y_test, y_prob


# Build features + train model
print("\n🏗 Generating 24h features for LABELED cohort…")
X_24h_labeled = build_features_labeled(df_labeled, hours=24)

model_24h, model_features, y_test_labeled, probs_labeled = train_model_24h(X_24h_labeled)


# ==========================================================
# 4. UNLABELED COHORT — MEMORY-SAFE FEATURE EXTRACTION
# ==========================================================
print("\n📥 Building 24h features for UNLABELED cohort (DuckDB)…")

# Reconnect fresh
con = duckdb.connect()

agg_unlabeled = con.execute("""
    WITH filtered AS (
        SELECT
            subject_id,
            hadm_id,
            lab_name,
            valuenum,
            CAST(charttime AS TIMESTAMP) AS charttime,
            CAST(admittime AS TIMESTAMP) AS admittime
        FROM 'all_labs_including_unlabeled.parquet'
        WHERE is_unlabeled = 1
          AND charttime IS NOT NULL
          AND admittime IS NOT NULL
          AND CAST(charttime AS TIMESTAMP) 
              <= CAST(admittime AS TIMESTAMP) + INTERVAL 24 HOUR
    ),
    aggregated AS (
        SELECT
            subject_id,
            hadm_id,
            lab_name,
            AVG(valuenum) AS mean_val
        FROM filtered
        GROUP BY subject_id, hadm_id, lab_name
    )
    SELECT * FROM aggregated
""").fetch_df()

print(f"✅ Aggregated unlabeled rows: {len(agg_unlabeled):,}")


# Pivot to wide format
print("\n🔧 Pivoting unlabeled 24h feature matrix…")

X_24h_unlabeled = agg_unlabeled.pivot_table(
    index=["subject_id", "hadm_id"],
    columns="lab_name",
    values="mean_val"
).reset_index()

print(f"✅ Wide unlabeled matrix shape: {X_24h_unlabeled.shape}")


# ==========================================================
# 5. ALIGN COLUMNS + RUN MODEL ON UNLABELED COHORT
# ==========================================================
print("\n🔄 Aligning unlabeled columns to model…")

for col in model_features:
    if col not in X_24h_unlabeled.columns:
        X_24h_unlabeled[col] = np.nan

X_unlabeled_for_pred = X_24h_unlabeled[model_features]

print("🤖 Running model on UNLABELED cohort…")
probs_unlabeled = model_24h.predict_proba(X_unlabeled_for_pred)[:, 1]

print("\n📊 Unlabeled prediction summary:")
print(pd.Series(probs_unlabeled).describe())


# ==========================================================
# 6. SELECTION BIAS ANALYSIS
# ==========================================================
print("\n=====================================================")
print("📉 SELECTION BIAS ANALYSIS")
print("=====================================================")

mean_labeled = probs_labeled.mean()
mean_unlabeled = probs_unlabeled.mean()

print(f"\n🔹 Mean risk (labeled test set):   {mean_labeled:.3f}")
print(f"🔹 Mean risk (unlabeled cohort): {mean_unlabeled:.3f}")
print(f"➡️  Mean Risk Gap: {mean_labeled - mean_unlabeled:.3f}")

print("\n🔹 Labeled quantiles:")
print(pd.Series(probs_labeled).quantile([0.1,0.25,0.5,0.75,0.9]))

print("\n🔹 Unlabeled quantiles:")
print(pd.Series(probs_unlabeled).quantile([0.1,0.25,0.5,0.75,0.9]))

# High-risk fraction
thr = 0.5
hl = (probs_labeled > thr).mean()
hu = (probs_unlabeled > thr).mean()

print(f"\n🔹 Fraction > {thr}:")
print(f"   Labeled:   {hl:.3f}")
print(f"   Unlabeled: {hu:.3f}")
if hu > 0:
    print(f"   High-Risk Ratio: {hl/hu:.2f}")

# KS test
if HAVE_SCIPY:
    ks, p = ks_2samp(probs_labeled, probs_unlabeled)
    print("\n🔹 KS test (distribution difference):")
    print(f"   KS statistic: {ks:.3f}")
    print(f"   p-value:      {p:.3e}")
else:
    print("\n⚠️ No SciPy → skipping KS test.")

print("\n✅ DONE — Selection bias analysis complete.")
