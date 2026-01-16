import duckdb
import pandas as pd
import numpy as np

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    confusion_matrix, precision_recall_fscore_support,
    f1_score, precision_score, recall_score, brier_score_loss
)

from xgboost import XGBClassifier

# ==========================================================
# 0. Lab mapping (itemid → readable feature name)
# ==========================================================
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
    51221: "hematocrit", 51222: "hemoglobin", 51248: "mch",
    51249: "mchc", 51250: "mcv", 51265: "platelet",
    51279: "rbc", 51277: "rdw", 52159: "rdwsd", 51301: "wbc"
}
enzyme = {
    50861: "alt", 50863: "alp", 50878: "ast", 50867: "amylase",
    50885: "bilirubin_total", 50883: "bilirubin_direct", 50884: "bilirubin_indirect",
    50910: "ck_cpk", 50927: "ggt", 50954: "ld_ldh"
}
inflammation = {50889: "crp"}

ALL_LAB_ITEMS = {
    **cardiac_marker,
    **chemistry,
    **coagulation,
    **blood_count,
    **enzyme,
    **inflammation,
}

# ==========================================================
# 1. Connect to DuckDB
# ==========================================================
con = duckdb.connect(database=":memory:")

print("📥 Inspecting labeled_lab_data_filtered.parquet...")
print(con.execute("""
    SELECT COUNT(*) AS n_rows,
           COUNT(DISTINCT hadm_id) AS n_adm,
           COUNT(DISTINCT subject_id) AS n_subj
    FROM 'labeled_lab_data_filtered.parquet'
""").fetch_df())


# ==========================================================
# 2. Feature builder for any time window
# ==========================================================
def build_features_for_window(hours: int) -> pd.DataFrame:
    print("\n" + "=" * 70)
    print(f"🧪 Building features for 0–{hours} hours after admission")
    print("=" * 70)

    query = f"""
    WITH win AS (
        SELECT
            subject_id,
            hadm_id,
            itemid,
            valuenum,
            CAST(charttime AS TIMESTAMP) AS chart_ts,
            CAST(admittime AS TIMESTAMP) AS adm_ts
        FROM 'labeled_lab_data_filtered.parquet'
        WHERE label IN (0,1)
          AND charttime IS NOT NULL
          AND admittime IS NOT NULL
          AND CAST(charttime AS TIMESTAMP) >= CAST(admittime AS TIMESTAMP)
          AND CAST(charttime AS TIMESTAMP) <= CAST(admittime AS TIMESTAMP) + INTERVAL '{hours} hours'
    )
    SELECT
        subject_id,
        hadm_id,
        itemid,
        AVG(valuenum) AS mean_val,
        MIN(valuenum) AS min_val,
        MAX(valuenum) AS max_val,
        COUNT(*) AS count_val
    FROM win
    GROUP BY subject_id, hadm_id, itemid
    """

    agg_df = con.execute(query).fetch_df()
    print(f"Rows after grouping: {len(agg_df):,}")

    if agg_df.empty:
        return pd.DataFrame()

    # Map readable names
    agg_df["lab_name"] = agg_df["itemid"].map(ALL_LAB_ITEMS)
    agg_df["lab_key"] = agg_df["lab_name"].fillna(agg_df["itemid"].astype(str))

    # Create pivot tables for each stat
    wide_parts = []
    for stat, suffix in [
        ("mean_val", "mean"),
        ("min_val", "min"),
        ("max_val", "max"),
        ("count_val", "count"),
    ]:
        pivot = agg_df.pivot_table(
            index=["subject_id", "hadm_id"],
            columns="lab_key",
            values=stat,
        )
        pivot.columns = [f"{c}__{suffix}" for c in pivot.columns]
        wide_parts.append(pivot)

    wide = pd.concat(wide_parts, axis=1)

    # Attach labels
    label_df = con.execute("""
        SELECT DISTINCT subject_id, hadm_id, label
        FROM 'labeled_lab_data_filtered.parquet'
        WHERE label IN (0,1)
    """).fetch_df()

    Xy = wide.reset_index().merge(label_df, on=["subject_id", "hadm_id"], how="inner")

    print(f"Admissions included: {len(Xy):,}")
    print(f"Feature count: {len(Xy.columns) - 3}")
    print("Label distribution:")
    print(Xy["label"].value_counts(normalize=True))

    return Xy


# ==========================================================
# 3. Train + evaluate XGBoost with all metrics (confusion matrix, etc.)
# ==========================================================
def train_xgb_for_window(Xy: pd.DataFrame, window_label: str):
    if Xy.empty:
        print(f"No data for {window_label}. Skipping.")
        return None

    feature_cols = [c for c in Xy.columns if c not in ["subject_id", "hadm_id", "label"]]

    # Grouped split
    splitter = GroupShuffleSplit(test_size=0.2, random_state=42)
    idx = np.arange(len(Xy))
    train_idx, test_idx = next(splitter.split(idx, groups=Xy["subject_id"]))

    X_train = Xy.iloc[train_idx][feature_cols].values
    y_train = Xy.iloc[train_idx]["label"].values
    X_test = Xy.iloc[test_idx][feature_cols].values
    y_test = Xy.iloc[test_idx]["label"].values

    print(f"\n📦 Training XGBoost model ({window_label})")
    print(f"Train: {len(train_idx)}, Test: {len(test_idx)}, PE rate={y_test.mean():.3f}")

    model = XGBClassifier(
        n_estimators=350,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="auc",
        n_jobs=-1,
        tree_method="hist",
    )

    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    # MAIN METRICS
    auc_roc = roc_auc_score(y_test, y_prob)
    auc_pr = average_precision_score(y_test, y_prob)

    print(f"ROC-AUC: {auc_roc:.3f}")
    print(f"PR-AUC:  {auc_pr:.3f}")

    # CONFUSION MATRIX
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print("\n🔍 Confusion Matrix:")
    print(cm)
    print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    # PER-CLASS METRICS
    prec, rec, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=[0, 1]
    )
    print("\n📊 Per-Class Metrics:")
    print(pd.DataFrame({
        "class": ["0 (no PE)", "1 (PE)"],
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "support": support
    }))

    # ADDITIONAL METRICS
    print("\n📈 Extra Metrics:")
    print(f"F1 (positive): {f1_score(y_test, y_pred):.3f}")
    print(f"Precision (positive): {precision_score(y_test, y_pred):.3f}")
    print(f"Recall (positive): {recall_score(y_test, y_pred):.3f}")
    print(f"Brier Score: {brier_score_loss(y_test, y_prob):.3f}")

    # PREDICTION BEHAVIOR
    print("\nPrediction distribution:")
    print(pd.Series(y_pred).value_counts(normalize=True))

    print("\nProbability summary:")
    print(pd.Series(y_prob).describe())

    return {
        "window": window_label,
        "auc_roc": auc_roc,
        "auc_pr": auc_pr
    }


# ==========================================================
# 4. Run for all windows
# ==========================================================
results = []

for H in [6, 12, 18, 24]:
    Xy_H = build_features_for_window(H)
    res = train_xgb_for_window(Xy_H, window_label=f"{H}h")
    if res:
        results.append(res)

print("\n====================== SUMMARY ======================")
for r in results:
    print(f"{r['window']}: AUC={r['auc_roc']:.3f}, PR-AUC={r['auc_pr']:.3f}")
