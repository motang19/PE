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


print("📥 Loading labeled lab dataset...")

con = duckdb.connect()
df = con.execute("""
    SELECT *
    FROM 'labeled_lab_data_filtered.parquet'
    WHERE valuenum IS NOT NULL
      AND admittime IS NOT NULL
      AND charttime IS NOT NULL
      AND label IN (0,1)
""").fetch_df()

df["charttime"] = pd.to_datetime(df["charttime"])
df["admittime"] = pd.to_datetime(df["admittime"])

print(f"Loaded {len(df):,} rows of lab data")



# ==========================================================
# 1. FEATURE BUILDER
# ==========================================================
def build_features(df, hours):
    print(f"\n========================================================")
    print(f"🧪 Extracting labs in first {hours} hours after admission")
    print(f"========================================================")

    # window filter
    df_win = df[df["charttime"] <= df["admittime"] + pd.Timedelta(hours=hours)].copy()

    # leakage (labs after window)
    df["is_leak"] = df["charttime"] > df["admittime"] + pd.Timedelta(hours=hours)
    leak_count = df.groupby("hadm_id")["is_leak"].sum()
    print(f"⚠️ Leakage labs — mean: {leak_count.mean():.2f}, median: {leak_count.median()}")

    # aggregate
    agg = df_win.groupby(["subject_id", "hadm_id", "lab_name"])["valuenum"].mean().reset_index()

    # pivot wide
    X = agg.pivot_table(index=["subject_id", "hadm_id"], columns="lab_name", values="valuenum")

    # attach label
    labels = df.groupby(["subject_id", "hadm_id"])["label"].first()
    X["label"] = labels

    # cleanup
    X = X.reset_index()
    X = X.dropna(subset=["label"])

    return X



# ==========================================================
# 2. MODEL TRAINING + EXTENDED METRICS
# ==========================================================
def train_model(df, hours):
    print(f"\n===============================")
    print(f"📊 Training model for 0–{hours}h window")
    print(f"===============================")

    features = [c for c in df.columns if c not in ["subject_id", "hadm_id", "label"]]

    # grouped split
    splitter = GroupShuffleSplit(test_size=0.2, random_state=42)
    idx = np.arange(len(df))
    train_idx, test_idx = next(splitter.split(idx, groups=df["subject_id"]))

    X_train = df.iloc[train_idx][features]
    y_train = df.iloc[train_idx]["label"]

    X_test = df.iloc[test_idx][features]
    y_test = df.iloc[test_idx]["label"]

    # pipeline
    pipe = Pipeline([
        ("preprocess", ColumnTransformer([
            ("num", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler())
            ]), features)
        ])),
        ("clf", LogisticRegression(max_iter=5000, class_weight="balanced"))
    ])

    # train
    pipe.fit(X_train, y_train)

    # predict probabilities
    y_prob = pipe.predict_proba(X_test)[:, 1]
    y_pred = pipe.predict(X_test)

    auc_roc = roc_auc_score(y_test, y_prob)
    auc_pr = average_precision_score(y_test, y_prob)

    print(f"ROC-AUC: {auc_roc:.3f}")
    print(f"PR-AUC:  {auc_pr:.3f}")


    # -------------------------------------------------------
    # 🔍 CONFUSION MATRIX + PER-CLASS METRICS
    # -------------------------------------------------------
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print("\n🔍 Confusion Matrix:")
    print(cm)
    print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    # per-class precision/recall/F1
    prec, rec, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=[0,1]
    )

    print("\n📊 Per-Class Metrics:")
    print(pd.DataFrame({
        "class": ["0 (no PE)", "1 (PE)"],
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "support": support
    }))

    # detect cheating (model predicts mostly 0)
    pred_dist = pd.Series(y_pred).value_counts(normalize=True)
    print("\nPrediction distribution:")
    print(pred_dist)

    if pred_dist.get(1, 0) < 0.05:
        print("⚠️ WARNING: Model predicts <5% positives → may be cheating.")


    # -------------------------------------------------------
    # 🔧 MORE METRICS
    # -------------------------------------------------------
    print("\n📈 Additional Metrics:")
    print(f"F1-score (positive class): {f1_score(y_test, y_pred):.3f}")
    print(f"Precision (positive class): {precision_score(y_test, y_pred):.3f}")
    print(f"Recall (positive class): {recall_score(y_test, y_pred):.3f}")
    print(f"Brier Score: {brier_score_loss(y_test, y_prob):.3f}")

    print("\nProbability summary:")
    print(pd.Series(y_prob).describe())


    # -------------------------------------------------------
    # 🔥 FEATURE IMPORTANCE
    # -------------------------------------------------------
    clf = pipe.named_steps["clf"]
    coefs = clf.coef_[0]

    feature_importance = pd.DataFrame({
        "feature": features,
        "coef": coefs,
        "abs_coef": np.abs(coefs)
    }).sort_values("abs_coef", ascending=False)

    print("\n🔥 Top 15 Predictors (by |coef|):")
    print(feature_importance.head(15))

    print("\n🔎 Top positive predictors (higher PE risk):")
    print(feature_importance.sort_values("coef", ascending=False).head(10))

    print("\n🔎 Top negative predictors (associated with no PE):")
    print(feature_importance.sort_values("coef", ascending=True).head(10))

    return auc_roc, auc_pr, feature_importance



# ==========================================================
# 3. RUN FOR WINDOWS
# ==========================================================
for H in [6, 12, 18, 24]:
    X = build_features(df, H)
    auc_roc, auc_pr, fi = train_model(X, H)
    fi.to_csv(f"feature_importance_{H}h.csv", index=False)
