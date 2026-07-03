
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from xgboost import XGBClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    average_precision_score
)
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline


# 1. Load Data

df = pd.read_csv("creditcard.csv")   # Time, V1-V28 (PCA features), Amount, Class

print(f"Shape: {df.shape}")
print(f"Fraud ratio: {df['Class'].mean()*100:.4f}%")
print(df["Class"].value_counts())


# 2. Preprocessing
#    - Scale 'Amount' and 'Time' (V1-V28 already PCA-scaled)

scaler = StandardScaler()
df["Amount_scaled"] = scaler.fit_transform(df[["Amount"]])
df["Time_scaled"] = scaler.fit_transform(df[["Time"]])
df = df.drop(columns=["Amount", "Time"])

X = df.drop(columns=["Class"])
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print(f"\nTrain fraud count: {y_train.sum()} / {len(y_train)}")
print(f"Test fraud count: {y_test.sum()} / {len(y_test)}")


# 3. Models to compare

models = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(
        eval_metric="logloss", random_state=42, n_jobs=-1,
        scale_pos_weight=1  # overridden per-resampling below
    )
}


# 4. Resampling strategies to compare
#    - none: baseline, no resampling
#    - smote: oversample fraud to 50% of majority
#    - under: undersample legit to 50% ratio

def build_pipeline(model_name, resample_method):
    model = models[model_name]
    steps = []
    if resample_method == "smote":
        steps.append(("resample", SMOTE(sampling_strategy=0.5, random_state=42)))
    elif resample_method == "under":
        steps.append(("resample", RandomUnderSampler(sampling_strategy=0.5, random_state=42)))
    steps.append(("model", model))
    return ImbPipeline(steps=steps)

results = []

for model_name in models:
    for resample_method in ["none", "smote", "under"]:
        pipe = build_pipeline(model_name, resample_method)
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        preds = pipe.predict(X_test)

        roc_auc = roc_auc_score(y_test, proba)
        pr_auc = average_precision_score(y_test, proba)
        cm = confusion_matrix(y_test, preds)
        recall_fraud = cm[1, 1] / (cm[1, 0] + cm[1, 1])  # TP / (TP+FN)

        results.append({
            "Model": model_name,
            "Resampling": resample_method,
            "ROC_AUC": roc_auc,
            "PR_AUC": pr_auc,
            "Fraud_Recall": recall_fraud
        })
        print(f"{model_name} | {resample_method}: ROC-AUC={roc_auc:.4f}, "
              f"PR-AUC={pr_auc:.4f}, Fraud Recall={recall_fraud:.4f}")

results_df = pd.DataFrame(results).sort_values("PR_AUC", ascending=False)
print("\n=== Model Comparison (sorted by PR-AUC) ===")
print(results_df.to_string(index=False))


# 5. Isolation Forest (unsupervised anomaly detection baseline)

iso_forest = IsolationForest(
    n_estimators=200,
    contamination=y_train.mean(),
    random_state=42,
    n_jobs=-1
)
iso_forest.fit(X_train)
iso_preds_raw = iso_forest.predict(X_test)
iso_preds = np.where(iso_preds_raw == -1, 1, 0)

print("\n--- Isolation Forest (unsupervised) ---")
print(classification_report(y_test, iso_preds, digits=4))


# 6. Hyperparameter tuning on best combo (edit based on results_df above)
#    Example: tuning XGBoost + SMOTE

best_pipe = build_pipeline("XGBoost", "smote")

param_grid = {
    "resample__sampling_strategy": [0.3, 0.5, 0.7, 1.0],
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [3, 5, 7],
    "model__learning_rate": [0.01, 0.05, 0.1]
}

grid_search = GridSearchCV(
    best_pipe, param_grid,
    scoring="average_precision",  # PR-AUC is the right metric for imbalanced data
    cv=3, n_jobs=-1
)
grid_search.fit(X_train, y_train)

print(f"\nBest params: {grid_search.best_params_}")
print(f"Best CV PR-AUC: {grid_search.best_score_:.4f}")

final_model = grid_search.best_estimator_
final_preds = final_model.predict(X_test)
final_proba = final_model.predict_proba(X_test)[:, 1]

print("\n--- Final Tuned Model ---")
print(classification_report(y_test, final_preds, digits=4))
print(f"ROC-AUC: {roc_auc_score(y_test, final_proba):.4f}")
print(f"PR-AUC: {average_precision_score(y_test, final_proba):.4f}")
print(f"\nConfusion Matrix:\n{confusion_matrix(y_test, final_preds)}")