
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error


# 1. Load Data

train = pd.read_csv("train.csv")   # from Kaggle competition
test = pd.read_csv("test.csv")     # optional, for final submission

TARGET = "SalePrice"
X = train.drop(columns=[TARGET, "Id"])
y = train[TARGET]

# Log-transform target (SalePrice is right-skewed, standard trick in this comp)
y_log = np.log1p(y)

X_train, X_val, y_train, y_val = train_test_split(
    X, y_log, test_size=0.2, random_state=42
)


# 2. Identify column types

num_cols = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X_train.select_dtypes(include=["object"]).columns.tolist()

print(f"Numeric cols: {len(num_cols)} | Categorical cols: {len(cat_cols)}")


# 3. Preprocessing pipeline
#    - Missing value handling
#    - Encoding
#    - Scaling

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, num_cols),
    ("cat", categorical_transformer, cat_cols)
])


# 4. Models to compare

models = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(),
    "Lasso": Lasso(max_iter=5000),
    "GradientBoosting": GradientBoostingRegressor(random_state=42)
}

results = {}

for name, model in models.items():
    pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_val)

    rmse = np.sqrt(mean_squared_error(y_val, preds))
    mae = mean_absolute_error(y_val, preds)
    r2 = r2_score(y_val, preds)

    results[name] = {"RMSE": rmse, "MAE": mae, "R2": r2}
    print(f"{name}: RMSE={rmse:.4f}, MAE={mae:.4f}, R2={r2:.4f}")

results_df = pd.DataFrame(results).T.sort_values("RMSE")
print("\nModel comparison:\n", results_df)

# 5. Hyperparameter tuning
#    (example: Ridge, Lasso, GradientBoosting)

param_grids = {
    "Ridge": {
        "model__alpha": [0.1, 1.0, 10.0, 50.0, 100.0]
    },
    "Lasso": {
        "model__alpha": [0.001, 0.01, 0.1, 1.0, 10.0]
    },
    "GradientBoosting": {
        "model__n_estimators": [100, 300, 500],
        "model__learning_rate": [0.01, 0.05, 0.1],
        "model__max_depth": [2, 3, 4]
    }
}

best_models = {}
kf = KFold(n_splits=5, shuffle=True, random_state=42)

for name, grid in param_grids.items():
    pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", models[name])
    ])
    search = GridSearchCV(
        pipe, grid, cv=kf,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1
    )
    search.fit(X_train, y_train)
    best_models[name] = search.best_estimator_
    print(f"\n{name} best params: {search.best_params_}")
    print(f"{name} best CV RMSE: {-search.best_score_:.4f}")


# 6. Pick best model on validation set

final_scores = {}
for name, model in best_models.items():
    preds = model.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, preds))
    final_scores[name] = rmse
    print(f"{name} tuned validation RMSE: {rmse:.4f}")

best_model_name = min(final_scores, key=final_scores.get)
best_model = best_models[best_model_name]
print(f"\nBest model: {best_model_name} (RMSE={final_scores[best_model_name]:.4f})")


# 7. Predict on test.csv for Kaggle submission (optional)

if "test" in dir():
    test_ids = test["Id"]
    X_test = test.drop(columns=["Id"])
    test_preds_log = best_model.predict(X_test)
    test_preds = np.expm1(test_preds_log)  # reverse log1p

    submission = pd.DataFrame({"Id": test_ids, "SalePrice": test_preds})
    submission.to_csv("submission.csv", index=False)
    print("\nsubmission.csv saved.") 