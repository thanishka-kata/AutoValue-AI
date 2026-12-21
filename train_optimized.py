
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import json

from pathlib import Path

from features import engineer_features

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    KFold
)

from sklearn.compose import (
    ColumnTransformer,
    TransformedTargetRegressor
)

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)

from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "cleaned_car_data.csv"

MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

print("=" * 60)
print("AUTOVALUE AI - OPTIMIZED MODEL TRAINING")
print("=" * 60)

# 1. Load dataset
df = pd.read_csv(DATA_PATH)

# 2. Feature engineering
df = engineer_features(df)

print("\nTotal records:", len(df))
print("Unique model families:", df["car_model"].nunique())

# 3. Feature selection
numerical_features = [
    "year",
    "km_driven",
    "car_age",
    "annual_km"
]

categorical_features = [
    "brand",
    "car_model",
    "fuel",
    "seller_type",
    "transmission",
    "owner"
]

features = numerical_features + categorical_features

X = df[features]
y = df["selling_price"]

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# 5. Preprocessing
def create_preprocessor():

    return ColumnTransformer([
        (
            "numerical",
            StandardScaler(),
            numerical_features
        ),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=3,
                sparse_output=False
            ),
            categorical_features
        )
    ])


# 6. Models and hyperparameters
model_configs = {

    "Linear Regression": (
        LinearRegression(),
        {}
    ),

    "Random Forest": (
        RandomForestRegressor(
            random_state=42,
            n_jobs=1
        ),
        {
            "regressor__model__n_estimators": [150, 250],
            "regressor__model__max_depth": [None, 20],
            "regressor__model__min_samples_leaf": [1, 2]
        }
    ),

    "Gradient Boosting": (
        GradientBoostingRegressor(
            random_state=42
        ),
        {
            "regressor__model__n_estimators": [150, 250],
            "regressor__model__learning_rate": [0.05, 0.1],
            "regressor__model__max_depth": [3, 5]
        }
    )
}

# 7. Cross-validation
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []
trained_models = {}
predictions = {}

# 8. Train and optimize models
for name, (model, params) in model_configs.items():

    print(f"\nOptimizing {name}...", flush=True)

    pipeline = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("model", model)
    ])

    # Compare original and log-transformed prices
    estimator = TransformedTargetRegressor(
        regressor=pipeline
    )

    param_grid = {
        **params,
        "func": [None, np.log1p],
        "inverse_func": [None]
    }

    # Pair each transformation with its correct inverse
    param_grid = [
        {
            **params,
            "func": [None],
            "inverse_func": [None]
        },
        {
            **params,
            "func": [np.log1p],
            "inverse_func": [np.expm1]
        }
    ]

    search = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=2,
        verbose=1,
        error_score="raise"
    )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    y_pred = best_model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    cv_rmse = -search.best_score_

    results.append({
        "Model": name,
        "CV_RMSE": cv_rmse,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    })

    trained_models[name] = best_model
    predictions[name] = y_pred

    print("Best parameters:", search.best_params_)
    print(f"CV RMSE   : {cv_rmse:,.2f}")
    print(f"Test MAE  : {mae:,.2f}")
    print(f"Test RMSE : {rmse:,.2f}")
    print(f"Test R2   : {r2:.4f}")

# 9. Model comparison
results_df = pd.DataFrame(results)

results_df = results_df.sort_values("CV_RMSE")

print("\nOPTIMIZED MODEL COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(
    OUTPUT_DIR / "optimized_model_comparison.csv",
    index=False
)

# 10. Select model using cross-validation
best_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_name]

print("\nSelected model:", best_name)

joblib.dump(
    best_model,
    MODEL_DIR / "optimized_car_price_model.joblib"
)

# 11. Save model metadata
metadata = {
    "model_name": best_name,
    "features": features,
    "training_records": len(X_train),
    "testing_records": len(X_test),
    "metrics": results_df.iloc[0].to_dict()
}

with open(
    MODEL_DIR / "model_metadata.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metadata, file, indent=4)

# 12. Model comparison visualization
plt.figure(figsize=(10, 6))

plt.bar(
    results_df["Model"],
    results_df["RMSE"],
    color=["seagreen", "steelblue", "orange"]
)

plt.ylabel("Test RMSE (INR)")
plt.title("Optimized Model Comparison")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "optimized_model_comparison.png",
    dpi=200
)

plt.close()

# 13. Actual vs predicted visualization
best_predictions = predictions[best_name]

plt.figure(figsize=(9, 6))

plt.scatter(
    y_test,
    best_predictions,
    alpha=0.5
)

low = min(y_test.min(), best_predictions.min())
high = max(y_test.max(), best_predictions.max())

plt.plot(
    [low, high],
    [low, high],
    "r--",
    label="Perfect prediction"
)

plt.xlabel("Actual Price (INR)")
plt.ylabel("Predicted Price (INR)")
plt.title(f"Actual vs Predicted - {best_name}")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "optimized_actual_vs_predicted.png",
    dpi=200
)

plt.close()

# 14. Sample prediction
sample = pd.DataFrame([{
    "name": "Hyundai i20 Sportz",
    "year": 2017,
    "km_driven": 45000,
    "fuel": "Petrol",
    "seller_type": "Individual",
    "transmission": "Manual",
    "owner": "First Owner"
}])

sample = engineer_features(sample)

price = best_model.predict(sample[features])[0]

print("\nSAMPLE PREDICTION")
print(f"Predicted selling price: INR {price:,.2f}")

print("\n" + "=" * 60)
print("MODEL OPTIMIZATION COMPLETED SUCCESSFULLY!")
print("=" * 60)
