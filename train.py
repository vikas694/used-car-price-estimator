"""Train and evaluate two beginner-friendly used-car price models."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "CAR DETAILS FROM CAR DEKHO.csv"
OUTPUTS = ROOT / "outputs"
NUMBERS = ["year", "km_driven"]
CATEGORIES = ["brand", "fuel", "transmission", "owner"]


def load_cars(path):
    data = pd.read_csv(path).rename(columns={"Owner": "owner"})
    data = data[["name", *NUMBERS, "fuel", "transmission", "owner", "selling_price"]].copy()
    for column in [*NUMBERS, "selling_price"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna().drop_duplicates()
    data = data[
        data["year"].between(1900, 2100)
        & data["km_driven"].between(0, 2_000_000)
        & data["selling_price"].gt(0)
    ].copy()
    data["brand"] = data["name"].str.split().str[0]
    return data.dropna(subset=["brand"])


def build_pipeline(estimator):
    transform = ColumnTransformer([
        ("numbers", "passthrough", NUMBERS),
        ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORIES),
    ])
    return make_pipeline(transform, estimator)


def train():
    cars = load_cars(DATA)
    # Group by the features visible to the model so identical inputs never
    # cross split boundaries, even when the listings have different prices.
    feature_names = NUMBERS + CATEGORIES
    groups = cars.groupby(feature_names, sort=False).ngroup()
    train_groups, other_groups = train_test_split(groups.unique(), test_size=0.30, random_state=42)
    validation_groups, test_groups = train_test_split(other_groups, test_size=0.50, random_state=42)
    train_data = cars.loc[groups.isin(train_groups)]
    validation = cars.loc[groups.isin(validation_groups)]
    test = cars.loc[groups.isin(test_groups)]
    candidates = {
        "Median baseline": DummyRegressor(strategy="median"),
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=8, min_samples_leaf=12, random_state=42),
    }
    pipelines = {name: build_pipeline(estimator) for name, estimator in candidates.items()}
    validation_mae = {}
    for name, pipeline in pipelines.items():
        pipeline.fit(train_data[feature_names], train_data["selling_price"])
        predicted = pipeline.predict(validation[feature_names]).clip(min=0)
        validation_mae[name] = float(mean_absolute_error(validation["selling_price"], predicted))

    best = min(validation_mae, key=validation_mae.get)
    development = pd.concat([train_data, validation])
    model = pipelines[best]
    model.fit(development[feature_names], development["selling_price"])
    predicted = model.predict(test[feature_names]).clip(min=0)
    actual = test["selling_price"]
    median_baseline = pipelines["Median baseline"]
    median_baseline.fit(development[feature_names], development["selling_price"])
    baseline_predicted = median_baseline.predict(test[feature_names])
    test_mae = float(mean_absolute_error(actual, predicted))
    baseline_mae = float(mean_absolute_error(actual, baseline_predicted))
    report = {
        "selected_model": best,
        "rows": len(cars),
        "train_rows": len(train_data),
        "validation_rows": len(validation),
        "test_rows": len(test),
        "validation_mae": validation_mae,
        "test_mae": test_mae,
        "test_baseline_mae": baseline_mae,
        "test_median_absolute_error": float(median_absolute_error(actual, predicted)),
        "test_r2": float(r2_score(actual, predicted)),
        "choices": {column: sorted(development[column].unique()) for column in CATEGORIES},
        "bounds": {
            column: [int(development[column].min()), int(development[column].max())]
            for column in NUMBERS
        },
    }
    OUTPUTS.mkdir(exist_ok=True)
    joblib.dump(model, OUTPUTS / "model.joblib")
    (OUTPUTS / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "choices"}, indent=2))


if __name__ == "__main__":
    if not DATA.is_file():
        raise SystemExit(f"Put the CarDekho CSV at {DATA}. See README.md.")
    train()
