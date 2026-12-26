import pandas as pd
import numpy as np
import json
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


FEATURES = [
    "state",
    "district",
    "commodity",
    "variety",
    "grade"
]

TARGET = "modal_price"

RANDOM_STATE = 42


def prepare_data(df):
    df = df.dropna(
        subset=FEATURES + ["market", TARGET]
    ).copy()

    df = df[df[TARGET] > 0].reset_index(drop=True)

    X = df[FEATURES].astype(str)
    y = df[TARGET].to_numpy(dtype=float)

    groups = (
        df["state"].astype(str) + "|" +
        df["district"].astype(str) + "|" +
        df["market"].astype(str)
    ).to_numpy()

    return X, y, groups


def split_data(X, y, groups, test_size=0.2):
    rng = np.random.default_rng(RANDOM_STATE)

    unique_groups = np.unique(groups)

    if len(unique_groups) < 3:
        raise ValueError("Insufficient market groups.")

    rng.shuffle(unique_groups)

    test_count = max(
        1,
        int(len(unique_groups) * test_size)
    )

    test_groups = unique_groups[:test_count]

    test_mask = np.isin(groups, test_groups)
    train_mask = ~test_mask

    return (
        X.loc[train_mask].reset_index(drop=True),
        X.loc[test_mask].reset_index(drop=True),
        y[train_mask],
        y[test_mask],
        groups[train_mask],
        groups[test_mask]
    )


def fit_encoder(X):
    categories = {}

    for column in FEATURES:
        categories[column] = sorted(
            X[column].astype(str).unique().tolist()
        )

    return categories


def transform_features(X, categories):
    encoded_columns = []

    for column in FEATURES:
        values = X[column].astype(str).to_numpy()

        for category in categories[column]:
            encoded_columns.append(
                (values == category).astype(float)
            )

    encoded = np.column_stack(encoded_columns)

    intercept = np.ones((len(X), 1))

    return np.hstack([intercept, encoded])


def get_feature_names(categories):
    names = ["intercept"]

    for column in FEATURES:
        for category in categories[column]:
            names.append(f"{column}={category}")

    return names


def train_baseline(y_train):
    return {
        "model_type": "Median Baseline",
        "median": float(np.median(y_train))
    }


def train_linear_regression(X_train, y_train):
    coefficients = np.linalg.lstsq(
        X_train,
        y_train,
        rcond=None
    )[0]

    return {
        "model_type": "Linear Regression",
        "coefficients": coefficients.tolist()
    }


def train_ridge_regression(
    X_train,
    y_train,
    alpha=10.0
):
    n_features = X_train.shape[1]

    regularization = (
        alpha * np.eye(n_features)
    )

    regularization[0, 0] = 0

    coefficients = np.linalg.solve(
        X_train.T @ X_train + regularization,
        X_train.T @ y_train
    )

    return {
        "model_type": "Ridge Regression",
        "coefficients": coefficients.tolist(),
        "alpha": alpha
    }


def predict(model, X):
    if model["model_type"] == "Median Baseline":
        return np.full(
            X.shape[0],
            model["median"]
        )

    coefficients = np.asarray(
        model["coefficients"],
        dtype=float
    )

    predictions = X @ coefficients

    return np.maximum(predictions, 0)


def evaluate_model(y_true, y_pred):
    errors = y_true - y_pred

    mae = np.mean(np.abs(errors))

    mse = np.mean(errors ** 2)

    rmse = np.sqrt(mse)

    ss_residual = np.sum(errors ** 2)

    ss_total = np.sum(
        (y_true - np.mean(y_true)) ** 2
    )

    r2 = (
        1 - ss_residual / ss_total
        if ss_total > 0
        else np.nan
    )

    mape = np.mean(
        np.abs(errors / y_true)
    ) * 100

    return {
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": float(rmse),
        "R2": float(r2),
        "MAPE": float(mape)
    }


def train_models(
    X_train,
    X_test,
    y_train,
    y_test
):
    models = {
        "Median Baseline": train_baseline(
            y_train
        ),
        "Linear Regression": train_linear_regression(
            X_train,
            y_train
        ),
        "Ridge Regression": train_ridge_regression(
            X_train,
            y_train,
            alpha=10.0
        )
    }

    results = []
    predictions_dict = {}

    for name, model in models.items():
        predictions = predict(model, X_test)

        metrics = evaluate_model(
            y_test,
            predictions
        )

        metrics["model"] = name

        results.append(metrics)

        predictions_dict[name] = predictions

        print(f"\n{name}")

        for metric, value in metrics.items():
            if metric != "model":
                print(f"{metric}: {value:.4f}")

    results_df = pd.DataFrame(results)

    results_df = results_df[
        ["model", "MAE", "MSE", "RMSE", "R2", "MAPE"]
    ].sort_values("MAE").reset_index(drop=True)

    return models, predictions_dict, results_df


def create_prediction_report(
    X_test,
    y_test,
    predictions
):
    result = X_test.copy()

    result["actual_price"] = y_test
    result["predicted_price"] = predictions

    result["residual"] = (
        result["actual_price"] -
        result["predicted_price"]
    )

    result["absolute_error"] = (
        result["residual"].abs()
    )

    result["percentage_error"] = (
        result["absolute_error"] /
        result["actual_price"]
    ) * 100

    return result.round(2)


def get_feature_importance(model, categories):
    if model["model_type"] == "Median Baseline":
        return pd.DataFrame(
            columns=["feature", "coefficient", "importance"]
        )

    coefficients = np.asarray(
        model["coefficients"]
    )

    feature_names = get_feature_names(categories)

    result = pd.DataFrame({
        "feature": feature_names[1:],
        "coefficient": coefficients[1:],
        "importance": np.abs(coefficients[1:])
    })

    return result.sort_values(
        "importance",
        ascending=False
    ).reset_index(drop=True)


def save_model(model, categories, output_path):
    artifact = {
        "model": model,
        "categories": categories,
        "features": FEATURES,
        "target": TARGET
    }

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            artifact,
            file,
            indent=4,
            allow_nan=False
        )


def load_model(model_path):
    with open(
        model_path,
        "r",
        encoding="utf-8"
    ) as file:
        return json.load(file)


def predict_price(
    artifact,
    state,
    district,
    commodity,
    variety,
    grade
):
    input_df = pd.DataFrame([{
        "state": state,
        "district": district,
        "commodity": commodity,
        "variety": variety,
        "grade": grade
    }])

    unknown_categories = [
        column
        for column in FEATURES
        if input_df.iloc[0][column]
        not in artifact["categories"][column]
    ]

    if unknown_categories:
        raise ValueError(
            "Unseen categories: " +
            ", ".join(unknown_categories)
        )

    encoded = transform_features(
        input_df,
        artifact["categories"]
    )

    prediction = predict(
        artifact["model"],
        encoded
    )[0]

    return round(float(prediction), 2)


def generate_visualizations(
    results_df,
    prediction_report,
    feature_importance,
    output_dir
):
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    sns.set_theme(style="whitegrid")

    for metric in ["MAE", "RMSE", "R2", "MAPE"]:
        plt.figure(figsize=(10, 6))

        sns.barplot(
            data=results_df,
            x=metric,
            y="model"
        )

        plt.title(f"Model Comparison - {metric}")
        plt.xlabel(metric)
        plt.ylabel("Model")
        plt.tight_layout()

        plt.savefig(
            output_dir /
            f"model_comparison_{metric.lower()}.png",
            dpi=150
        )

        plt.close()

    plt.figure(figsize=(10, 7))

    sns.scatterplot(
        data=prediction_report,
        x="actual_price",
        y="predicted_price",
        alpha=0.5
    )

    minimum = min(
        prediction_report["actual_price"].min(),
        prediction_report["predicted_price"].min()
    )

    maximum = max(
        prediction_report["actual_price"].max(),
        prediction_report["predicted_price"].max()
    )

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
        color="red"
    )

    plt.title("Actual vs Predicted Prices")
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.tight_layout()

    plt.savefig(
        output_dir / "actual_vs_predicted.png",
        dpi=150
    )

    plt.close()

    plt.figure(figsize=(10, 6))

    sns.histplot(
        prediction_report["residual"],
        bins=40,
        kde=True
    )

    plt.axvline(
        0,
        linestyle="--",
        color="red"
    )

    plt.title("Residual Distribution")
    plt.xlabel("Residual")
    plt.ylabel("Frequency")
    plt.tight_layout()

    plt.savefig(
        output_dir / "residual_distribution.png",
        dpi=150
    )

    plt.close()

    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=prediction_report,
        x="predicted_price",
        y="residual",
        alpha=0.5
    )

    plt.axhline(
        0,
        linestyle="--",
        color="red"
    )

    plt.title("Residual vs Predicted Price")
    plt.xlabel("Predicted Price")
    plt.ylabel("Residual")
    plt.tight_layout()

    plt.savefig(
        output_dir / "residual_plot.png",
        dpi=150
    )

    plt.close()

    if not feature_importance.empty:
        plt.figure(figsize=(12, 8))

        sns.barplot(
            data=feature_importance.head(15),
            x="importance",
            y="feature"
        )

        plt.title("Top 15 Absolute Model Coefficients")
        plt.xlabel("Absolute Coefficient")
        plt.ylabel("Feature")
        plt.tight_layout()

        plt.savefig(
            output_dir / "feature_importance.png",
            dpi=150
        )

        plt.close()


def generate_model_insights(
    results_df,
    prediction_report
):
    best = results_df.iloc[0]

    baseline = results_df[
        results_df["model"] == "Median Baseline"
    ].iloc[0]

    improvement = (
        (baseline["MAE"] - best["MAE"]) /
        baseline["MAE"] * 100
        if baseline["MAE"] > 0
        else 0
    )

    return [
        f"Selected model: {best['model']}",

        f"Mean Absolute Error: {best['MAE']:.2f}",

        f"Root Mean Squared Error: {best['RMSE']:.2f}",

        f"R2 Score: {best['R2']:.4f}",

        f"Mean Absolute Percentage Error: "
        f"{best['MAPE']:.2f}%",

        f"MAE improvement over baseline: "
        f"{improvement:.2f}%",

        f"Median absolute prediction error: "
        f"{prediction_report['absolute_error'].median():.2f}",

        "Models implemented using NumPy without Scikit-learn.",

        "Training and evaluation markets are mutually exclusive.",

        "Price-related input features are excluded "
        "to prevent target leakage.",

        "Model selection and evaluation use the same holdout set.",

        "The model performs cross-sectional price estimation, "
        "not future price forecasting."
    ]


def main():
    project_root = (
        Path(__file__).resolve().parent.parent
    )

    input_path = (
        project_root /
        "data/processed/cleaned_mandi_prices.csv"
    )

    output_dir = (
        project_root /
        "reports/predictive_model"
    )

    charts_dir = output_dir / "charts"

    models_dir = project_root / "models"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    charts_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    models_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.read_csv(input_path)

    if df.empty:
        print("Dataset is empty.")
        return

    print("=" * 60)
    print("MANDIIQ - NUMPY PREDICTIVE MODELLING")
    print("=" * 60)

    X, y, groups = prepare_data(df)

    (
        X_train,
        X_test,
        y_train,
        y_test,
        train_groups,
        test_groups
    ) = split_data(X, y, groups)

    print("\nDataset size:", len(X))
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    print(
        "Training markets:",
        len(np.unique(train_groups))
    )

    print(
        "Testing markets:",
        len(np.unique(test_groups))
    )

    categories = fit_encoder(X_train)

    X_train_encoded = transform_features(
        X_train,
        categories
    )

    X_test_encoded = transform_features(
        X_test,
        categories
    )

    print(
        "Encoded training shape:",
        X_train_encoded.shape
    )

    print(
        "Encoded testing shape:",
        X_test_encoded.shape
    )

    print("\nTraining models...")

    (
        models,
        predictions_dict,
        results_df
    ) = train_models(
        X_train_encoded,
        X_test_encoded,
        y_train,
        y_test
    )

    print("\nMODEL COMPARISON")

    print(
        results_df.round(4).to_string(index=False)
    )

    results_df.round(4).to_csv(
        output_dir / "model_comparison.csv",
        index=False
    )

    best_model_name = results_df.iloc[0]["model"]

    best_model = models[best_model_name]

    best_predictions = predictions_dict[
        best_model_name
    ]

    prediction_report = create_prediction_report(
        X_test,
        y_test,
        best_predictions
    )

    prediction_report.to_csv(
        output_dir / "prediction_results.csv",
        index=False
    )

    feature_importance = get_feature_importance(
        best_model,
        categories
    )

    feature_importance.to_csv(
        output_dir / "feature_importance.csv",
        index=False
    )

    for name, model in models.items():
        filename = name.lower().replace(" ", "_")

        save_model(
            model,
            categories,
            models_dir / f"{filename}.json"
        )

    save_model(
        best_model,
        categories,
        models_dir / "best_model.json"
    )

    generate_visualizations(
        results_df,
        prediction_report,
        feature_importance,
        charts_dir
    )

    insights = generate_model_insights(
        results_df,
        prediction_report
    )

    with open(
        output_dir / "model_insights.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write("\n".join(insights))

    print("\nMODEL INSIGHTS")

    for insight in insights:
        print(insight)

    artifact = load_model(
        models_dir / "best_model.json"
    )

    known_mask = np.ones(
        len(X_test),
        dtype=bool
    )

    for column in FEATURES:
        known_mask &= X_test[column].isin(
            categories[column]
        ).to_numpy()

    known_indices = np.flatnonzero(known_mask)

    if len(known_indices) > 0:
        index = known_indices[0]

        sample = X_test.iloc[index]

        sample_prediction = predict_price(
            artifact,
            sample["state"],
            sample["district"],
            sample["commodity"],
            sample["variety"],
            sample["grade"]
        )

        print("\nSAMPLE PREDICTION")

        print(sample.to_string())

        print("Actual Price:", y_test[index])

        print("Predicted Price:", sample_prediction)

    print("\nSelected Model:", best_model_name)

    print("Models saved in:", models_dir)

    print("Reports saved in:", output_dir)

    print("\nPredictive modelling completed!")


if __name__ == "__main__":
    main()