
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline

from app.config import (
    TICKER,
    HISTORY_PERIOD,
    ARTIFACT_DIR,
    MODEL_PATH,
    METRICS_PATH,
)

from app.ml.features import add_features, FEATURE_COLUMNS


warnings.filterwarnings("ignore", category=FutureWarning)


RANDOM_STATE = 42
N_CV_SPLITS = 4
CV_GAP = 1
DEVELOPMENT_RATIO = 0.85


# --------------------------------------------------
# 1. DEFINE MODEL CANDIDATES
# --------------------------------------------------

def create_candidates():
    """
    Create multiple model configurations.

    Each configuration is evaluated using chronological
    cross-validation. No final test observations are
    used for model selection.
    """

    candidates = {}

    # Logistic Regression: linear baseline.
    candidates["LogisticRegression_C0.1"] = (
        LogisticRegression(
            C=0.1,
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        )
    )

    candidates["LogisticRegression_C1.0"] = (
        LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        )
    )

    # Random Forest configurations.
    candidates["RandomForest_Shallow"] = (
        RandomForestClassifier(
            n_estimators=500,
            max_depth=5,
            min_samples_leaf=8,
            max_features="sqrt",
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    )

    candidates["RandomForest_Regularized"] = (
        RandomForestClassifier(
            n_estimators=500,
            max_depth=8,
            min_samples_leaf=12,
            max_features=0.8,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    )

    # Extra Trees configurations.
    candidates["ExtraTrees_Shallow"] = (
        ExtraTreesClassifier(
            n_estimators=500,
            max_depth=5,
            min_samples_leaf=8,
            max_features="sqrt",
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    )

    candidates["ExtraTrees_Regularized"] = (
        ExtraTreesClassifier(
            n_estimators=500,
            max_depth=8,
            min_samples_leaf=12,
            max_features=0.8,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    )

    # Histogram Gradient Boosting configurations.
    candidates["HistGradientBoosting_Conservative"] = (
        HistGradientBoostingClassifier(
            max_iter=150,
            max_leaf_nodes=7,
            learning_rate=0.03,
            l2_regularization=3.0,
            min_samples_leaf=20,
            random_state=RANDOM_STATE,
        )
    )

    candidates["HistGradientBoosting_Regularized"] = (
        HistGradientBoostingClassifier(
            max_iter=200,
            max_leaf_nodes=10,
            learning_rate=0.04,
            l2_regularization=5.0,
            min_samples_leaf=25,
            random_state=RANDOM_STATE,
        )
    )

    return candidates


# --------------------------------------------------
# 2. CREATE PREPROCESSING PIPELINE
# --------------------------------------------------

def create_pipeline(estimator):
    """
    Build a pipeline that performs median imputation
    before fitting the selected estimator.

    The imputer is fitted separately inside each
    cross-validation fold.
    """

    return Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median"),
        ),
        (
            "model",
            clone(estimator),
        ),
    ])


# --------------------------------------------------
# 3. CALCULATE CLASSIFICATION METRICS
# --------------------------------------------------

def calculate_metrics(y_true, predictions, probabilities=None):
    """
    Calculate classification and probability metrics.

    ROC-AUC and Brier score are included when valid
    probability predictions are available.
    """

    y_true = np.asarray(y_true)
    predictions = np.asarray(predictions)

    result = {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),

        "precision_macro": float(
            precision_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),

        "recall_macro": float(
            recall_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),

        "f1_macro": float(
            f1_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),

        "f1_weighted": float(
            f1_score(
                y_true,
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),

        "confusion_matrix": confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1],
        ).tolist(),

        "classification_report": classification_report(
            y_true,
            predictions,
            labels=[0, 1],
            target_names=[
                "Price_Not_Increased",
                "Price_Increased",
            ],
            output_dict=True,
            zero_division=0,
        ),

        "roc_auc": None,
        "brier_score": None,
    }

    if probabilities is not None:
        probabilities = np.asarray(probabilities)

        if (
            probabilities.ndim == 1
            and np.isfinite(probabilities).all()
            and len(np.unique(y_true)) == 2
        ):
            try:
                result["roc_auc"] = float(
                    roc_auc_score(y_true, probabilities)
                )

                result["brier_score"] = float(
                    brier_score_loss(y_true, probabilities)
                )

            except ValueError:
                pass

    return result


# --------------------------------------------------
# 4. VALIDATE DATA
# --------------------------------------------------

def validate_partition(name, features, targets):
    """
    Validate a chronological data partition.
    """

    if features.empty or targets.empty:
        raise RuntimeError(
            f"The {name} partition is empty."
        )

    if len(features) != len(targets):
        raise RuntimeError(
            f"The {name} feature and target lengths differ."
        )

    if targets.nunique() < 2:
        raise RuntimeError(
            f"The {name} partition contains only one target class."
        )

    if not np.isfinite(
        features.to_numpy(dtype=float)
    ).all():
        raise RuntimeError(
            f"The {name} partition contains non-finite feature values."
        )

    if not targets.isin([0, 1]).all():
        raise RuntimeError(
            f"The {name} partition has unexpected target labels."
        )


# --------------------------------------------------
# 5. DOWNLOAD HISTORICAL DATA
# --------------------------------------------------

def download_historical_data():
    """
    Download daily historical data from Yahoo Finance.
    """

    print(
        f"\nDownloading {TICKER} history ({HISTORY_PERIOD})..."
    )

    try:
        raw = yf.download(
            TICKER,
            period=HISTORY_PERIOD,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=False,
            timeout=30,
        )

    except Exception as exc:
        raise RuntimeError(
            f"Yahoo Finance download failed: {exc}"
        ) from exc

    if raw is None or raw.empty:
        raise RuntimeError(
            "No historical stock data was downloaded. "
            "Check Yahoo Finance availability."
        )

    raw = raw.sort_index()

    raw = raw.loc[
        ~raw.index.duplicated(keep="last")
    ].copy()

    print(
        "Downloaded historical rows:",
        len(raw),
    )

    return raw


# --------------------------------------------------
# 6. PREPARE TRAINING DATA
# --------------------------------------------------

def prepare_training_data(raw):
    """
    Generate technical indicators and target labels.

    Invalid observations are removed before training.
    """

    print(
        "\nGenerating technical indicators and ML features..."
    )

    df = add_features(raw)

    required_columns = list(FEATURE_COLUMNS) + ["target"]

    missing_columns = (
        set(required_columns) - set(df.columns)
    )

    if missing_columns:
        raise RuntimeError(
            "Missing required feature columns: "
            f"{sorted(missing_columns)}"
        )

    df = df.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    df = df.dropna(
        subset=required_columns
    ).copy()

    if len(df) < 250:
        raise RuntimeError(
            "Insufficient usable observations. "
            f"Available: {len(df)}; required: 250."
        )

    X = df[FEATURE_COLUMNS].copy()

    X = X.apply(
        pd.to_numeric,
        errors="coerce",
    )

    y = pd.to_numeric(
        df["target"],
        errors="coerce",
    )

    valid_mask = (
        X.notna().all(axis=1)
        & y.notna()
        & np.isfinite(X).all(axis=1)
    )

    X = X.loc[valid_mask].copy()

    y = y.loc[valid_mask].astype(int).copy()

    df = df.loc[valid_mask].copy()

    if not y.isin([0, 1]).all():
        raise RuntimeError(
            "Target labels must contain only 0 and 1."
        )

    if y.nunique() != 2:
        raise RuntimeError(
            "The dataset must contain both target classes."
        )

    print(
        "\nUsable observations:",
        len(df),
    )

    print(
        "Number of features:",
        len(FEATURE_COLUMNS),
    )

    print("\nTarget distribution:")

    print(
        y.value_counts().sort_index().rename({
            0: "Price did not increase",
            1: "Price increased",
        })
    )

    return df, X, y


# --------------------------------------------------
# 7. CHRONOLOGICAL DEVELOPMENT / TEST SPLIT
# --------------------------------------------------

def chronological_split(df, X, y):
    """
    Reserve the latest 15% of observations for final testing.

    The earlier 85% is used for walk-forward
    cross-validation and final model fitting.

    One boundary observation is purged because its
    next-session target overlaps the test period.
    """

    n = len(df)

    test_start = int(n * DEVELOPMENT_RATIO)

    # Purge the final development observation.
    development_end = test_start - 1

    X_development = X.iloc[:development_end].copy()
    y_development = y.iloc[:development_end].copy()

    X_test = X.iloc[test_start:].copy()
    y_test = y.iloc[test_start:].copy()

    validate_partition(
        "development",
        X_development,
        y_development,
    )

    validate_partition(
        "testing",
        X_test,
        y_test,
    )

    print("\nChronological data split:")

    print(
        "Development rows:",
        len(X_development),
    )

    print(
        "Final testing rows:",
        len(X_test),
    )

    print(
        "Purged boundary rows: 1"
    )

    information = {
        "method": "chronological_walk_forward",
        "development_ratio": DEVELOPMENT_RATIO,
        "training_rows": int(len(X_development)),
        "testing_rows": int(len(X_test)),
        "purged_boundary_rows": 1,
        "development_start": str(X_development.index[0]),
        "development_end": str(X_development.index[-1]),
        "testing_start": str(X_test.index[0]),
        "testing_end": str(X_test.index[-1]),
    }

    return (
        X_development,
        y_development,
        X_test,
        y_test,
        information,
    )


# --------------------------------------------------
# 8. WALK-FORWARD CROSS-VALIDATION
# --------------------------------------------------

def compare_models(
    candidates,
    X_development,
    y_development,
):
    """
    Evaluate all candidate models using expanding-window
    time-series cross-validation.

    A one-observation gap is maintained between each
    training fold and its validation fold.

    The final test partition is never used here.
    """

    splitter = TimeSeriesSplit(
        n_splits=N_CV_SPLITS,
        gap=CV_GAP,
    )

    results = []
    fold_results = []

    print("\nStarting walk-forward cross-validation...")

    print(
        "Number of folds:",
        N_CV_SPLITS,
    )

    print(
        "Purged observations between folds:",
        CV_GAP,
    )

    for name, estimator in candidates.items():

        print(f"\nEvaluating {name}...")

        fold_metrics = []

        for fold_number, (train_indices, valid_indices) in enumerate(
            splitter.split(X_development),
            start=1,
        ):

            X_train = X_development.iloc[train_indices]
            y_train = y_development.iloc[train_indices]

            X_valid = X_development.iloc[valid_indices]
            y_valid = y_development.iloc[valid_indices]

            if y_train.nunique() < 2 or y_valid.nunique() < 2:
                raise RuntimeError(
                    f"Fold {fold_number} for {name} "
                    "does not contain both target classes."
                )

            pipeline = create_pipeline(estimator)

            pipeline.fit(
                X_train,
                y_train,
            )

            predictions = pipeline.predict(
                X_valid,
            )

            probabilities = None

            if hasattr(pipeline, "predict_proba"):
                probability_matrix = pipeline.predict_proba(
                    X_valid
                )

                model_classes = list(
                    pipeline.named_steps["model"].classes_
                )

                if 1 in model_classes:
                    positive_index = model_classes.index(1)

                    probabilities = probability_matrix[
                        :, positive_index
                    ]

            metrics = calculate_metrics(
                y_valid,
                predictions,
                probabilities,
            )

            fold_metrics.append(metrics)

            fold_results.append({
                "model": name,
                "fold": fold_number,
                "training_rows": len(train_indices),
                "validation_rows": len(valid_indices),
                "validation_accuracy": metrics["accuracy"],
                "validation_balanced_accuracy": (
                    metrics["balanced_accuracy"]
                ),
                "validation_f1_macro": metrics["f1_macro"],
                "validation_roc_auc": metrics["roc_auc"],
            })

            print(
                f"Fold {fold_number}: "
                f"Accuracy={metrics['accuracy']:.4f}, "
                f"Balanced Accuracy="
                f"{metrics['balanced_accuracy']:.4f}, "
                f"F1={metrics['f1_macro']:.4f}"
            )

        mean_balanced_accuracy = float(
            np.mean([
                item["balanced_accuracy"]
                for item in fold_metrics
            ])
        )

        std_balanced_accuracy = float(
            np.std([
                item["balanced_accuracy"]
                for item in fold_metrics
            ])
        )

        mean_accuracy = float(
            np.mean([
                item["accuracy"]
                for item in fold_metrics
            ])
        )

        mean_f1 = float(
            np.mean([
                item["f1_macro"]
                for item in fold_metrics
            ])
        )

        auc_values = [
            item["roc_auc"]
            for item in fold_metrics
            if item["roc_auc"] is not None
        ]

        mean_auc = (
            float(np.mean(auc_values))
            if auc_values
            else None
        )

        results.append({
            "model": name,
            "cv_mean_accuracy": mean_accuracy,
            "cv_mean_balanced_accuracy": mean_balanced_accuracy,
            "cv_std_balanced_accuracy": std_balanced_accuracy,
            "cv_mean_f1_macro": mean_f1,
            "cv_mean_roc_auc": mean_auc,
            "cv_folds": len(fold_metrics),
        })

        print(
            f"Mean balanced accuracy: "
            f"{mean_balanced_accuracy:.4f}"
        )

        print(
            f"Balanced accuracy std: "
            f"{std_balanced_accuracy:.4f}"
        )

        print(
            f"Mean macro F1: {mean_f1:.4f}"
        )

    return results, fold_results


# --------------------------------------------------
# 9. SELECT THE BEST MODEL
# --------------------------------------------------

def select_best_model(results):
    """
    Select using mean cross-validation balanced accuracy.

    Macro F1 is the first tie-breaker.
    Lower cross-validation variability is the second.
    """

    if not results:
        raise RuntimeError(
            "No model comparison results were generated."
        )

    best = max(
        results,
        key=lambda item: (
            item["cv_mean_balanced_accuracy"],
            item["cv_mean_f1_macro"],
            -item["cv_std_balanced_accuracy"],
        ),
    )

    return best["model"]


# --------------------------------------------------
# 10. EVALUATE BASELINE
# --------------------------------------------------

def evaluate_baseline(y_train, y_test):
    """
    Evaluate a majority-class baseline.

    This provides a simple reference point for the
    selected machine-learning model.
    """

    baseline = DummyClassifier(
        strategy="most_frequent",
    )

    baseline.fit(
        np.zeros((len(y_train), 1)),
        y_train,
    )

    predictions = baseline.predict(
        np.zeros((len(y_test), 1)),
    )

    return calculate_metrics(
        y_test,
        predictions,
    )


# --------------------------------------------------
# 11. MAIN TRAINING FUNCTION
# --------------------------------------------------

def main():

    # Download data.
    raw = download_historical_data()

    # Generate features.
    df, X, y = prepare_training_data(raw)

    # Separate development and final test data.
    (
        X_development,
        y_development,
        X_test,
        y_test,
        split_information,
    ) = chronological_split(
        df,
        X,
        y,
    )

    # Create candidate models.
    candidates = create_candidates()

    # Walk-forward evaluation.
    results, fold_results = compare_models(
        candidates,
        X_development,
        y_development,
    )

    # Select model using cross-validation only.
    best_name = select_best_model(results)

    print(
        "\nSelected model:",
        best_name,
    )

    # Refit selected model on all development data.
    print(
        "\nFitting selected model on all development observations..."
    )

    final_pipeline = create_pipeline(
        candidates[best_name],
    )

    final_pipeline.fit(
        X_development,
        y_development,
    )

    # Final unseen test evaluation.
    print(
        "\nEvaluating on the untouched final test partition..."
    )

    test_predictions = final_pipeline.predict(
        X_test,
    )

    test_probabilities = None

    if hasattr(final_pipeline, "predict_proba"):
        probability_matrix = final_pipeline.predict_proba(
            X_test,
        )

        classes = list(
            final_pipeline.named_steps["model"].classes_
        )

        if 1 in classes:
            test_probabilities = probability_matrix[
                :, classes.index(1)
            ]

    test_metrics = calculate_metrics(
        y_test,
        test_predictions,
        test_probabilities,
    )

    # Majority-class baseline.
    baseline_metrics = evaluate_baseline(
        y_development,
        y_test,
    )

    # Detailed report.
    metrics = {
        "ticker": TICKER,
        "history_period": HISTORY_PERIOD,

        "target": (
            "1 = Next session closing price increases; "
            "0 = Next session closing price does not increase"
        ),

        "rows": int(len(df)),
        "features": list(FEATURE_COLUMNS),

        "data_split": split_information,

        "cross_validation": {
            "method": "TimeSeriesSplit",
            "folds": N_CV_SPLITS,
            "gap": CV_GAP,
            "model_selection_metric": "mean_balanced_accuracy",
        },

        "selected_model": best_name,

        "validation_models": results,

        "test_accuracy": test_metrics["accuracy"],
        "test_balanced_accuracy": test_metrics["balanced_accuracy"],
        "test_precision_macro": test_metrics["precision_macro"],
        "test_recall_macro": test_metrics["recall_macro"],
        "test_f1_macro": test_metrics["f1_macro"],
        "test_f1_weighted": test_metrics["f1_weighted"],
        "test_roc_auc": test_metrics["roc_auc"],
        "test_brier_score": test_metrics["brier_score"],

        "test_confusion_matrix": test_metrics["confusion_matrix"],

        "test_classification_report": (
            test_metrics["classification_report"]
        ),

        "baseline": {
            "method": "majority_class",
            "accuracy": baseline_metrics["accuracy"],
            "balanced_accuracy": baseline_metrics["balanced_accuracy"],
            "f1_macro": baseline_metrics["f1_macro"],
        },

        "warning": (
            "Historical backtest metrics do not guarantee "
            "future stock market performance. "
            "The final test period is a single historical period "
            "and should not be treated as proof of profitability."
        ),
    }

    # Ensure output directory exists.
    ARTIFACT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Preserve compatibility with predict.py.
    model_artifact = {
        "model": final_pipeline,
        "features": list(FEATURE_COLUMNS),
        "ticker": TICKER,
        "selected_model": best_name,
        "history_period": HISTORY_PERIOD,
        "training_rows": int(len(X_development)),
        "test_accuracy": test_metrics["accuracy"],
        "test_balanced_accuracy": test_metrics["balanced_accuracy"],
        "cross_validation_method": "TimeSeriesSplit",
    }

    joblib.dump(
        model_artifact,
        MODEL_PATH,
    )

    # Save metrics.
    METRICS_PATH.write_text(
        json.dumps(
            metrics,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    # Save model comparison.
    comparison_path = (
        ARTIFACT_DIR / "model_comparison.csv"
    )

    pd.DataFrame(results).sort_values(
        by=[
            "cv_mean_balanced_accuracy",
            "cv_mean_f1_macro",
        ],
        ascending=False,
    ).to_csv(
        comparison_path,
        index=False,
    )

    # Save individual fold results.
    fold_path = (
        ARTIFACT_DIR / "cross_validation_folds.csv"
    )

    pd.DataFrame(fold_results).to_csv(
        fold_path,
        index=False,
    )

    # Display results.
    print("\n" + "=" * 60)
    print("RELIANCE STOCKSENSE AI - TRAINING COMPLETE")
    print("=" * 60)

    print("\nSelected model:", best_name)

    print("\nCROSS-VALIDATION MODEL COMPARISON")

    comparison = pd.DataFrame(results).sort_values(
        by=[
            "cv_mean_balanced_accuracy",
            "cv_mean_f1_macro",
        ],
        ascending=False,
    )

    print(
        comparison.to_string(index=False)
    )

    print("\nFINAL UNSEEN TEST RESULTS")

    print(
        f"Accuracy: {test_metrics['accuracy']:.4f}"
    )

    print(
        f"Balanced accuracy: "
        f"{test_metrics['balanced_accuracy']:.4f}"
    )

    print(
        f"Macro precision: "
        f"{test_metrics['precision_macro']:.4f}"
    )

    print(
        f"Macro recall: "
        f"{test_metrics['recall_macro']:.4f}"
    )

    print(
        f"Macro F1-score: "
        f"{test_metrics['f1_macro']:.4f}"
    )

    if test_metrics["roc_auc"] is not None:
        print(
            f"ROC-AUC: {test_metrics['roc_auc']:.4f}"
        )

    if test_metrics["brier_score"] is not None:
        print(
            f"Brier score: {test_metrics['brier_score']:.4f}"
        )

    print("\nBASELINE RESULTS")

    print(
        f"Baseline accuracy: "
        f"{baseline_metrics['accuracy']:.4f}"
    )

    print(
        f"Baseline balanced accuracy: "
        f"{baseline_metrics['balanced_accuracy']:.4f}"
    )

    print("\nCONFUSION MATRIX")

    print(
        test_metrics["confusion_matrix"]
    )

    print("\nSAVED FILES")

    print("Model:", MODEL_PATH)
    print("Metrics:", METRICS_PATH)
    print("Model comparison:", comparison_path)
    print("Cross-validation folds:", fold_path)

    print("\n" + "=" * 60)


# --------------------------------------------------
# 12. EXECUTION
# --------------------------------------------------

if __name__ == "__main__":
    main()
