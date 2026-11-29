
from datetime import date

import joblib
import numpy as np
import pandas as pd
import yfinance as yf

from app.config import TICKER, MODEL_PATH
from app.ml.features import add_features, FEATURE_COLUMNS


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

RECENT_DATA_PERIOD = "1y"
MAX_DATA_AGE_DAYS = 10


# --------------------------------------------------
# 1. LOAD TRAINED MODEL
# --------------------------------------------------

def load_bundle():
    """
    Load the trained model and its metadata.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. "
            "Please run: python -m app.ml.train"
        )

    try:
        bundle = joblib.load(MODEL_PATH)

    except Exception as exc:
        raise RuntimeError(
            f"Could not load the trained model: {exc}"
        ) from exc

    if not isinstance(bundle, dict):
        raise RuntimeError(
            "Invalid model artifact. Expected a dictionary."
        )

    required_keys = {
        "model",
        "features",
        "ticker",
        "selected_model",
    }

    missing_keys = required_keys.difference(bundle.keys())

    if missing_keys:
        raise RuntimeError(
            "Model artifact is missing required fields: "
            f"{sorted(missing_keys)}"
        )

    if not isinstance(bundle["features"], list):
        raise RuntimeError(
            "Invalid feature metadata in the saved model."
        )

    if not bundle["features"]:
        raise RuntimeError(
            "The saved model does not contain a feature list."
        )

    if not hasattr(bundle["model"], "predict"):
        raise RuntimeError(
            "The saved model does not support predictions."
        )

    if not hasattr(bundle["model"], "predict_proba"):
        raise RuntimeError(
            "The saved model does not support probability predictions."
        )

    if not hasattr(bundle["model"], "classes_"):
        raise RuntimeError(
            "The saved model does not expose its class labels."
        )

    return bundle


# --------------------------------------------------
# 2. DOWNLOAD RECENT STOCK DATA
# --------------------------------------------------

def download_recent_data():
    """
    Download recent daily stock data from Yahoo Finance.
    """

    try:
        raw = yf.download(
            TICKER,
            period=RECENT_DATA_PERIOD,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=False,
            timeout=30,
        )

    except Exception as exc:
        raise RuntimeError(
            f"Yahoo Finance data retrieval failed: {exc}"
        ) from exc

    if raw is None or raw.empty:
        raise RuntimeError(
            "Could not retrieve recent market data from Yahoo Finance. "
            "Check your internet connection or try again later."
        )

    raw = raw.sort_index()

    raw = raw.loc[
        ~raw.index.duplicated(keep="last")
    ].copy()

    if len(raw) < 110:
        raise RuntimeError(
            "Insufficient historical data for prediction. "
            "At least 110 trading observations are recommended "
            "for the current feature set."
        )

    return raw


# --------------------------------------------------
# 3. VALIDATE MODEL FEATURES
# --------------------------------------------------

def validate_model_features(bundle):
    """
    Ensure training and prediction use identical features.
    """

    model_features = bundle["features"]

    if model_features != FEATURE_COLUMNS:
        raise RuntimeError(
            "Feature mismatch detected between the saved model "
            "and the current feature-engineering code.\n"
            f"Saved feature count: {len(model_features)}\n"
            f"Current feature count: {len(FEATURE_COLUMNS)}\n"
            f"Saved features: {model_features}\n"
            f"Current features: {FEATURE_COLUMNS}\n"
            "Please retrain the model using the latest features.py."
        )

    if bundle["ticker"] != TICKER:
        raise RuntimeError(
            f"Ticker mismatch. Model ticker: {bundle['ticker']}, "
            f"configured ticker: {TICKER}."
        )

    return model_features


# --------------------------------------------------
# 4. VALIDATE MARKET DATA FRESHNESS
# --------------------------------------------------

def validate_data_freshness(index):
    """
    Check that the latest downloaded observation is recent.

    A 10-calendar-day allowance accommodates weekends,
    market holidays, and occasional data delays.
    """

    if len(index) == 0:
        raise RuntimeError(
            "No dates are available in the downloaded market data."
        )

    latest_date = pd.Timestamp(index[-1]).date()

    age_days = (date.today() - latest_date).days

    if age_days < 0:
        raise RuntimeError(
            "The downloaded market data contains a future date."
        )

    if age_days > MAX_DATA_AGE_DAYS:
        raise RuntimeError(
            f"The latest available market data is {age_days} days old "
            f"(last observation: {latest_date}). "
            "Please check Yahoo Finance data availability."
        )

    return latest_date


# --------------------------------------------------
# 5. PREPARE LATEST PREDICTION INPUT
# --------------------------------------------------

def prepare_latest_input(raw, model_features):
    """
    Generate features and prepare the latest valid observation.
    """

    try:
        featured = add_features(raw)

    except Exception as exc:
        raise RuntimeError(
            f"Feature engineering failed: {exc}"
        ) from exc

    missing_features = set(model_features).difference(
        featured.columns
    )

    if missing_features:
        raise RuntimeError(
            "Required prediction features are missing: "
            f"{sorted(missing_features)}"
        )

    usable = featured.dropna(
        subset=model_features
    ).copy()

    if usable.empty:
        raise RuntimeError(
            "No usable prediction observations were available "
            "after feature engineering."
        )

    latest = usable.iloc[[-1]]

    X = latest[model_features].copy()

    X = X.apply(
        pd.to_numeric,
        errors="coerce"
    )

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    if X.isna().any().any():

        invalid_features = X.columns[
            X.isna().any()
        ].tolist()

        raise RuntimeError(
            "Invalid prediction features detected: "
            f"{invalid_features}"
        )

    if not np.isfinite(
        X.to_numpy(dtype=float)
    ).all():
        raise RuntimeError(
            "Prediction input contains non-finite values."
        )

    return latest, X


# --------------------------------------------------
# 6. GENERATE PREDICTION
# --------------------------------------------------

def predict_direction():
    """
    Predict whether the next trading-session closing price
    is likely to increase or remain flat/decrease.

    Returns:
        ticker
        as_of
        predicted_direction
        model_probability
        up_probability
        down_or_flat_probability
        model
        features_used
        disclaimer
    """

    # Load model.
    bundle = load_bundle()

    model = bundle["model"]

    # Verify feature compatibility.
    model_features = validate_model_features(bundle)

    # Download recent market data.
    raw = download_recent_data()

    # Check latest observation date.
    latest_market_date = validate_data_freshness(
        raw.index
    )

    # Prepare model input.
    latest, X = prepare_latest_input(
        raw,
        model_features
    )

    prediction_date = pd.Timestamp(
        latest.index[-1]
    ).date()

    if prediction_date != latest_market_date:
        raise RuntimeError(
            "The latest usable feature observation does not match "
            "the latest downloaded market observation. "
            "Check the OHLCV data for missing values."
        )

    # --------------------------------------------------
    # MODEL PREDICTION
    # --------------------------------------------------

    try:
        prediction = int(
            model.predict(X)[0]
        )

        probabilities = np.asarray(
            model.predict_proba(X)[0],
            dtype=float
        )

    except Exception as exc:
        raise RuntimeError(
            f"Model prediction failed: {exc}"
        ) from exc

    if prediction not in (0, 1):
        raise RuntimeError(
            f"Unexpected prediction class: {prediction}"
        )

    model_classes = list(model.classes_)

    if len(probabilities) != len(model_classes):
        raise RuntimeError(
            "Model probability output does not match its class labels."
        )

    if len(probabilities) != 2:
        raise RuntimeError(
            "Expected a binary classification model with two classes."
        )

    class_probabilities = {}

    for class_label, probability in zip(
        model_classes,
        probabilities
    ):

        try:
            class_id = int(class_label)
        except (TypeError, ValueError):
            raise RuntimeError(
                f"Invalid model class label: {class_label}"
            )

        if class_id not in (0, 1):
            raise RuntimeError(
                f"Unexpected model class: {class_id}"
            )

        class_probabilities[class_id] = float(probability)

    if set(class_probabilities.keys()) != {0, 1}:
        raise RuntimeError(
            "The model must contain both binary classes: 0 and 1."
        )

    if not all(
        np.isfinite(value)
        for value in class_probabilities.values()
    ):
        raise RuntimeError(
            "Model returned invalid prediction probabilities."
        )

    if any(
        value < 0 or value > 1
        for value in class_probabilities.values()
    ):
        raise RuntimeError(
            "Model returned probabilities outside the valid range."
        )

    if not np.isclose(
        sum(class_probabilities.values()),
        1.0,
        atol=1e-5
    ):
        raise RuntimeError(
            "Model probabilities do not sum to approximately 1."
        )

    if prediction not in class_probabilities:
        raise RuntimeError(
            "Predicted class was not found in probability output."
        )

    # --------------------------------------------------
    # FORMAT RESULT
    # --------------------------------------------------

    up_probability = class_probabilities[1]

    down_or_flat_probability = class_probabilities[0]

    predicted_probability = class_probabilities[prediction]

    predicted_direction = (
        "UP"
        if prediction == 1
        else "DOWN_OR_FLAT"
    )

    # Convert NumPy values into standard Python floats.
    # This makes the result easier to serialize as JSON.
    features_used = {
        column: round(float(X.iloc[0][column]), 6)
        for column in model_features
    }

    return {
        "ticker": TICKER,

        "as_of": str(prediction_date),

        "predicted_direction": predicted_direction,

        "model_probability": round(
            predicted_probability,
            4
        ),

        "up_probability": round(
            up_probability,
            4
        ),

        "down_or_flat_probability": round(
            down_or_flat_probability,
            4
        ),

        "model": bundle["selected_model"],

        "features_used": features_used,

        "disclaimer": (
            "Educational machine-learning estimate only. "
            "This is not financial advice and does not guarantee "
            "future stock-price movement. Model probabilities "
            "are not necessarily calibrated confidence estimates."
        ),
    }
