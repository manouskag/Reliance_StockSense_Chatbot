
import numpy as np
import pandas as pd


# These feature names must remain consistent across:
# - Model training
# - Model prediction
# - Saved ML model
FEATURE_COLUMNS = [
    # Price momentum
    "return_1d",
    "return_2d",
    "return_3d",
    "return_5d",
    "return_10d",
    "return_20d",

    # Moving average trends
    "sma_5_ratio",
    "sma_10_ratio",
    "sma_20_ratio",
    "sma_50_ratio",
    "sma_100_ratio",

    # Exponential moving average trends
    "ema_12_ratio",
    "ema_26_ratio",
    "ema_50_ratio",

    # Volatility
    "volatility_5d",
    "volatility_10d",
    "volatility_20d",

    # RSI
    "rsi_7",
    "rsi_14",
    "rsi_21",

    # MACD
    "macd_pct",
    "macd_signal_pct",
    "macd_hist_pct",

    # Bollinger Bands
    "bb_position",
    "bb_width",

    # Average True Range
    "atr_14_pct",

    # Candlestick and price action
    "intraday_range_pct",
    "candle_body_pct",
    "close_location",
    "overnight_gap_pct",

    # Volume
    "volume_change",
    "volume_ratio_5d",
    "volume_ratio_20d",
    "volume_volatility_20d",
]


# --------------------------------------------------
# 1. NORMALIZE YAHOO FINANCE DATA
# --------------------------------------------------

def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize Yahoo Finance OHLCV data.

    Supports normal columns and MultiIndex columns.
    The project expects data for one stock ticker.
    """

    if df is None or df.empty:
        raise ValueError("No historical stock data was returned.")

    df = df.copy()

    if isinstance(df.columns, pd.MultiIndex):

        selected_level = None

        for level in range(df.columns.nlevels):

            values = {
                str(value).strip()
                for value in df.columns.get_level_values(level)
            }

            if {"Close", "Volume"}.issubset(values):
                selected_level = level
                break

        if selected_level is None:
            raise ValueError(
                "Could not identify OHLCV columns in "
                "Yahoo Finance MultiIndex data."
            )

        df.columns = df.columns.get_level_values(selected_level)

    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    if df.columns.duplicated().any():
        duplicates = df.columns[
            df.columns.duplicated()
        ].tolist()

        raise ValueError(
            f"Duplicate stock-data columns detected: {duplicates}"
        )

    return df


# --------------------------------------------------
# 2. SAFE NUMERIC DIVISION
# --------------------------------------------------

def _safe_divide(
    numerator: pd.Series,
    denominator: pd.Series
) -> pd.Series:
    """Divide two series while preventing division by zero."""

    denominator = denominator.replace(0, np.nan)

    return numerator / denominator


# --------------------------------------------------
# 3. RSI CALCULATION
# --------------------------------------------------

def _calculate_rsi(
    close: pd.Series,
    period: int = 14
) -> pd.Series:
    """
    Calculate RSI using Wilder-style exponential smoothing.
    """

    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    average_gain = gain.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

    average_loss = loss.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

    rs = _safe_divide(
        average_gain,
        average_loss
    )

    rsi = 100 - (100 / (1 + rs))

    rsi = rsi.mask(
        (average_gain > 0) & (average_loss == 0),
        100
    )

    rsi = rsi.mask(
        (average_gain == 0) & (average_loss > 0),
        0
    )

    rsi = rsi.mask(
        (average_gain == 0) & (average_loss == 0),
        50
    )

    return rsi.clip(0, 100)


# --------------------------------------------------
# 4. FEATURE ENGINEERING
# --------------------------------------------------

def add_features(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Generate 34 technical and price-action features.

    Required:
        Close
        Volume

    Optional:
        Open
        High
        Low

    Target:
        1 = Next session closing price is higher.
        0 = Next session closing price is not higher.

    All features at row t use information available at
    the end of session t. The target uses session t+1.
    """

    # --------------------------------------------------
    # INPUT VALIDATION
    # --------------------------------------------------

    if raw is None or raw.empty:
        raise ValueError("No historical stock data was returned.")

    df = _normalize_columns(raw)

    required_columns = {"Close", "Volume"}

    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    df = df.sort_index()

    df = df.loc[
        ~df.index.duplicated(keep="last")
    ].copy()

    # --------------------------------------------------
    # CLEAN OHLCV DATA
    # --------------------------------------------------

    for column in ["Open", "High", "Low", "Close", "Volume"]:

        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    close = df["Close"].replace(
        [np.inf, -np.inf],
        np.nan
    )

    volume = df["Volume"].replace(
        [np.inf, -np.inf],
        np.nan
    )

    close = close.where(close > 0)
    volume = volume.where(volume >= 0)

    # If OHLC fields are unavailable, use Close as a
    # fallback. This keeps the function usable with
    # datasets that contain only Close and Volume.
    open_price = df["Open"] if "Open" in df.columns else close
    high = df["High"] if "High" in df.columns else close
    low = df["Low"] if "Low" in df.columns else close

    open_price = open_price.where(open_price > 0)
    high = high.where(high > 0)
    low = low.where(low > 0)

    # Reject inconsistent OHLC observations.
    high = high.where(
        high >= pd.concat(
            [open_price, close, low],
            axis=1
        ).max(axis=1)
    )

    low = low.where(
        low <= pd.concat(
            [open_price, close, high],
            axis=1
        ).min(axis=1)
    )

    df["Open"] = open_price
    df["High"] = high
    df["Low"] = low
    df["Close"] = close
    df["Volume"] = volume

    # --------------------------------------------------
    # FEATURE 1-6: PRICE MOMENTUM
    # --------------------------------------------------

    for period in [1, 2, 3, 5, 10, 20]:

        df[f"return_{period}d"] = close.pct_change(
            periods=period,
            fill_method=None
        )

    # --------------------------------------------------
    # FEATURE 7-11: SIMPLE MOVING AVERAGE RATIOS
    # --------------------------------------------------

    for period in [5, 10, 20, 50, 100]:

        sma = close.rolling(
            window=period,
            min_periods=period
        ).mean()

        df[f"sma_{period}_ratio"] = (
            _safe_divide(close, sma) - 1
        )

    # --------------------------------------------------
    # FEATURE 12-14: EXPONENTIAL MOVING AVERAGES
    # --------------------------------------------------

    for period in [12, 26, 50]:

        ema = close.ewm(
            span=period,
            adjust=False,
            min_periods=period
        ).mean()

        df[f"ema_{period}_ratio"] = (
            _safe_divide(close, ema) - 1
        )

    # --------------------------------------------------
    # FEATURE 15-17: HISTORICAL VOLATILITY
    # --------------------------------------------------

    daily_return = close.pct_change(
        fill_method=None
    )

    for period in [5, 10, 20]:

        df[f"volatility_{period}d"] = (
            daily_return.rolling(
                window=period,
                min_periods=period
            ).std()
        )

    # --------------------------------------------------
    # FEATURE 18-20: RSI
    # --------------------------------------------------

    for period in [7, 14, 21]:

        df[f"rsi_{period}"] = _calculate_rsi(
            close,
            period=period
        )

    # --------------------------------------------------
    # FEATURE 21-23: MACD
    # --------------------------------------------------

    ema12 = close.ewm(
        span=12,
        adjust=False,
        min_periods=12
    ).mean()

    ema26 = close.ewm(
        span=26,
        adjust=False,
        min_periods=26
    ).mean()

    macd = ema12 - ema26

    macd_signal = macd.ewm(
        span=9,
        adjust=False,
        min_periods=9
    ).mean()

    macd_histogram = macd - macd_signal

    # Normalize by price to make the features more
    # comparable across different price levels.
    df["macd_pct"] = _safe_divide(macd, close)
    df["macd_signal_pct"] = _safe_divide(
        macd_signal,
        close
    )
    df["macd_hist_pct"] = _safe_divide(
        macd_histogram,
        close
    )

    # --------------------------------------------------
    # FEATURE 24-25: BOLLINGER BANDS
    # --------------------------------------------------

    bb_middle = close.rolling(
        window=20,
        min_periods=20
    ).mean()

    bb_std = close.rolling(
        window=20,
        min_periods=20
    ).std()

    bb_upper = bb_middle + (2 * bb_std)
    bb_lower = bb_middle - (2 * bb_std)

    df["bb_position"] = _safe_divide(
        close - bb_lower,
        bb_upper - bb_lower
    )

    df["bb_width"] = _safe_divide(
        bb_upper - bb_lower,
        bb_middle
    )

    # --------------------------------------------------
    # FEATURE 26: AVERAGE TRUE RANGE
    # --------------------------------------------------

    previous_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    atr14 = true_range.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    df["atr_14_pct"] = _safe_divide(
        atr14,
        close
    )

    # --------------------------------------------------
    # FEATURE 27-30: CANDLESTICK AND PRICE ACTION
    # --------------------------------------------------

    df["intraday_range_pct"] = _safe_divide(
        high - low,
        close
    )

    df["candle_body_pct"] = _safe_divide(
        close - open_price,
        open_price
    )

    df["close_location"] = _safe_divide(
        close - low,
        high - low
    )

    df["overnight_gap_pct"] = _safe_divide(
        open_price - previous_close,
        previous_close
    )

    # --------------------------------------------------
    # FEATURE 31-34: VOLUME ANALYSIS
    # --------------------------------------------------

    df["volume_change"] = volume.pct_change(
        fill_method=None
    )

    volume_average_5 = volume.rolling(
        window=5,
        min_periods=5
    ).mean()

    volume_average_20 = volume.rolling(
        window=20,
        min_periods=20
    ).mean()

    df["volume_ratio_5d"] = (
        _safe_divide(volume, volume_average_5) - 1
    )

    df["volume_ratio_20d"] = (
        _safe_divide(volume, volume_average_20) - 1
    )

    volume_return = volume.pct_change(
        fill_method=None
    )

    df["volume_volatility_20d"] = (
        volume_return.rolling(
            window=20,
            min_periods=20
        ).std()
    )

    # --------------------------------------------------
    # FINAL FEATURE CLEANING
    # --------------------------------------------------

    df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].replace(
        [np.inf, -np.inf],
        np.nan
    )

    # --------------------------------------------------
    # TARGET VARIABLE
    # --------------------------------------------------

    next_close = close.shift(-1)

    target = (next_close > close).astype(float)

    # The last observation has no known next-session price.
    target = target.where(
        next_close.notna() & close.notna(),
        np.nan
    )

    df["target"] = target

    return df
