
from datetime import datetime, timezone
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET
import re

import yfinance as yf

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.config import TICKER, CORS_ORIGINS
from app.ml.predict import predict_direction
from app.nlp.assistant import assistant, answer_general


# ==========================================================
# 1. FASTAPI APPLICATION
# ==========================================================

app = FastAPI(
    title="Reliance StockSense AI API",
    description=(
        "Reliance Industries StockSense AI chatbot "
        "using NLP, machine learning, historical market "
        "analysis, technical indicators and news retrieval."
    ),
    version="3.0.0"
)


# ==========================================================
# 2. CORS CONFIGURATION
# ==========================================================

allowed_origins = list(set([
    *CORS_ORIGINS,
    "http://127.0.0.1:5173",
    "http://localhost:5173"
]))

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================================
# 3. REQUEST MODEL
# ==========================================================

class ChatRequest(BaseModel):

    message: str = Field(
        min_length=1,
        max_length=1000
    )


# ==========================================================
# 4. REFERENCE SOURCES
# ==========================================================

REFERENCE_SOURCES = {

    "reliance": {
        "title": "Reliance Industries Official Website",
        "url": "https://www.ril.com/",
        "publisher": "Reliance Industries",
        "type": "official"
    },

    "investors": {
        "title": "Reliance Investor Relations",
        "url": "https://www.ril.com/investors",
        "publisher": "Reliance Industries",
        "type": "official"
    },

    "nse": {
        "title": "Reliance Industries - NSE",
        "url": (
            "https://www.nseindia.com/get-quotes/equity"
            "?symbol=RELIANCE"
        ),
        "publisher": "National Stock Exchange of India",
        "type": "market_data"
    },

    "bse": {
        "title": "Reliance Industries - BSE",
        "url": (
            "https://www.bseindia.com/stock-share-price/"
            "reliance-industries-ltd/reliance/500325/"
        ),
        "publisher": "BSE India",
        "type": "market_data"
    },

    "yahoo": {
        "title": "Reliance Industries Stock Data",
        "url": "https://finance.yahoo.com/quote/RELIANCE.NS/",
        "publisher": "Yahoo Finance",
        "type": "market_data"
    },

    "sebi": {
        "title": "SEBI Official Website",
        "url": "https://www.sebi.gov.in/",
        "publisher": "Securities and Exchange Board of India",
        "type": "regulatory"
    },

    "rsi": {
        "title": "Relative Strength Index Explained",
        "url": (
            "https://www.investopedia.com/terms/r/rsi.asp"
        ),
        "publisher": "Investopedia",
        "type": "educational"
    },

    "macd": {
        "title": "MACD Explained",
        "url": (
            "https://www.investopedia.com/terms/m/macd.asp"
        ),
        "publisher": "Investopedia",
        "type": "educational"
    },

    "moving_average": {
        "title": "Moving Averages Explained",
        "url": (
            "https://www.investopedia.com/terms/m/movingaverage.asp"
        ),
        "publisher": "Investopedia",
        "type": "educational"
    }
}


def get_sources(*names):

    """
    Returns structured source information for the frontend.
    """

    result = []

    for name in names:

        source = REFERENCE_SOURCES.get(name)

        if source and source not in result:
            result.append(source.copy())

    return result


# ==========================================================
# 5. ROOT ENDPOINT
# ==========================================================

@app.get("/")
def root():

    return {
        "message": "Reliance StockSense AI API is running",
        "ticker": TICKER,
        "version": "3.0.0",
        "features": [
            "NLP intent classification",
            "Machine learning predictions",
            "Historical stock analysis",
            "Technical indicators",
            "Company information",
            "News retrieval",
            "Reference links"
        ]
    }


# ==========================================================
# 6. HEALTH CHECK
# ==========================================================

@app.get("/api/health")
def health():

    return {
        "status": "ok",
        "time": datetime.now(timezone.utc).isoformat()
    }


# ==========================================================
# 7. NORMALIZE YAHOO FINANCE DATA
# ==========================================================

def normalize_market_data(frame):

    """
    Supports common yfinance MultiIndex layouts.

    For example:
        ('Price', 'Ticker')
        ('Ticker', 'Price')

    Selects the level containing the OHLC column names.
    """

    if frame is None or frame.empty:

        raise RuntimeError(
            "No stock market data was returned."
        )

    frame = frame.copy()

    if getattr(frame.columns, "nlevels", 1) > 1:

        required = {
            "Open",
            "High",
            "Low",
            "Close"
        }

        selected_level = None

        for level in range(frame.columns.nlevels):

            values = set(
                str(value)
                for value in frame.columns.get_level_values(level)
            )

            if required.issubset(values):

                selected_level = level
                break

        if selected_level is None:

            raise RuntimeError(
                "Unable to identify OHLC columns in Yahoo Finance data."
            )

        frame.columns = frame.columns.get_level_values(
            selected_level
        )

    frame.columns = [
        str(column).strip()
        for column in frame.columns
    ]

    required_columns = [
        "Open",
        "High",
        "Low",
        "Close"
    ]

    for column in required_columns:

        if column not in frame.columns:

            raise RuntimeError(
                f"Required market-data column is missing: {column}"
            )

    frame = frame.dropna(subset=["Close"])

    if frame.empty:

        raise RuntimeError(
            "No valid closing prices were returned."
        )

    return frame


# ==========================================================
# 8. FETCH HISTORICAL STOCK DATA
# ==========================================================

def fetch_history(days=30):

    """
    Fetches historical daily market data.

    'days' represents the number of trading sessions
    returned, not calendar days.

    Additional history is downloaded to ensure that
    sufficient trading records are available.
    """

    try:

        days = max(
            1,
            min(int(days), 1500)
        )

        if days <= 5:
            period = "1mo"

        elif days <= 30:
            period = "3mo"

        elif days <= 90:
            period = "6mo"

        elif days <= 180:
            period = "1y"

        elif days <= 365:
            period = "2y"

        elif days <= 730:
            period = "5y"

        else:
            period = "max"

        frame = yf.download(
            TICKER,
            period=period,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=False
        )

        frame = normalize_market_data(frame)

        return frame.tail(days)

    except HTTPException:
        raise

    except Exception as exc:

        raise HTTPException(
            status_code=502,
            detail=(
                "Unable to retrieve historical stock data. "
                f"Please check your internet connection and retry. "
                f"Details: {str(exc)}"
            )
        )


# ==========================================================
# 9. LATEST STOCK PRICE
# ==========================================================

@app.get("/api/stock/latest")
def latest_stock():

    try:

        frame = fetch_history(5)

        latest = frame.iloc[-1]

        return {

            "ticker": TICKER,

            "date": str(
                frame.index[-1].date()
            ),

            "close": round(
                float(latest["Close"]),
                2
            ),

            "open": round(
                float(latest["Open"]),
                2
            ),

            "high": round(
                float(latest["High"]),
                2
            ),

            "low": round(
                float(latest["Low"]),
                2
            ),

            "volume": int(
                latest["Volume"]
            ) if "Volume" in frame.columns
            and latest["Volume"] == latest["Volume"]
            else None,

            "currency": "INR",

            "source": "Yahoo Finance via yfinance",

            "note": (
                "Latest available daily market record. "
                "This may not represent a real-time quote."
            )
        }

    except HTTPException:
        raise

    except Exception as exc:

        raise HTTPException(
            status_code=502,
            detail=f"Market data unavailable: {str(exc)}"
        )


# ==========================================================
# 10. NLP ENTITY EXTRACTION
# ==========================================================

def get_entities(message):

    try:

        return assistant.extract_entities(message)

    except (AttributeError, TypeError):

        return {}


def get_requested_days(message, default=30):

    entities = get_entities(message)

    try:

        days = int(
            entities.get("period_days") or default
        )

        return max(
            1,
            min(days, 1500)
        )

    except (TypeError, ValueError):

        return default


# ==========================================================
# 11. HISTORICAL STOCK ANALYSIS
# ==========================================================

def historical_analysis(message, intent):

    days = get_requested_days(
        message,
        default=30
    )

    frame = fetch_history(days)

    if frame.empty:

        raise HTTPException(
            status_code=404,
            detail="No historical stock data is available."
        )

    records = []

    if intent == "historical_low":

        value = float(
            frame["Low"].min()
        )

        date = str(
            frame["Low"].idxmin().date()
        )

        metric = "lowest_intraday_price"

        reply = (
            f"The lowest intraday price of {TICKER} "
            f"over the latest {len(frame)} trading sessions "
            f"was ₹{value:.2f}, recorded on {date}."
        )

    elif intent == "historical_high":

        value = float(
            frame["High"].max()
        )

        date = str(
            frame["High"].idxmax().date()
        )

        metric = "highest_intraday_price"

        reply = (
            f"The highest intraday price of {TICKER} "
            f"over the latest {len(frame)} trading sessions "
            f"was ₹{value:.2f}, recorded on {date}."
        )

    elif intent == "historical_average":

        value = float(
            frame["Close"].mean()
        )

        date = None

        metric = "average_closing_price"

        reply = (
            f"The average daily closing price of {TICKER} "
            f"over the latest {len(frame)} trading sessions "
            f"was ₹{value:.2f}."
        )

    else:

        for index, row in frame.iterrows():

            records.append({

                "date": str(index.date()),

                "open": round(
                    float(row["Open"]), 2
                ),

                "high": round(
                    float(row["High"]), 2
                ),

                "low": round(
                    float(row["Low"]), 2
                ),

                "close": round(
                    float(row["Close"]), 2
                )
            })

        latest = records[-1]

        value = None
        date = None

        metric = "historical_ohlc_data"

        reply = (
            f"I retrieved {len(records)} daily trading records "
            f"for {TICKER}. The latest available record is dated "
            f"{latest['date']}, with a closing price of "
            f"₹{latest['close']:.2f}."
        )

    return {

        "reply": reply,

        "data": {

            "ticker": TICKER,

            "metric": metric,

            "value": round(value, 2)
            if value is not None else None,

            "date": date,

            "trading_sessions": len(frame),

            "records": records
            if intent == "historical_data" else None,

            "currency": "INR",

            "source": "Yahoo Finance via yfinance"
        }
    }


# ==========================================================
# 12. PRICE CHANGE ANALYSIS
# ==========================================================

def calculate_price_change(message):

    days = get_requested_days(
        message,
        default=5
    )

    frame = fetch_history(days)

    if len(frame) < 2:

        raise HTTPException(
            status_code=404,
            detail=(
                "Not enough historical data "
                "to calculate price change."
            )
        )

    first_close = float(
        frame["Close"].iloc[0]
    )

    latest_close = float(
        frame["Close"].iloc[-1]
    )

    change = latest_close - first_close

    percentage = (
        change / first_close * 100
        if first_close != 0
        else 0
    )

    direction = (

        "increased" if change > 0

        else "decreased" if change < 0

        else "remained unchanged"
    )

    reply = (

        f"{TICKER}'s closing price {direction} by "

        f"₹{abs(change):.2f} "
        f"({abs(percentage):.2f}%) "

        f"over the selected {len(frame)} trading sessions. "

        f"It moved from ₹{first_close:.2f} "
        f"to ₹{latest_close:.2f}."
    )

    return {

        "reply": reply,

        "data": {

            "ticker": TICKER,

            "starting_close": round(first_close, 2),

            "latest_close": round(latest_close, 2),

            "absolute_change": round(change, 2),

            "percentage_change": round(percentage, 2),

            "trading_sessions": len(frame),

            "source": "Yahoo Finance via yfinance"
        }
    }


# ==========================================================
# 13. TECHNICAL INDICATORS
# ==========================================================

def calculate_technical_indicators(message):

    entities = get_entities(message)

    # Download sufficient history for the 200-day SMA.

    frame = fetch_history(300)

    close = frame["Close"]

    if len(close) < 30:

        raise HTTPException(
            status_code=404,
            detail=(
                "Insufficient historical data "
                "to calculate technical indicators."
            )
        )

    # ------------------------------------------------------
    # RSI - RELATIVE STRENGTH INDEX
    # ------------------------------------------------------

    delta = close.diff()

    gain = delta.clip(lower=0)

    loss = -delta.clip(upper=0)

    average_gain = gain.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    average_loss = loss.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    relative_strength = (
        average_gain / average_loss.replace(0, float("nan"))
    )

    rsi = 100 - (
        100 / (1 + relative_strength)
    )

    rsi = rsi.mask(
        (average_loss == 0) & (average_gain > 0),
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

    # ------------------------------------------------------
    # MACD
    # ------------------------------------------------------

    ema_12 = close.ewm(
        span=12,
        adjust=False
    ).mean()

    ema_26 = close.ewm(
        span=26,
        adjust=False
    ).mean()

    macd_line = ema_12 - ema_26

    signal_line = macd_line.ewm(
        span=9,
        adjust=False
    ).mean()

    macd_histogram = (
        macd_line - signal_line
    )

    # ------------------------------------------------------
    # MOVING AVERAGES
    # ------------------------------------------------------

    sma_20 = close.rolling(
        window=20
    ).mean()

    sma_50 = close.rolling(
        window=50
    ).mean()

    sma_200 = close.rolling(
        window=200
    ).mean()

    ema_20 = close.ewm(
        span=20,
        adjust=False
    ).mean()

    ema_50 = close.ewm(
        span=50,
        adjust=False
    ).mean()

    latest = {

        "close": float(close.iloc[-1]),

        "rsi_14": float(rsi.iloc[-1]),

        "macd": float(macd_line.iloc[-1]),

        "macd_signal": float(signal_line.iloc[-1]),

        "macd_histogram": float(macd_histogram.iloc[-1]),

        "sma_20": float(sma_20.iloc[-1]),

        "sma_50": float(sma_50.iloc[-1]),

        "sma_200": float(sma_200.iloc[-1])
        if not sma_200.iloc[-1] != sma_200.iloc[-1]
        else None,

        "ema_20": float(ema_20.iloc[-1]),

        "ema_50": float(ema_50.iloc[-1])
    }

    # ------------------------------------------------------
    # SELECT INDICATOR
    # ------------------------------------------------------

    text = message.lower()

    indicator = str(
        entities.get("indicator") or ""
    ).lower()

    selected = "Technical indicators"

    selected_value = None

    interpretation = (
        "The available technical indicator values "
        "are included in the returned data."
    )

    if "rsi" in text or indicator == "rsi":

        selected = "RSI (14)"

        selected_value = latest["rsi_14"]

        if selected_value >= 70:

            interpretation = (
                "RSI is in the commonly used overbought zone. "
                "This does not independently establish that "
                "the stock must fall."
            )

        elif selected_value <= 30:

            interpretation = (
                "RSI is in the commonly used oversold zone. "
                "This does not independently establish that "
                "the stock must rise."
            )

        else:

            interpretation = (
                "RSI is between the commonly used 30 and 70 "
                "levels."
            )

    elif "macd" in text or indicator == "macd":

        selected = "MACD"

        selected_value = latest["macd"]

        if latest["macd"] > latest["macd_signal"]:

            interpretation = (
                "The MACD line is above its signal line, "
                "which can indicate positive momentum."
            )

        elif latest["macd"] < latest["macd_signal"]:

            interpretation = (
                "The MACD line is below its signal line, "
                "which can indicate negative momentum."
            )

        else:

            interpretation = (
                "The MACD line is equal to its signal line."
            )

    elif "200" in text:

        selected = "SMA (200)"

        selected_value = latest["sma_200"]

        if selected_value is None:

            interpretation = (
                "There is insufficient data to calculate "
                "the 200-day simple moving average."
            )

        else:

            interpretation = (
                "The 200-day SMA represents the average "
                "closing price over 200 trading sessions."
            )

    elif "50" in text and (
        "sma" in text or "moving average" in text
    ):

        selected = "SMA (50)"

        selected_value = latest["sma_50"]

        interpretation = (
            "The 50-day SMA represents the average closing "
            "price over 50 trading sessions."
        )

    elif "sma" in text or "simple moving average" in text:

        selected = "SMA (20)"

        selected_value = latest["sma_20"]

        interpretation = (
            "The 20-day SMA represents the average closing "
            "price over 20 trading sessions."
        )

    elif "ema" in text or "exponential moving average" in text:

        selected = "EMA (20)"

        selected_value = latest["ema_20"]

        interpretation = (
            "The 20-day EMA gives greater weight to recent "
            "closing prices."
        )

    # ------------------------------------------------------
    # RESPONSE
    # ------------------------------------------------------

    if selected_value is not None:

        reply = (

            f"Technical analysis for {TICKER}, based on "
            f"the latest available daily data: "

            f"{selected} = {selected_value:.2f}. "

            f"{interpretation} "

            "Technical indicators describe historical "
            "price momentum and trends; they do not "
            "guarantee future stock movements."
        )

    else:

        reply = (

            f"Technical indicators for {TICKER} have been "
            f"calculated where sufficient historical data "
            f"is available. {interpretation}"
        )

    return {

        "reply": reply,

        "data": {

            "ticker": TICKER,

            "date": str(
                frame.index[-1].date()
            ),

            "indicators": latest,

            "selected_indicator": selected,

            "selected_value": selected_value,

            "interpretation": interpretation,

            "source": "Yahoo Finance via yfinance"
        }
    }


# ==========================================================
# 14. COMPANY NEWS RETRIEVAL
# ==========================================================

def fetch_reliance_news(limit=8):

    """
    Retrieves recent Reliance-related headlines through
    Google News RSS.

    This is an external news feed, not an independent
    verification of the claims in each article.
    """

    query = urlencode({

        "q": "Reliance Industries India when:7d",

        "hl": "en-IN",

        "gl": "IN",

        "ceid": "IN:en"
    })

    url = (
        "https://news.google.com/rss/search?"
        + query
    )

    request = Request(

        url,

        headers={
            "User-Agent": "Mozilla/5.0 StockSenseAI/1.0"
        }
    )

    with urlopen(request, timeout=12) as response:

        xml_data = response.read()

    root = ET.fromstring(xml_data)

    items = root.findall(".//item")

    news = []

    for item in items[:limit]:

        title = item.findtext(
            "title",
            default=""
        )

        article_url = item.findtext(
            "link",
            default=""
        )

        published = item.findtext(
            "pubDate",
            default=""
        )

        source_element = item.find("source")

        publisher = (
            source_element.text
            if source_element is not None
            else "Google News"
        )

        if not title or not article_url:
            continue

        news.append({

            "title": title,

            "url": article_url,

            "publisher": publisher,

            "published": published,

            "source": "Google News RSS"
        })

    return news


def company_news_response():

    sources = get_sources(
        "investors",
        "nse",
        "bse",
        "reliance"
    )

    try:

        news = fetch_reliance_news()

        if not news:

            return {

                "reply": (
                    "I could not retrieve recent Reliance "
                    "headlines from the news feed. "
                    "You can check the official Reliance "
                    "investor relations page and stock-exchange "
                    "announcements using the reference links."
                ),

                "data": {
                    "news": [],
                    "source": "Google News RSS"
                },

                "sources": sources
            }

        lines = [

            "Here are recent Reliance Industries-related "
            "headlines retrieved from Google News RSS:\n"
        ]

        for index, item in enumerate(news, start=1):

            lines.append(

                f"{index}. {item['title']}\n"
                f"Publisher: {item['publisher']}\n"
                f"Published: {item['published']}\n"
                f"Article: {item['url']}\n"
            )

        lines.append(

            "These are third-party news-feed results. "
            "Please open the original articles and official "
            "company disclosures to verify the information. "
            "A headline alone does not establish its effect "
            "on Reliance's share price."
        )

        article_sources = [

            {
                "title": item["title"],

                "url": item["url"],

                "publisher": item["publisher"],

                "type": "news"
            }

            for item in news
        ]

        return {

            "reply": "\n".join(lines),

            "data": {
                "news": news,
                "source": "Google News RSS"
            },

            "sources": article_sources + sources
        }

    except Exception:

        return {

            "reply": (

                "I could not retrieve the latest news feed "
                "at the moment. This may be due to network "
                "restrictions or temporary feed unavailability.\n\n"

                "You can still check the official Reliance "
                "investor relations page and NSE/BSE disclosures "
                "using the reference links."
            ),

            "data": {
                "news": [],
                "source": "News feed temporarily unavailable"
            },

            "sources": sources
        }


# ==========================================================
# 15. PREDICTION RESPONSE
# ==========================================================

def prediction_response():

    try:

        result = predict_direction()

        direction = result["predicted_direction"]

        probability = float(
            result["model_probability"]
        )

        reply = (

            f"The machine-learning model's next-session "
            f"estimate for {result['ticker']} is "
            f"{direction}.\n\n"

            f"Model output score: {probability:.1%}\n"

            f"Data date: {result['as_of']}\n"

            f"Model: {result['model']}\n\n"

            "Important: This score is produced by the "
            "trained model. It should not automatically "
            "be interpreted as a calibrated probability "
            "of a profitable trade or a guaranteed "
            "probability that the stock will move in "
            "that direction.\n\n"

            "Actual market movements can differ because "
            "of company announcements, news, market "
            "sentiment and economic conditions."
        )

        return {

            "reply": reply,

            "data": result,

            "sources": get_sources(
                "yahoo",
                "nse",
                "bse"
            )
        }

    except Exception as exc:

        raise HTTPException(

            status_code=503,

            detail=(
                "The prediction model could not generate "
                f"a result. Please verify the trained model "
                f"and its feature configuration. Details: {str(exc)}"
            )
        )


# ==========================================================
# 16. MAIN CHATBOT ENDPOINT
# ==========================================================

@app.post("/api/chat")
def chat(request: ChatRequest):

    try:

        message = request.message.strip()

        if not message:

            raise HTTPException(
                status_code=422,
                detail="Please enter a question."
            )

        # --------------------------------------------------
        # NLP CLASSIFICATION
        # --------------------------------------------------

        intent, confidence = assistant.classify(message)

        response_data = None

        sources = []

        # --------------------------------------------------
        # INTENT 1: PREDICTION
        # --------------------------------------------------

        if intent == "prediction":

            result = prediction_response()

            reply = result["reply"]

            response_data = result["data"]

            sources = result["sources"]

        # --------------------------------------------------
        # INTENT 2: MULTI-DAY FORECAST
        # --------------------------------------------------

        elif intent in [
            "seven_day_forecast",
            "thirty_day_forecast"
        ]:

            horizon = (
                "seven-day"
                if intent == "seven_day_forecast"
                else "thirty-day"
            )

            reply = (

                f"The currently integrated ML model supports "
                f"a next-trading-session direction estimate only.\n\n"

                f"It does not yet provide a separately trained "
                f"and validated {horizon} forecast.\n\n"

                "I will not present a next-session estimate "
                "as a multi-day prediction."
            )

            sources = get_sources(
                "yahoo",
                "nse"
            )

        # --------------------------------------------------
        # INTENT 3: LATEST STOCK PRICE
        # --------------------------------------------------

        elif intent == "stock_price":

            data = latest_stock()

            reply = (

                f"The latest available daily closing price "
                f"for {TICKER} is ₹{data['close']:.2f} "
                f"on {data['date']}.\n\n"

                f"Opening price: ₹{data['open']:.2f}\n"

                f"Day's high: ₹{data['high']:.2f}\n"

                f"Day's low: ₹{data['low']:.2f}\n\n"

                "This is the latest available daily market "
                "record, not necessarily a live market quote."
            )

            response_data = data

            sources = get_sources(
                "yahoo",
                "nse",
                "bse"
            )

        # --------------------------------------------------
        # INTENTS 4-7: HISTORICAL ANALYSIS
        # --------------------------------------------------

        elif intent in [

            "historical_low",

            "historical_high",

            "historical_average",

            "historical_data"
        ]:

            result = historical_analysis(
                message,
                intent
            )

            reply = result["reply"]

            response_data = result["data"]

            sources = get_sources(
                "yahoo",
                "nse"
            )

        # --------------------------------------------------
        # INTENT 8: PRICE CHANGE
        # --------------------------------------------------

        elif intent == "price_change":

            result = calculate_price_change(message)

            reply = result["reply"]

            response_data = result["data"]

            sources = get_sources(
                "yahoo",
                "nse"
            )

        # --------------------------------------------------
        # INTENT 9: TECHNICAL CALCULATIONS
        # --------------------------------------------------

        elif intent in [

            "technical_calculation",

            "technical_indicator"
        ]:

            result = calculate_technical_indicators(
                message
            )

            reply = result["reply"]

            response_data = result["data"]

            sources = get_sources(
                "yahoo",
                "rsi",
                "macd",
                "moving_average"
            )

        # --------------------------------------------------
        # INTENT 10: COMPANY NEWS
        # --------------------------------------------------

        elif intent == "company_news":

            result = company_news_response()

            reply = result["reply"]

            response_data = result["data"]

            sources = result["sources"]

        # --------------------------------------------------
        # INTENT 11: COMPANY INFORMATION
        # --------------------------------------------------

        elif intent == "company_info":

            reply = answer_general(intent)

            sources = get_sources(
                "reliance",
                "investors",
                "nse",
                "bse"
            )

        # --------------------------------------------------
        # INTENT 12: TECHNICAL EXPLANATION
        # --------------------------------------------------

        elif intent == "technical_explanation":

            reply = answer_general(intent)

            sources = get_sources(
                "rsi",
                "macd",
                "moving_average"
            )

        # --------------------------------------------------
        # INTENT 13: MARKET CONCEPTS
        # --------------------------------------------------

        elif intent == "market_concept":

            reply = answer_general(intent)

            sources = get_sources(
                "sebi"
            )

        # --------------------------------------------------
        # INTENT 14: MODEL INFORMATION
        # --------------------------------------------------

        elif intent == "model_information":

            reply = answer_general(intent)

        # --------------------------------------------------
        # INTENTS 15-17: GENERAL RESPONSES
        # --------------------------------------------------

        else:

            reply = answer_general(intent)

        # --------------------------------------------------
        # FINAL API RESPONSE
        # --------------------------------------------------

        return {

            "intent": intent,

            "intent_confidence": round(
                float(confidence),
                3
            ),

            "confidence_note": (
                "Intent-routing score, not a calibrated "
                "probability that the answer is correct."
            ),

            "reply": reply,

            "data": response_data,

            "sources": sources
        }

    except HTTPException:

        raise

    except Exception as exc:

        raise HTTPException(

            status_code=500,

            detail=(
                "Chat processing failed. "
                f"Details: {str(exc)}"
            )
        )
