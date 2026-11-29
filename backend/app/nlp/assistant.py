
import json
import re
from pathlib import Path
from typing import Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


INTENTS_PATH = Path(__file__).with_name("intents.json")


class IntentAssistant:
    """
    Hybrid NLP assistant for Reliance StockSense AI.

    Features:
    1. Text normalization
    2. Rule-based intent recognition
    3. TF-IDF feature extraction
    4. Logistic Regression classification
    5. Entity extraction
    6. Historical-period extraction
    7. Forecast-horizon detection

    Compatibility:
    - classify() returns (intent, confidence)
    - extract_entities() returns a dictionary
    """

    def __init__(self):

        if not INTENTS_PATH.exists():
            raise FileNotFoundError(
                f"Intent training file not found: {INTENTS_PATH}"
            )

        try:
            data = json.loads(
                INTENTS_PATH.read_text(encoding="utf-8")
            )
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in {INTENTS_PATH}: {exc}"
            ) from exc

        if not isinstance(data, dict) or not data:
            raise ValueError(
                "intents.json must contain a non-empty JSON object."
            )

        examples = []
        labels = []

        for intent, phrases in data.items():

            if not isinstance(phrases, list):
                continue

            for phrase in phrases:

                if isinstance(phrase, str) and phrase.strip():

                    normalized = self.normalize(phrase)

                    if normalized:
                        examples.append(normalized)
                        labels.append(intent)

        if not examples:
            raise ValueError(
                "No valid training phrases were found in intents.json."
            )

        if len(set(labels)) < 2:
            raise ValueError(
                "At least two different intent categories are required."
            )

        # TF-IDF feature extraction
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            strip_accents="unicode",
            lowercase=True,
            sublinear_tf=True,
            max_features=12000,
            min_df=1,
            token_pattern=r"(?u)\b\w+\b",
        )

        matrix = self.vectorizer.fit_transform(examples)

        # Logistic Regression classifier
        self.classifier = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            C=2.0,
            solver="lbfgs",
            random_state=42,
        )

        self.classifier.fit(matrix, labels)

        self.minimum_confidence = 0.30
        self.training_examples_count = len(examples)
        self.intent_categories = sorted(set(labels))

        print(
            f"NLP assistant loaded: {len(examples)} training examples, "
            f"{len(self.intent_categories)} intent categories."
        )

    # ==================================================
    # 1. TEXT NORMALIZATION
    # ==================================================

    def normalize(self, message: str) -> str:
        """
        Normalize messages before classification.
        """

        if not isinstance(message, str):
            return ""

        text = message.lower().strip()

        replacements = {
            r"\br\.i\.l\.?\b": "reliance",
            r"\bril\b": "reliance",
            r"\breliance ind\b": "reliance industries",

            r"\btomorow\b": "tomorrow",
            r"\btommorow\b": "tomorrow",
            r"\byesturday\b": "yesterday",

            r"\bpredictn\b": "prediction",
            r"\bpredikt\b": "predict",
            r"\bpredicton\b": "prediction",

            r"\bstoks\b": "stocks",
            r"\bstockes\b": "stocks",
            r"\bshar price\b": "share price",
            r"\bshare prise\b": "share price",

            r"\bmacd indicator\b": "macd",
            r"\brsi indicator\b": "rsi",

            r"\bmov avg\b": "moving average",
            r"\bmov\.? average\b": "moving average",

            r"\bavg price\b": "average price",
            r"\bavg\b": "average",

            r"\bcmp price\b": "current market price",
            r"\bcmp\b": "current market price",

            r"\bcompany's\b": "company",
            r"\bcompany’s\b": "company",

            r"\bsharemarket\b": "share market",
            r"\bstockmarket\b": "stock market",

            r"\bpls\b": "please",
            r"\bplz\b": "please",
            r"\bthx\b": "thanks",
        }

        for pattern, replacement in replacements.items():
            text = re.sub(pattern, replacement, text)

        text = re.sub(r"\s+", " ", text)

        return text.strip()

    # ==================================================
    # 2. HELPER METHODS
    # ==================================================

    @staticmethod
    def contains_any(text: str, phrases: list) -> bool:
        return any(phrase in text for phrase in phrases)

    @staticmethod
    def has_word(text: str, words: list) -> bool:

        return any(
            re.search(rf"\b{re.escape(word)}\b", text)
            for word in words
        )

    # ==================================================
    # 3. HISTORICAL PERIOD EXTRACTION
    # ==================================================

    @staticmethod
    def extract_period_days(text: str) -> Optional[int]:
        """
        Convert historical periods into approximate
        trading-session counts.

        Approximate conversions:
        1 week = 5 trading sessions
        1 month = 21 trading sessions
        1 year = 252 trading sessions
        """

        number_words = {
            "one": 1,
            "two": 2,
            "three": 3,
            "four": 4,
            "five": 5,
            "six": 6,
            "seven": 7,
            "eight": 8,
            "nine": 9,
            "ten": 10,
            "fifteen": 15,
            "twenty": 20,
            "thirty": 30,
            "sixty": 60,
            "ninety": 90,
        }

        number_pattern = (
            r"\b(?:last|past|previous|over|during|for)"
            r"\s+(\d+|one|two|three|four|five|six|seven|"
            r"eight|nine|ten|fifteen|twenty|thirty|"
            r"sixty|ninety)"
            r"\s+(trading\s+days?|days?|sessions?|"
            r"weeks?|months?|years?)\b"
        )

        match = re.search(number_pattern, text)

        if match:

            number_text = match.group(1)
            unit = match.group(2)

            if number_text.isdigit():
                number = int(number_text)
            else:
                number = number_words.get(number_text, 1)

            if number <= 0:
                return None

            if "year" in unit:
                return number * 252

            if "month" in unit:
                return number * 21

            if "week" in unit:
                return number * 5

            if "session" in unit or "day" in unit:
                return number

        # Common expressions without explicit numbers

        if any(
            phrase in text
            for phrase in [
                "last week",
                "past week",
                "previous week",
            ]
        ):
            return 5

        if any(
            phrase in text
            for phrase in [
                "last month",
                "past month",
                "previous month",
            ]
        ):
            return 21

        if any(
            phrase in text
            for phrase in [
                "last year",
                "past year",
                "previous year",
            ]
        ):
            return 252

        if "last fortnight" in text or "past fortnight" in text:
            return 10

        return None

    # ==================================================
    # 4. RULE-BASED INTENT CLASSIFICATION
    # ==================================================

    def rule_based_intent(self, text: str):
        """
        Identify clear user questions using deterministic rules.

        Rules are checked before the ML classifier.
        """

        if not text:
            return None

        clean_text = text.strip(" \t\r\n.!?,")

        # GREETINGS

        if re.fullmatch(
            r"(hi|hello|hey|hii|heyy|good morning|"
            r"good afternoon|good evening|good night)",
            clean_text,
        ):
            return "greeting"

        # THANKS

        if re.fullmatch(
            r"(thanks|thank you|thankyou|thx|"
            r"many thanks|thanks a lot)",
            clean_text,
        ):
            return "thanks"

        # GOODBYE

        if re.fullmatch(
            r"(bye|goodbye|see you|see you later|"
            r"talk to you later)",
            clean_text,
        ):
            return "goodbye"

        # HELP

        if self.contains_any(text, [
            "what can you do",
            "how can you help",
            "help me",
            "your capabilities",
            "what are your features",
            "what can i ask",
            "how to use this chatbot",
            "how does this chatbot work",
            "what do you know",
            "show available commands",
        ]):
            return "help"

        # COMPANY NEWS

        if self.contains_any(text, [
            "latest news",
            "recent news",
            "company news",
            "stock news",
            "latest developments",
            "recent developments",
            "news about reliance",
            "reliance news",
            "company announcement",
            "corporate announcement",
            "press release",
            "breaking news",
            "latest updates",
            "market news",
            "quarterly results",
            "financial results",
            "earnings results",
            "annual report",
            "investor presentation",
            "exchange filing",
            "nse filing",
            "bse filing",
            "news headlines",
            "latest announcement",
        ]):
            return "company_news"

        # SEVEN-DAY FORECAST

        if self.contains_any(text, [
            "next seven days",
            "next 7 days",
            "next week",
            "seven day forecast",
            "7 day forecast",
            "forecast for a week",
            "prediction for next week",
            "predict next week",
            "weekly forecast",
        ]):
            return "seven_day_forecast"

        # THIRTY-DAY FORECAST

        if self.contains_any(text, [
            "next thirty days",
            "next 30 days",
            "next month",
            "30 day forecast",
            "thirty day forecast",
            "monthly forecast",
            "prediction for next month",
            "predict next month",
            "monthly prediction",
        ]):
            return "thirty_day_forecast"

        # HISTORICAL STOCK DATA

        historical_keywords = [
            "last",
            "past",
            "previous",
            "historical",
            "history",
            "over the",
            "during the",
            "between",
            "from",
        ]

        metric_keywords = [
            "highest",
            "maximum",
            "max price",
            "peak price",
            "lowest",
            "minimum",
            "min price",
            "bottom price",
            "average",
            "mean price",
            "average closing",
            "volume",
            "historical prices",
            "price history",
            "stock history",
            "historical performance",
            "historical data",
        ]

        has_historical_context = self.contains_any(
            text, historical_keywords
        )

        has_metric = self.contains_any(
            text, metric_keywords
        )

        if has_historical_context and has_metric:

            if self.contains_any(text, [
                "lowest",
                "minimum",
                "min price",
                "bottom price",
            ]):
                return "historical_low"

            if self.contains_any(text, [
                "highest",
                "maximum",
                "max price",
                "peak price",
            ]):
                return "historical_high"

            if self.contains_any(text, [
                "average",
                "mean price",
                "average closing",
            ]):
                return "historical_average"

            return "historical_data"

        if self.contains_any(text, [
            "show historical prices",
            "show stock history",
            "historical stock data",
            "historical price data",
            "past stock performance",
            "past price performance",
            "stock performance history",
            "show price history",
        ]):
            return "historical_data"

        # PRICE CHANGE AND RETURNS

        if self.contains_any(text, [
            "percentage change",
            "percent change",
            "percentage return",
            "price change",
            "stock return",
            "share return",
            "how much has it changed",
            "how much did it increase",
            "how much did it decrease",
            "price difference",
            "change in price",
            "daily return",
            "weekly return",
            "monthly return",
        ]):
            return "price_change"

        # TECHNICAL INDICATOR CALCULATIONS

        technical_terms = [
            "rsi",
            "macd",
            "sma",
            "ema",
            "moving average",
            "overbought",
            "oversold",
            "crossover",
            "relative strength index",
        ]

        calculation_terms = [
            "current",
            "calculate",
            "calculation",
            "value",
            "latest value",
            "today's value",
            "today value",
            "what is the value",
            "show me",
            "check",
            "above 70",
            "below 30",
            "right now",
            "currently",
        ]

        if (
            self.contains_any(text, technical_terms)
            and self.contains_any(text, calculation_terms)
        ):
            return "technical_calculation"

        if self.contains_any(text, [
            "is reliance overbought",
            "is reliance oversold",
            "reliance overbought or oversold",
            "is the stock overbought",
            "is the stock oversold",
            "is rsi overbought",
            "is rsi oversold",
            "rsi above 70",
            "rsi below 30",
            "macd crossover",
            "golden crossover",
            "golden cross",
            "death cross",
            "50 day moving average",
            "200 day moving average",
            "50-day moving average",
            "200-day moving average",
            "50 dma",
            "200 dma",
        ]):
            return "technical_calculation"

        # TECHNICAL INDICATOR EXPLANATIONS

        if self.contains_any(text, [
            "explain rsi",
            "what is rsi",
            "meaning of rsi",
            "how does rsi work",
            "explain macd",
            "what is macd",
            "meaning of macd",
            "how does macd work",
            "what is sma",
            "what is ema",
            "explain moving average",
            "what is moving average",
            "difference between sma and ema",
            "difference between rsi and macd",
            "technical indicators",
            "technical analysis",
            "how to analyse stock indicators",
            "how to analyze stock indicators",
        ]):
            return "technical_explanation"

        # GENERAL STOCK PREDICTION

        if self.contains_any(text, [
            "predict",
            "prediction",
            "forecast",
            "future stock price",
            "future share price",
            "will reliance go up",
            "will reliance go down",
            "will reliance increase",
            "will reliance decrease",
            "stock tomorrow",
            "tomorrow's price",
            "tomorrow price",
            "next trading session",
            "next session price",
            "future price movement",
            "stock direction",
            "bullish prediction",
            "bearish prediction",
        ]):
            return "prediction"

        # LATEST STOCK PRICE

        if self.contains_any(text, [
            "latest price",
            "current price",
            "current market price",
            "stock price",
            "share price",
            "closing price",
            "market price",
            "price of reliance",
            "reliance price",
            "live price",
            "latest stock price",
            "latest share price",
            "stock quote",
            "share quote",
            "trading price",
            "price today",
            "today's price",
            "how much is reliance trading",
            "reliance trading at",
        ]):
            return "stock_price"

        # COMPANY INFORMATION

        if self.contains_any(text, [
            "about reliance",
            "chairman",
            "company information",
            "company profile",
            "businesses of reliance",
            "reliance retail",
            "reliance jio",
            "jio",
            "competitors",
            "company history",
            "company background",
            "business segments",
            "subsidiaries",
            "promoter",
            "founder",
            "headquarters",
            "reliance business",
            "what does reliance do",
        ]):
            return "company_info"

        # GENERAL STOCK MARKET CONCEPTS

        if self.contains_any(text, [
            "what is bullish",
            "what is bearish",
            "meaning of bullish",
            "meaning of bearish",
            "define bullish",
            "define bearish",
            "what is stock market",
            "what is share market",
            "what is nse",
            "what is bse",
            "what is sensex",
            "what is nifty",
            "what is volatility",
            "what is market capitalization",
            "what is market cap",
            "what is dividend",
            "what is pe ratio",
            "what is p e ratio",
            "what is eps",
            "what is support level",
            "what is resistance level",
            "what is stop loss",
            "what is risk management",
            "explain stock market",
            "explain volatility",
            "explain market capitalization",
            "explain dividend",
            "explain pe ratio",
        ]):
            return "market_concept"

        # MODEL PERFORMANCE AND RELIABILITY

        if self.contains_any(text, [
            "model accuracy",
            "prediction accuracy",
            "how accurate",
            "accuracy of model",
            "model performance",
            "confusion matrix",
            "precision and recall",
            "f1 score",
            "is prediction reliable",
            "can i trust the prediction",
            "prediction limitations",
            "model limitations",
            "how reliable is the model",
        ]):
            return "model_information"

        return None

    # ==================================================
    # 5. INTENT CLASSIFICATION
    # ==================================================

    def classify(self, message: str):
        """
        Classify the user message.

        Rule-based recognition is tried first.
        TF-IDF and Logistic Regression are the fallback.

        Confidence is a classification score, not a
        calibrated probability of correctness.
        """

        text = self.normalize(message)

        if not text:
            return "unknown", 0.0

        # First: rule-based classification

        rule_intent = self.rule_based_intent(text)

        if rule_intent:
            return rule_intent, 0.95

        # Second: machine-learning classification

        matrix = self.vectorizer.transform([text])

        probabilities = self.classifier.predict_proba(matrix)[0]

        sorted_indices = probabilities.argsort()[::-1]

        best_index = sorted_indices[0]

        intent = self.classifier.classes_[best_index]

        confidence = float(probabilities[best_index])

        if confidence < self.minimum_confidence:
            return "unknown", confidence

        # Reduce confidence when the top two classes are close

        if len(sorted_indices) > 1:

            second_confidence = float(
                probabilities[sorted_indices[1]]
            )

            if confidence - second_confidence < 0.05:
                confidence *= 0.85

        return intent, confidence

    # ==================================================
    # 6. ENTITY EXTRACTION
    # ==================================================

    def extract_entities(self, message: str):
        """
        Extract useful information from user questions.

        Existing dictionary keys are preserved for
        compatibility with backend/app/main.py.
        """

        text = self.normalize(message)

        entities = {
            "company": "Reliance Industries",
            "ticker": "RELIANCE.NS",
            "period_days": None,
            "metric": None,
            "indicator": None,
            "forecast_horizon": None,
        }

        if not text:
            return entities

        # HISTORICAL PERIOD

        entities["period_days"] = self.extract_period_days(text)

        # PRICE METRIC

        if self.contains_any(text, [
            "lowest",
            "minimum",
            "min price",
            "bottom price",
        ]):
            entities["metric"] = "low"

        elif self.contains_any(text, [
            "highest",
            "maximum",
            "max price",
            "peak price",
        ]):
            entities["metric"] = "high"

        elif self.contains_any(text, [
            "average",
            "mean",
            "average closing",
        ]):
            entities["metric"] = "average"

        elif self.has_word(text, ["volume"]):
            entities["metric"] = "volume"

        elif self.has_word(text, ["open", "opening"]):
            entities["metric"] = "open"

        elif self.has_word(text, ["close", "closing"]):
            entities["metric"] = "close"

        # TECHNICAL INDICATOR

        indicator_patterns = {
            "RSI": r"\brsi\b|relative strength index",
            "MACD": r"\bmacd\b|moving average convergence divergence",
            "SMA": r"\bsma\b|simple moving average",
            "EMA": r"\bema\b|exponential moving average",
        }

        for indicator, pattern in indicator_patterns.items():

            if re.search(pattern, text):
                entities["indicator"] = indicator
                break

        # FORECAST HORIZON

        if self.contains_any(text, [
            "seven days",
            "7 days",
            "next week",
            "seven day forecast",
            "7 day forecast",
            "weekly forecast",
        ]):
            entities["forecast_horizon"] = 7

        elif self.contains_any(text, [
            "thirty days",
            "30 days",
            "next month",
            "30 day forecast",
            "monthly forecast",
        ]):
            entities["forecast_horizon"] = 30

        elif self.contains_any(text, [
            "tomorrow",
            "next session",
            "next trading session",
        ]):
            entities["forecast_horizon"] = 1

        # COMMON HISTORICAL PERIOD EXPRESSIONS

        if entities["forecast_horizon"] is None:

            if "last five days" in text:
                entities["period_days"] = 5

            elif "last ten days" in text:
                entities["period_days"] = 10

            elif "last two weeks" in text:
                entities["period_days"] = 10

            elif "last three months" in text:
                entities["period_days"] = 63

        return entities


# ======================================================
# 7. GLOBAL ASSISTANT INSTANCE
# ======================================================

assistant = IntentAssistant()


# ======================================================
# 8. GENERAL RESPONSE GENERATION
# ======================================================

def answer_general(intent: str) -> str:
    """
    Return general responses for non-data-driven intents.

    Live prices, predictions, technical calculations
    and news are handled by main.py.
    """

    answers = {

        "greeting": (
            "Hello! Welcome to Reliance StockSense AI.\n\n"
            "I can help you explore Reliance Industries' stock "
            "performance, historical prices, technical indicators, "
            "machine-learning-based estimates, company information "
            "and recent news.\n\n"
            "What would you like to know?"
        ),

        "thanks": (
            "You're welcome! Feel free to ask me about Reliance "
            "Industries' stock performance, predictions, technical "
            "indicators or company-related information."
        ),

        "goodbye": (
            "Goodbye! Thank you for using Reliance StockSense AI. "
            "Feel free to return whenever you want to explore "
            "Reliance stock information."
        ),

        "company_info": (
            "Reliance Industries Limited is a diversified Indian "
            "company with businesses across energy, oil and gas, "
            "retail, digital services, media and other sectors.\n\n"
            "For the latest verified company information, financial "
            "results and investor disclosures, refer to Reliance's "
            "official website and its stock-exchange filings."
        ),

        "technical_explanation": (
            "Technical indicators help analyse price trends, "
            "momentum and possible changes in market behaviour.\n\n"

            "**1. RSI (Relative Strength Index)**\n"
            "RSI measures the speed and magnitude of recent price "
            "movements. It ranges from 0 to 100. Values above 70 "
            "are commonly considered overbought, while values below "
            "30 are commonly considered oversold.\n\n"

            "**2. MACD (Moving Average Convergence Divergence)**\n"
            "MACD compares two exponential moving averages to "
            "evaluate momentum and identify possible trend changes. "
            "It consists of the MACD line, signal line and histogram.\n\n"

            "**3. SMA (Simple Moving Average)**\n"
            "SMA calculates the average closing price over a selected "
            "number of periods. It helps identify the general price trend.\n\n"

            "**4. EMA (Exponential Moving Average)**\n"
            "EMA gives greater weight to recent prices, making it "
            "more responsive to recent price movements than SMA.\n\n"

            "These indicators should be considered together with "
            "price action, volume, company fundamentals and market "
            "conditions. None guarantees future stock performance."
        ),

        "market_concept": (
            "Stock-market concepts help investors understand price "
            "movements and market behaviour.\n\n"

            "**Bullish:** A market condition in which prices are "
            "generally rising or expected to rise.\n\n"

            "**Bearish:** A market condition in which prices are "
            "generally falling or expected to fall.\n\n"

            "**Volatility:** The degree to which a stock's price "
            "fluctuates over time.\n\n"

            "**Support:** A price area where buying interest may "
            "emerge and slow a decline.\n\n"

            "**Resistance:** A price area where selling pressure "
            "may emerge and slow an increase.\n\n"

            "These concepts describe possible market behaviour; "
            "they do not guarantee future price movements."
        ),

        "help": (
            "I can help you analyse Reliance Industries in several ways:\n\n"

            "**Stock prices**\n"
            "- What is the latest Reliance share price?\n"
            "- Show the latest available market data.\n\n"

            "**Historical analysis**\n"
            "- What was the highest price in the last month?\n"
            "- Show the historical stock data for the last 30 days.\n"
            "- Calculate the average closing price.\n\n"

            "**Machine-learning predictions**\n"
            "- Predict the next trading session's direction.\n"
            "- What is the model's prediction for Reliance?\n\n"

            "**Technical analysis**\n"
            "- What is the current RSI?\n"
            "- Explain MACD and moving averages.\n"
            "- Is Reliance currently overbought or oversold?\n\n"

            "**Company information and news**\n"
            "- Tell me about Reliance Industries.\n"
            "- Show the latest Reliance news.\n"
            "- Explain its business segments.\n\n"

            "You can also ask questions in your own words."
        ),

        "model_information": (
            "Reliance StockSense AI uses machine learning to analyse "
            "historical stock information and estimate possible "
            "future price direction.\n\n"

            "Its model training process compares different classifiers "
            "and uses historical chronological data partitions for "
            "validation and testing.\n\n"

            "Model performance should be evaluated using independent "
            "test data and measures such as accuracy, balanced accuracy, "
            "precision, recall, F1-score and a confusion matrix.\n\n"

            "A model's historical test accuracy does not guarantee "
            "future accuracy. Stock prices are affected by news, "
            "company announcements, market sentiment, economic "
            "conditions and unexpected events.\n\n"

            "Predictions should therefore be treated as estimates, "
            "not guaranteed investment outcomes."
        ),

        "unknown": (
            "I am not completely sure I understood your question.\n\n"
            "You can ask me about Reliance's latest available stock "
            "price, historical performance, stock predictions, "
            "technical indicators, company information or recent news.\n\n"
            "Try asking your question in a slightly different way."
        ),
    }

    return answers.get(
        intent,
        "I can help you analyse Reliance Industries. "
        "Please ask me a more specific question about its stock "
        "price, historical data, predictions, technical indicators "
        "or company information."
    )
