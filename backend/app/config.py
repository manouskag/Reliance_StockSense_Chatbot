
import os
from pathlib import Path

from dotenv import load_dotenv


# --------------------------------------------------
# DIRECTORY CONFIGURATION
# --------------------------------------------------

BACKEND_DIR = Path(__file__).resolve().parents[1]

# Load environment variables from backend/.env
load_dotenv(BACKEND_DIR / ".env")


# --------------------------------------------------
# STOCK CONFIGURATION
# --------------------------------------------------

TICKER = os.getenv("TICKER", "RELIANCE.NS").strip().upper()

HISTORY_PERIOD = os.getenv("HISTORY_PERIOD", "5y").strip()


# --------------------------------------------------
# FRONTEND CORS CONFIGURATION
# --------------------------------------------------

CORS_ORIGINS = [
    origin.strip().rstrip("/")
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if origin.strip()
]


# --------------------------------------------------
# MACHINE LEARNING ARTIFACTS
# --------------------------------------------------

ARTIFACT_DIR = BACKEND_DIR / "artifacts"

MODEL_PATH = ARTIFACT_DIR / "reliance_direction_model.joblib"

METRICS_PATH = ARTIFACT_DIR / "metrics.json"


# Ensure the artifacts directory exists
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
