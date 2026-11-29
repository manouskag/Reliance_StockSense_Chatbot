# Reliance StockSense AI — Starter Project

A Windows/VS Code starter application combining:
- **Machine Learning:** scikit-learn Random Forest classifier for next-session direction (research/educational estimate).
- **NLP:** TF-IDF + Logistic Regression intent classifier with deterministic routing.
- **Database:** Firebase Authentication + Cloud Firestore from the React frontend.
- **Backend:** FastAPI REST API.
- **Frontend:** React + TypeScript + Vite.

This is a starter scaffold, not a guarantee of profitable or highly accurate stock predictions. Financial markets are uncertain. The model predicts direction from historical features; it does not guarantee a future price.

## 1. Requirements

- Windows 10/11
- Python 3.11 or 3.12 recommended for the smoothest package compatibility (your existing Python 3.13 environment may also work, but verify package installation).
- Node.js 20+
- VS Code
- Internet connection for downloading historical data
- A Firebase project (optional; the app runs in guest/demo mode without Firebase credentials)

## 2. Folder structure

```text
Reliance_StockSense_AI_Starter/
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── config.py
│   │   ├── ml/
│   │   │   ├── features.py
│   │   │   ├── train.py
│   │   │   └── predict.py
│   │   └── nlp/
│   │       ├── assistant.py
│   │       └── intents.json
│   ├── artifacts/                 # created by training
│   ├── .env.example
│   └── requirements.txt
└── frontend/
    ├── src/
    │   ├── components/ChatPanel.tsx
    │   ├── services/api.ts
    │   ├── services/firebase.ts
    │   ├── App.tsx
    │   ├── main.tsx
    │   └── styles.css
    ├── .env.example
    ├── index.html
    ├── package.json
    ├── tsconfig.json
    └── vite.config.ts
```

## 3. Backend setup (PowerShell)

Open Terminal 1:

```powershell
cd path\to\Reliance_StockSense_AI_Starter\backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

If PowerShell blocks activation, run this only in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Train the ML model:

```powershell
python -m app.ml.train
```

Start the API:

```powershell
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

API documentation: http://127.0.0.1:8000/docs

## 4. Frontend setup (PowerShell)

Open Terminal 2:

```powershell
cd path\to\Reliance_StockSense_AI_Starter\frontend
npm install
Copy-Item .env.example .env
npm run dev
```

Open the Vite URL shown in the terminal (normally http://localhost:5173).

## 5. Firebase setup (optional)

1. Open https://console.firebase.google.com/ and create a Firebase project.
2. Add a Web App to the project.
3. Copy its web configuration into `frontend/.env`.
4. Enable **Authentication → Sign-in method → Email/Password**.
5. Create a **Cloud Firestore** database.
6. Apply the starter rules below in Firestore → Rules.

Example starter Firestore rules (authenticated users can access only their own user document and their own subcollections):

```text
rules_version = '2';
service cloud.firestore {
  match /databases/{database}/documents {
    match /users/{userId}/{document=**} {
      allow read, write: if request.auth != null && request.auth.uid == userId;
    }
  }
}
```

The frontend writes chat messages to:
`users/{uid}/chat_history/{autoId}`

For a real deployment, review security rules carefully, add validation and rate limits, and never expose Firebase Admin credentials or private service-account keys in the frontend.

## 6. How the technologies work together

- NLP identifies whether a message asks for a stock prediction, latest available price, company information, or a technical indicator.
- The backend calls the corresponding function.
- The ML model estimates the next trading-session direction using features computed from historical daily data.
- The frontend displays the response and, when Firebase is configured and the user is signed in, stores the conversation in Firestore.

## 7. Important model notes

- The starter uses a chronological holdout split, not a random split.
- Accuracy can vary substantially by market period.
- Do not interpret training accuracy as future predictive ability.
- Do not use this educational model as financial advice.
- yfinance data availability and adjustments can change. Verify data before making decisions.
- This starter uses CPU-based scikit-learn. CUDA/XGBoost is deliberately not required.

## 8. Troubleshooting

**No trained model:** Run `python -m app.ml.train` from the backend folder.

**No historical data:** Check internet connectivity and try again later. Yahoo Finance data access is not guaranteed.

**CORS error:** Keep the frontend on `http://localhost:5173` or add its origin to `CORS_ORIGINS` in backend `.env`.

**Firebase not configured:** Leave the Firebase variables empty. The UI will work in guest mode, but chat history will not persist to Firestore.

**Python package errors:** Use a fresh Python 3.11/3.12 virtual environment rather than modifying another project's environment.
