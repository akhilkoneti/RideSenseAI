# RideSense AI
AI-Powered Ride Fare Intelligence & Prediction Platform

A portfolio-ready full-stack application with:
- React + Vite dashboard
- Three.js / React Three Fiber 3D hero scene plus interactive procedural 3D city explorer with animated vehicle traffic and highlighted routes
- FastAPI backend with SQLite-backed registration/login
- CSV upload, validation, analytics and model training
- Linear and degree-2 polynomial regression comparison
- Fare prediction endpoint
- Responsive UI, loading states and error boundaries

## 3D city experience
The Overview includes a compact animated 3D city preview. Route Explorer contains an interactive procedural city scene with orbit/zoom controls, illuminated street grid, a highlighted route, and simulated moving vehicles. These vehicles and the city are visual simulations; they are not live GPS positions, real street maps, or live traffic data.

## Important data note
The included demo generator creates **synthetic demo data** for checking the interface only. Do not use its results as project findings. For the actual academic analysis, upload the Uber Fares Dataset CSV (the seven analytical fields in the project brief are supported; extra columns are ignored). The Insights page includes the fare histogram, distance/fare scatter, hourly trend, passenger distribution, weekday/hour heatmap, day/night fare quartiles, fare per kilometre and the measured 6–8 PM comparison. The Data Lab reports cleaning counts and whether 200,000 clean rides are available. See `DATASET_GUIDE.md` for the exact cleaning rules and interpretation notes.

## Run locally

### 1. Backend
Python 3.10+ recommended.

```bash
cd backend
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

API: http://127.0.0.1:8000
API docs: http://127.0.0.1:8000/docs

### 2. Frontend
Node.js 18+ recommended.

```bash
cd frontend
npm install
npm run dev
```

Open the local URL printed by Vite (normally http://localhost:5173).

The frontend expects the API at `http://127.0.0.1:8000`. Change `VITE_API_URL` in `frontend/.env` if needed.

## First use
1. Register an account, then sign in.
2. Open **Data Lab** and upload your Uber fares CSV.
3. Click **Run analysis & train models**.
4. Explore Insights, Model Lab and Fare Predictor.

You can use the dashboard's synthetic demo mode to test the UI before downloading a dataset. Demo results are labelled synthetic and are not included in academic claims.

## Security and production notes
This is a local-development/college-project baseline, not a production identity platform. It uses hashed passwords, bearer tokens, 100 MB upload / 300,000-row limits, CSV validation, and parameterized SQLite operations. Before public deployment, use HTTPS, a managed database, secure secret management, rate limiting, email verification, backups, and a production-grade identity provider.

## Model interpretation
The API reports metrics calculated on a held-out test split. The target R² in the project brief is an aspiration, not a guaranteed outcome. Actual performance depends on dataset quality and feature signal. The model does not claim access to live Uber/OLA pricing, traffic, or surge systems.
