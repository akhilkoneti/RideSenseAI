from __future__ import annotations
import os, io, sqlite3, hashlib, secrets, time, hmac, base64, json
from datetime import datetime, timedelta, timezone
from typing import Optional
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Depends, UploadFile, File, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

APP_DIR = os.path.dirname(__file__)
DB_PATH = os.getenv("RIDESENSE_DB", os.path.join(APP_DIR, "ridesense.db"))
SECRET = os.getenv("RIDESENSE_SECRET", "dev-only-change-this-secret-before-deploying")
MAX_UPLOAD = 100 * 1024 * 1024
MAX_ROWS = 300_000

app = FastAPI(title="RideSense AI API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(","),
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)

DATA: dict[int, pd.DataFrame] = {}
MODEL_INFO: dict[int, dict] = {}
DATA_QUALITY: dict[int, dict] = {}
MODELS: dict[int, dict] = {}

REQUIRED = ["fare_amount", "pickup_datetime", "pickup_longitude", "pickup_latitude",
            "dropoff_longitude", "dropoff_latitude", "passenger_count"]

def db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con

def init_db():
    with db() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )""")
init_db()

def hash_password(password: str, salt: Optional[bytes] = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 210_000)
    return salt.hex() + "$" + digest.hex()

def verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, digest_hex = stored.split("$", 1)
        test = hash_password(password, bytes.fromhex(salt_hex)).split("$", 1)[1]
        return secrets.compare_digest(test, digest_hex)
    except Exception:
        return False

def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")

def make_token(user_id: int, email: str) -> str:
    now = int(time.time())
    header = _b64(json.dumps({"alg":"HS256","typ":"JWT"}, separators=(",",":")).encode())
    payload = _b64(json.dumps({"sub":str(user_id),"email":email,"iat":now,"exp":now+12*3600}, separators=(",",":")).encode())
    message = f"{header}.{payload}".encode()
    signature = _b64(hmac.new(SECRET.encode(), message, hashlib.sha256).digest())
    return f"{header}.{payload}.{signature}"

def read_token(token: str) -> dict:
    try:
        header, payload, signature = token.split(".")
        message = f"{header}.{payload}".encode()
        expected = _b64(hmac.new(SECRET.encode(), message, hashlib.sha256).digest())
        if not secrets.compare_digest(signature, expected):
            raise ValueError("Invalid signature")
        data = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        if int(data.get("exp", 0)) < int(time.time()):
            raise ValueError("Expired token")
        return data
    except Exception as exc:
        raise ValueError("Invalid token") from exc

def current_user(authorization: Optional[str] = Header(default=None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Please sign in to continue.")
    try:
        payload = read_token(authorization[7:])
        return {"id": int(payload["sub"]), "email": payload["email"]}
    except (KeyError, ValueError, TypeError):
        raise HTTPException(401, "Session expired. Please sign in again.")

class RegisterIn(BaseModel):
    name: str = Field(min_length=2, max_length=80)
    email: str = Field(min_length=5, max_length=160)
    password: str = Field(min_length=8, max_length=128)

class LoginIn(BaseModel):
    email: str
    password: str

class PredictIn(BaseModel):
    distance_km: float = Field(ge=0, le=1000)
    pickup_hour: int = Field(ge=0, le=23)
    passenger_count: int = Field(ge=1, le=8)
    is_night: int = Field(ge=0, le=1)

@app.get("/api/health")
def health():
    return {"status": "ok", "service": "RideSense AI", "timestamp": int(time.time())}

@app.post("/api/auth/register")
def register(body: RegisterIn):
    email = body.email.strip().lower()
    if "@" not in email or "." not in email.split("@")[-1]:
        raise HTTPException(422, "Enter a valid email address.")
    try:
        with db() as con:
            cur = con.execute("INSERT INTO users(email,name,password_hash,created_at) VALUES(?,?,?,?)",
                (email, body.name.strip(), hash_password(body.password), datetime.now(timezone.utc).isoformat()))
            user_id = cur.lastrowid
    except sqlite3.IntegrityError:
        raise HTTPException(409, "An account with this email already exists.")
    return {"access_token": make_token(user_id, email), "token_type": "bearer",
            "user": {"id": user_id, "name": body.name.strip(), "email": email}}

@app.post("/api/auth/login")
def login(body: LoginIn):
    with db() as con:
        user = con.execute("SELECT * FROM users WHERE email=?", (body.email.strip().lower(),)).fetchone()
    if not user or not verify_password(body.password, user["password_hash"]):
        raise HTTPException(401, "Email or password is incorrect.")
    return {"access_token": make_token(user["id"], user["email"]), "token_type": "bearer",
            "user": {"id": user["id"], "name": user["name"], "email": user["email"]}}

@app.get("/api/auth/me")
def me(user=Depends(current_user)):
    with db() as con:
        row = con.execute("SELECT id,name,email FROM users WHERE id=?", (user["id"],)).fetchone()
    if not row: raise HTTPException(401, "Account not found.")
    return dict(row)

def haversine(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2-lat1)
    dl = np.radians(lon2-lon1)
    a = np.sin(dp/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
    return 2*r*np.arcsin(np.sqrt(np.clip(a, 0, 1)))

def clean_frame_with_report(raw: pd.DataFrame):
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing: raise ValueError("Missing required columns: " + ", ".join(missing))
    df = raw[REQUIRED].copy()
    for c in ["fare_amount","pickup_longitude","pickup_latitude","dropoff_longitude",
              "dropoff_latitude","passenger_count"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"], errors="coerce", utc=True)
    before = len(df)
    missing_rows = int(df[REQUIRED].isna().any(axis=1).sum())
    df = df.dropna(subset=REQUIRED)
    invalid_fare = int((~((df.fare_amount > 0) & (df.fare_amount <= 200))).sum())
    df = df[(df.fare_amount > 0) & (df.fare_amount <= 200)]
    invalid_passengers = int((~df.passenger_count.between(1, 8)).sum())
    df = df[df.passenger_count.between(1, 8)]
    invalid_coords = int((~(df.pickup_latitude.between(-90,90) & df.dropoff_latitude.between(-90,90) & df.pickup_longitude.between(-180,180) & df.dropoff_longitude.between(-180,180))).sum())
    df = df[df.pickup_latitude.between(-90,90) & df.dropoff_latitude.between(-90,90) & df.pickup_longitude.between(-180,180) & df.dropoff_longitude.between(-180,180)]
    df["distance_km"] = haversine(df.pickup_latitude, df.pickup_longitude, df.dropoff_latitude, df.dropoff_longitude)
    invalid_distance = int((~((df.distance_km > 0.05) & (df.distance_km <= 100))).sum())
    df = df[(df.distance_km > 0.05) & (df.distance_km <= 100)].copy()
    dt = df.pickup_datetime.dt
    df["pickup_hour"] = dt.hour.astype(int)
    df["day_of_week"] = dt.dayofweek.astype(int)
    df["month"] = dt.month.astype(int)
    df["is_night"] = ((df.pickup_hour < 6) | (df.pickup_hour >= 22)).astype(int)
    report = {"input_rows": int(before), "clean_rows": int(len(df)), "removed_rows": int(before-len(df)),
              "missing_or_unparseable": missing_rows, "invalid_fare_0_or_over_200": invalid_fare,
              "invalid_passenger_count": invalid_passengers, "invalid_coordinates": invalid_coords,
              "distance_over_100km_or_too_short": invalid_distance}
    return df, report

def clean_frame(raw: pd.DataFrame) -> pd.DataFrame:
    return clean_frame_with_report(raw)[0]

@app.post("/api/data/upload")
async def upload(file: UploadFile = File(...), user=Depends(current_user)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(415, "Please upload a CSV file.")
    content = await file.read()
    if len(content) > MAX_UPLOAD: raise HTTPException(413, "CSV must be 20 MB or smaller.")
    try:
        raw = pd.read_csv(io.BytesIO(content), nrows=MAX_ROWS + 1)
        if len(raw) > MAX_ROWS: raise ValueError(f"Dataset exceeds the {MAX_ROWS:,}-row safety limit.")
        cleaned, quality = clean_frame_with_report(raw)
        if len(cleaned) < 50: raise ValueError("At least 50 valid rides are needed after cleaning.")
    except Exception as e:
        raise HTTPException(422, str(e))
    DATA[user["id"]], MODELS[user["id"]], MODEL_INFO[user["id"]] = cleaned, {}, {"synthetic": False}
    DATA_QUALITY[user["id"]] = quality
    return {"filename": file.filename, "uploaded_rows": int(len(raw)),
            "clean_rows": int(len(cleaned)), "removed_rows": int(len(raw)-len(cleaned)),
            "quality": quality, "dataset_target_met": bool(len(cleaned) >= 200_000),
            "message": "Dataset validated and loaded for this server session."}

@app.post("/api/data/demo")
def demo(user=Depends(current_user)):
    rng = np.random.default_rng(42)
    n = 1800
    hour = rng.integers(0,24,n)
    distance = np.clip(rng.gamma(2.2, 3.2, n), .2, 45)
    passengers = rng.choice([1,2,3,4], n, p=[.72,.16,.08,.04])
    night = ((hour < 6) | (hour >= 22)).astype(int)
    fare = 2.8 + distance*2.05 + night*1.4 + np.maximum(0, hour-16)*.05 + rng.normal(0,2.4,n)
    DATA[user["id"]] = pd.DataFrame({"fare_amount":np.clip(fare,2.5,180), "distance_km":distance,
        "pickup_hour":hour, "day_of_week":rng.integers(0,7,n), "month":rng.integers(1,13,n),
        "passenger_count":passengers, "is_night":night})
    MODELS[user["id"]], MODEL_INFO[user["id"]] = {}, {"demo":True}
    DATA_QUALITY[user["id"]] = {"input_rows":n,"clean_rows":n,"removed_rows":0,"synthetic":True}
    return {"rows":n,"synthetic":True,"message":"Synthetic demo loaded. Do not report these values as real findings."}

def require_data(user):
    df = DATA.get(user["id"])
    if df is None or len(df) == 0: raise HTTPException(400, "Upload a dataset or load synthetic demo data first.")
    return df

@app.get("/api/analytics/overview")
def overview(user=Depends(current_user)):
    df = require_data(user)
    return {"rows":len(df),"avg_fare":round(float(df.fare_amount.mean()),2),
        "median_fare":round(float(df.fare_amount.median()),2),
        "avg_distance":round(float(df.distance_km.mean()),2),
        "avg_fare_per_km":round(float((df.fare_amount/df.distance_km).replace([np.inf,-np.inf],np.nan).dropna().mean()),2),
        "night_share":round(float(df.is_night.mean()*100),1),
        "passenger_solo_share":round(float((df.passenger_count==1).mean()*100),1),
        "synthetic":bool(MODEL_INFO.get(user["id"], {}).get("demo",False))}

@app.get("/api/analytics/charts")
def charts(user=Depends(current_user)):
    df=require_data(user)
    fare_hist, bins=np.histogram(df.fare_amount, bins=18)
    hist=[{"range":f"{bins[i]:.0f}–{bins[i+1]:.0f}","rides":int(fare_hist[i])} for i in range(len(fare_hist))]
    hourly=df.groupby("pickup_hour").agg(avg_fare=("fare_amount","mean"),rides=("fare_amount","size")).reindex(range(24),fill_value=0).reset_index()
    passenger=df.groupby("passenger_count").size().reset_index(name="rides")
    heat=df.pivot_table(index="day_of_week",columns="pickup_hour",values="fare_amount",aggfunc="mean").reindex(index=range(7),columns=range(24))
    heat=heat.astype(object).where(pd.notna(heat), None).values.tolist()
    scatter=df.sample(min(1200,len(df)),random_state=7)[["distance_km","fare_amount"]].round(2).to_dict("records")
    daynight=df.groupby("is_night").fare_amount.agg(["median","mean"]).reset_index()
    box=[]
    for flag,label in [(0,"Day"),(1,"Night")]:
        values=df.loc[df.is_night==flag,"fare_amount"]
        if len(values):
            q=values.quantile([0,.25,.5,.75,1]).tolist()
            box.append({"period":label,"min":round(float(q[0]),2),"q1":round(float(q[1]),2),"median":round(float(q[2]),2),"q3":round(float(q[3]),2),"max":round(float(q[4]),2),"rides":int(len(values))})
    per_km=df.assign(fare_per_km=df.fare_amount/df.distance_km).groupby("is_night").fare_per_km.mean()
    evening=df[df.pickup_hour.between(18,19)].fare_amount
    other=df[~df.pickup_hour.between(18,19)].fare_amount
    evening_pct=float((evening.mean()/other.mean()-1)*100) if len(evening) and len(other) and other.mean() else None
    return {"fare_distribution":hist,
        "hourly":[{"hour":int(r.pickup_hour),"avg_fare":round(float(r.avg_fare),2),"rides":int(r.rides)} for r in hourly.itertuples()],
        "passengers":[{"passengers":int(r.passenger_count),"rides":int(r.rides)} for r in passenger.itertuples()],
        "heatmap":heat,"scatter":scatter,
        "day_night":[{"period":"Night" if int(r.is_night) else "Day","median":round(float(r.median),2),"mean":round(float(r.mean),2)} for r in daynight.itertuples()],
        "day_night_box":box,
        "fare_per_km":[{"period":"Night" if int(k) else "Day","mean":round(float(v),2)} for k,v in per_km.items()],
        "evening_6_8_premium_pct":round(evening_pct,1) if evening_pct is not None else None,
        "evening_6_8":{"rides":int(len(evening)),"average_fare":round(float(evening.mean()),2) if len(evening) else None,
                       "comparison_average":round(float(other.mean()),2) if len(other) else None,
                       "premium_pct":round(evening_pct,1) if evening_pct is not None else None}}

@app.post("/api/models/train")
def train(user=Depends(current_user)):
    df=require_data(user)
    features=["distance_km","pickup_hour","day_of_week","month","passenger_count","is_night"]
    X=df[features].astype(float); y=df.fare_amount.astype(float)
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=42)
    candidates={
        "Linear Regression":make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LinearRegression()),
        "Polynomial Regression (degree 2)":make_pipeline(SimpleImputer(strategy="median"),PolynomialFeatures(2,include_bias=False),StandardScaler(),LinearRegression())
    }
    results=[]
    for name,model in candidates.items():
        model.fit(X_train,y_train); pred=model.predict(X_test)
        results.append({"name":name,"r2":round(float(r2_score(y_test,pred)),4),
            "mae":round(float(mean_absolute_error(y_test,pred)),3),
            "rmse":round(float(np.sqrt(mean_squared_error(y_test,pred))),3)})
    MODELS[user["id"]]=candidates
    best=max(results,key=lambda x:x["r2"])
    MODEL_INFO.setdefault(user["id"], {}).update({"best_model":best["name"],"metrics":results,"features":features})
    return {"models":results,"best_model":best["name"],"train_rows":len(X_train),"test_rows":len(X_test),
            "note":"Metrics are measured on a held-out test split; no target score is guaranteed."}

@app.post("/api/predict")
def predict(body: PredictIn, user=Depends(current_user)):
    if not MODELS.get(user["id"]): raise HTTPException(400,"Train the models before requesting a prediction.")
    features=MODEL_INFO.get(user["id"], {}).get("features",[])
    x=pd.DataFrame([{"distance_km":body.distance_km,"pickup_hour":body.pickup_hour,
        "day_of_week":0,"month":datetime.now().month,"passenger_count":body.passenger_count,
        "is_night":body.is_night}])[features]
    model=MODELS[user["id"]][MODEL_INFO[user["id"]]["best_model"]]
    estimate=max(0,float(model.predict(x)[0]))
    return {"estimated_fare":round(estimate,2),"currency":"USD","model":MODEL_INFO[user["id"]]["best_model"],
            "disclaimer":"Historical-data estimate, not a live quote or guaranteed fare."}

@app.get("/api/insights")
def insights(user=Depends(current_user)):
    df=require_data(user)
    hourly=df.groupby("pickup_hour").fare_amount.mean()
    peak=int(hourly.idxmax())
    night=df[df.is_night==1].fare_amount.mean()
    day=df[df.is_night==0].fare_amount.mean()
    solo=float((df.passenger_count==1).mean()*100)
    evening=df[df.pickup_hour.between(18,19)].fare_amount
    other=df[~df.pickup_hour.between(18,19)].fare_amount
    evening_pct=float((evening.mean()/other.mean()-1)*100) if len(evening) and len(other) and other.mean() else None
    fare_km=df.assign(fpk=df.fare_amount/df.distance_km).groupby("is_night").fpk.mean()
    day_km=float(fare_km.get(0,np.nan)); night_km=float(fare_km.get(1,np.nan))
    recommendations=[
        f"Staff and position driver supply around {peak:02d}:00, the highest average-fare hour observed in this dataset.",
        (f"Review the 18:00–19:59 period: its average fare is {evening_pct:.1f}% {'higher' if evening_pct>=0 else 'lower'} than other hours in this dataset; validate demand and supply before changing prices." if evening_pct is not None else "Collect more rides in the 18:00–19:59 window before making an evening-pricing decision."),
        f"Monitor the observed solo-trip share ({solo:.1f}%) and day/night fare per km; use these as demand and trip-mix indicators rather than automatic passenger surcharges."
    ]
    return {"peak_hour":peak,"peak_avg_fare":round(float(hourly.max()),2),
        "night_day_difference_pct":round(float((night/day-1)*100),1) if day else 0,
        "solo_share_pct":round(solo,1),
        "evening_6_8_premium_pct":round(evening_pct,1) if evening_pct is not None else None,
        "day_fare_per_km":round(day_km,2) if np.isfinite(day_km) else None,
        "night_fare_per_km":round(night_km,2) if np.isfinite(night_km) else None,
        "recommendations":recommendations,"synthetic":bool(MODEL_INFO.get(user["id"], {}).get("demo",False)),
        "quality":DATA_QUALITY.get(user["id"],{})}
