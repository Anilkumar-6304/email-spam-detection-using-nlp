from pathlib import Path
import pickle
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import uvicorn

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

app = FastAPI(title="MailSentinel")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")

def load_model():
    model_path = MODEL_DIR / "spam_classifier.pkl"
    vectorizer_path = MODEL_DIR / "tfidf_vectorizer.pkl"
    if model_path.exists() and vectorizer_path.exists():
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        with open(vectorizer_path, "rb") as f:
            vectorizer = pickle.load(f)
        return model, vectorizer
    return None, None

model, vectorizer = load_model()


@app.get("/", response_class=HTMLResponse)
async def login(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="login.html",
        context={}
    )

@app.get("/signup", response_class=HTMLResponse)
async def signup(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="signup.html",
        context={}
    )

@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={}
    )

@app.get("/analyzer", response_class=HTMLResponse)
async def analyzer(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="email_analyzer.html",
        context={}
    )

@app.get("/insights", response_class=HTMLResponse)
async def insights(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="model_insights.html",
        context={}
    )

@app.get("/settings", response_class=HTMLResponse)
async def settings(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="settings.html",
        context={}
    )


@app.post("/api/predict")
async def predict(email: str = Form(...)):
    if not email.strip():
        return JSONResponse({"error": "Please enter an email message."}, status_code=400)
    if model is None or vectorizer is None:
        return JSONResponse({
            "error": "Model files are missing. Add spam_classifier.pkl and tfidf_vectorizer.pkl to the model/ folder."
        }, status_code=503)
    features = vectorizer.transform([email])
    prediction = int(model.predict(features)[0])
    confidence = None
    if hasattr(model, "predict_proba"):
        confidence = round(float(max(model.predict_proba(features)[0])) * 100, 2)
    return {"label": "SPAM" if prediction == 1 else "HAM",
            "confidence": confidence}

@app.get("/api/model-status")
async def model_status():
    return {"model_loaded": model is not None and vectorizer is not None}

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
