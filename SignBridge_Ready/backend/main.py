from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import List, Dict
from .recognizer import predict, SIGNS

app = FastAPI(title="SignBridge", version="2.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class LandmarkRequest(BaseModel):
    landmarks: List[Dict[str, float]] = Field(default_factory=list)
    hands: List[List[Dict[str, float]]] = Field(default_factory=list)

@app.get("/api/health")
def health():
    return {"status": "ok", "service": "SignBridge"}

@app.get("/api/signs")
def signs():
    return {"signs": SIGNS}

@app.post("/api/predict")
def prediction(req: LandmarkRequest):
    if req.hands:
        return predict(req.hands[0], hand_count=len(req.hands))
    return predict(req.landmarks, hand_count=1)

app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
