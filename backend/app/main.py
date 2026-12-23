
from fastapi import FastAPI

from app.storage.database import Base, engine
from app.api.detections import router as detection_router

Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="EHA-IDS",
    description="Explainable Hybrid AI-Powered Network Intrusion Detection and Response System",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "project": "EHA-IDS",
        "message": "Network Intrusion Detection System Backend is Running",
        "status": "active"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "EHA-IDS Backend"
    }


app.include_router(detection_router)
