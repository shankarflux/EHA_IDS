
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.storage.database import get_db
from app.storage.models import Detection
from app.api.schemas import DetectionCreate, DetectionResponse

router = APIRouter(
    prefix="/api/detections",
    tags=["Detections"]
)


@router.post("/", response_model=DetectionResponse, status_code=201)
def create_detection(
    detection: DetectionCreate,
    db: Session = Depends(get_db)
):
    db_detection = Detection(**detection.model_dump())

    db.add(db_detection)
    db.commit()
    db.refresh(db_detection)

    return db_detection


@router.get("/", response_model=list[DetectionResponse])
def get_detections(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db)
):
    return (
        db.query(Detection)
        .order_by(Detection.created_at.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )


@router.get("/stats")
def get_detection_stats(db: Session = Depends(get_db)):
    total = db.query(Detection).count()

    signature_count = db.query(Detection).filter(
        Detection.signature_detected.is_(True)
    ).count()

    anomaly_count = db.query(Detection).filter(
        Detection.ml_anomaly_detected.is_(True)
    ).count()

    return {
        "total_detections": total,
        "signature_detections": signature_count,
        "ml_anomalies": anomaly_count
    }


@router.get("/{detection_id}", response_model=DetectionResponse)
def get_detection(
    detection_id: int,
    db: Session = Depends(get_db)
):
    detection = db.query(Detection).filter(
        Detection.id == detection_id
    ).first()

    if detection is None:
        raise HTTPException(
            status_code=404,
            detail="Detection not found"
        )

    return detection
