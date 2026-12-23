
from sqlalchemy import (
    Column,
    Integer,
    String,
    Boolean,
    Float,
    DateTime,
    Text
)
from sqlalchemy.sql import func

from app.storage.database import Base


class Detection(Base):
    __tablename__ = "detections"

    id = Column(Integer, primary_key=True, index=True)

    flow_id = Column(String(100), index=True, nullable=False)

    source_ip = Column(String(45), nullable=True)
    source_port = Column(Integer, nullable=True)

    destination_ip = Column(String(45), nullable=True)
    destination_port = Column(Integer, nullable=True)

    protocol = Column(String(20), nullable=True)

    signature_detected = Column(Boolean, default=False)
    ml_anomaly_detected = Column(Boolean, default=False)

    combined_status = Column(String(50), nullable=False)

    severity = Column(Integer, nullable=True)

    message = Column(Text, nullable=True)

    attack_type = Column(String(100), nullable=True)

    classification_source = Column(String(50), nullable=True)

    severity_level = Column(String(20), nullable=True)

    explanation = Column(Text, nullable=True)

    anomaly_score = Column(Float, nullable=True)

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )
