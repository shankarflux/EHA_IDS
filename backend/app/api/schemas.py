
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class DetectionCreate(BaseModel):
    flow_id: str = Field(min_length=1, max_length=100)

    source_ip: Optional[str] = None
    source_port: Optional[int] = Field(default=None, ge=0, le=65535)

    destination_ip: Optional[str] = None
    destination_port: Optional[int] = Field(default=None, ge=0, le=65535)

    protocol: Optional[str] = None

    signature_detected: bool = False
    ml_anomaly_detected: bool = False

    combined_status: str = Field(min_length=1, max_length=50)

    severity: Optional[int] = Field(default=None, ge=0)
    message: Optional[str] = None

    attack_type: Optional[str] = None
    classification_source: Optional[str] = None
    severity_level: Optional[str] = None
    explanation: Optional[str] = None

    anomaly_score: Optional[float] = None


class DetectionResponse(DetectionCreate):
    id: int
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
