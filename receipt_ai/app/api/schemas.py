from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ReceiptItem(BaseModel):
    name: Optional[str] = None
    quantity: Optional[float] = None
    price: Optional[float] = None


class ReceiptDraft(BaseModel):
    vendor_name: Optional[str] = None
    purchase_date: Optional[str] = None
    total_amount: Optional[float] = None
    currency: Optional[str] = None
    tax_amount: Optional[float] = None
    items: List[ReceiptItem] = Field(default_factory=list)
    raw_text_like_output: Optional[str] = None
    source: str = "donut"
    model_name: Optional[str] = None
    status: Literal["success", "partial_success", "error"] = "success"


class RecognitionResponse(BaseModel):
    receipt_id: str
    draft: ReceiptDraft
    raw_prediction: str
    model_name: str
    status: Literal["success", "partial_success", "error"]
    processed_at: datetime
    processing_time_ms: int
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RetryResponse(RecognitionResponse):
    pass


class ErrorResponse(BaseModel):
    detail: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_name: str
    environment: str
