from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter, Depends, File, UploadFile

from ..adapters.storage_adapter import ReceiptUpload
from . import schemas
from .deps import get_receipt_service

if TYPE_CHECKING:
    from ..services.donut_service import DonutReceiptService, RecognitionResult

router = APIRouter(prefix="/receipts", tags=["receipts"])


def _serialize_result(result: "RecognitionResult") -> schemas.RecognitionResponse:
    return schemas.RecognitionResponse(
        receipt_id=result.receipt_id,
        draft=schemas.ReceiptDraft(**result.draft),
        raw_prediction=result.raw_prediction,
        model_name=result.model_name,
        status=result.status,
        processed_at=result.processed_at,
        processing_time_ms=result.processing_time_ms,
        metadata=result.metadata,
    )


@router.post(
    "/recognize",
    response_model=schemas.RecognitionResponse,
    responses={400: {"model": schemas.ErrorResponse}, 415: {"model": schemas.ErrorResponse}},
)
async def recognize_receipt(
    file: UploadFile = File(..., description="JPG or PNG image"),
    service=Depends(get_receipt_service),
) -> schemas.RecognitionResponse:
    payload = await file.read()
    upload = ReceiptUpload(
        filename=file.filename or "receipt",
        content_type=file.content_type or "application/octet-stream",
        data=payload,
    )
    result = service.recognize(upload)
    return _serialize_result(result)


@router.post(
    "/{receipt_id}/retry",
    response_model=schemas.RetryResponse,
    responses={404: {"model": schemas.ErrorResponse}},
)
async def retry_receipt(
    receipt_id: str,
    service=Depends(get_receipt_service),
) -> schemas.RetryResponse:
    result = service.retry(receipt_id)
    return _serialize_result(result)
