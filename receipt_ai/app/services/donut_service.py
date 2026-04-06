from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import torch
from PIL import Image

from ..adapters.storage_adapter import InMemoryReceiptStorage, ReceiptRecord, ReceiptUpload
from ..core.config import Settings
from ..core.logging import get_logger
from .exceptions import ReceiptProcessingError
from .parser import parse_prediction_output
from .postprocessing import normalize_receipt
from .preprocessing import PreparedImage, prepare_image, validate_upload


import re
from decimal import Decimal
from typing import Any, Dict, Optional


def _extract_first(pattern: str, text: str) -> Optional[str]:
    m = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    if not m:
        return None
    return m.group(1).strip()


def _extract_total_amount(raw: str) -> Optional[str]:
    for pattern in [
        r"<s_total_price>\s*([0-9]+(?:\.[0-9]{1,2})?)\s*</s_total_price>",
        r"<s_subtotal_price>\s*([0-9]+(?:\.[0-9]{1,2})?)\s*</s_subtotal_price>",
    ]:
        value = _extract_first(pattern, raw)
        if value is not None:
            return str(Decimal(value))
    return None


def _extract_purchase_date(raw: str) -> Optional[str]:
    for pattern in [
        r"Date:\s*([0-9]{1,2}/[0-9]{1,2}/[0-9]{4})",
        r"([0-9]{4}-[0-9]{2}-[0-9]{2})",
    ]:
        value = _extract_first(pattern, raw)
        if value:
            return value
    return None


def _extract_vendor_name(raw: str) -> Optional[str]:
    matches = re.findall(r"<s_nm>\s*([^<]+?)\s*</s_nm>", raw, flags=re.IGNORECASE | re.DOTALL)
    for item in matches:
        candidate = item.strip()
        upper = candidate.upper()
        if any(x in upper for x in ["DATE:", "GST REG", "COMPANY REG", "INVOICE NO", "CASHIER"]):
            continue
        if len(candidate) >= 3:
            return candidate
    return None


@dataclass
class RecognitionResult:
    receipt_id: str
    draft: Dict[str, Any]
    raw_prediction: str
    status: str
    model_name: str
    processed_at: datetime
    processing_time_ms: int
    metadata: Dict[str, Any]


class DonutReceiptService:
    """Orchestrates Donut-based receipt recognition."""

    def __init__(
        self,
        settings: Settings,
        storage: InMemoryReceiptStorage,
        *,
        processor: Any = None,
        model: Any = None,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.processor = processor
        self.model = model
        self.logger = get_logger("DonutReceiptService")
        self.device = self._resolve_device(settings.device)
        self._model_loaded = bool(processor and model)

    @property
    def model_loaded(self) -> bool:
        return self._model_loaded

    def _resolve_device(self, requested: str) -> torch.device:
        if requested == "cuda" and not torch.cuda.is_available():
            self.logger.warning("CUDA requested but not available. Falling back to CPU.")
            return torch.device("cpu")
        return torch.device(requested)

    def load_model(self) -> None:
        if self._model_loaded:
            return
        if self.settings.mock_model:
            self.logger.info("Initializing mock Donut components (mock_model=True).")
            self.processor, self.model = self._build_mock_components()
            self._model_loaded = True
            return

        try:
            from transformers import DonutProcessor, VisionEncoderDecoderModel
        except ImportError as exc:
            raise ReceiptProcessingError(
                "Transformers is not installed. Please install dependencies.", status_code=500
            ) from exc

        self.logger.info("Loading Donut model %s on %s", self.settings.model_name, self.device)
        self.processor = DonutProcessor.from_pretrained(self.settings.model_name)
        self.model = VisionEncoderDecoderModel.from_pretrained(self.settings.model_name)
        self.model.to(self.device)
        self.model.eval()
        self._model_loaded = True
        self.logger.info("Model %s loaded successfully", self.settings.model_name)

    def _build_mock_components(self) -> tuple[Any, Any]:
        class _MockTokenizer:
            pad_token_id = 0
            eos_token_id = 1

            def __call__(self, prompt: str, add_special_tokens: bool, return_tensors: str):
                return {"input_ids": torch.zeros((1, 2), dtype=torch.long)}

        class _MockProcessor:
            tokenizer = _MockTokenizer()

            def __call__(self, image: Image.Image, return_tensors: str = "pt"):
                return {"pixel_values": torch.zeros((1, 3, 64, 64))}

            def batch_decode(self, output_ids, skip_special_tokens: bool = True):
                return [
                    '{"vendor_name": "Mock Cafe", "total_amount": "12.34", "currency": "EUR", "purchase_date": "2024-03-21"}'
                ]

        class _MockModel:
            def generate(self, pixel_values, **kwargs):
                return torch.zeros((1, 4), dtype=torch.long)

        return _MockProcessor(), _MockModel()

    def recognize(self, upload: ReceiptUpload) -> RecognitionResult:
        validate_upload(upload.content_type, len(upload.data), self.settings)
        record = self.storage.create_record(upload)
        return self._process_record(record, upload.data)

    def retry(self, receipt_id: str) -> RecognitionResult:
        try:
            record = self.storage.get_record(receipt_id)
        except KeyError as exc:
            raise ReceiptProcessingError("Receipt not found", status_code=404) from exc
        data = record.file_path.read_bytes()
        return self._process_record(record, data)

    def _process_record(self, record: ReceiptRecord, data: bytes) -> RecognitionResult:
        self.load_model()
        start_time = time.perf_counter()

        prepared = prepare_image(data, self.settings)
        raw_prediction = self.run_inference(prepared)
        parsed = self.parse_prediction(raw_prediction)
        normalized = self.normalize_result(parsed, raw_prediction)

        processed_at = datetime.now(timezone.utc)
        processing_time_ms = int((time.perf_counter() - start_time) * 1000)

        metadata = {
            "width": prepared.width,
            "height": prepared.height,
            "filename": record.filename,
            "content_type": record.content_type,
        }

        self.storage.update_record(
            record.receipt_id,
            raw_prediction=raw_prediction,
            normalized_result=normalized,
            status=normalized["status"],
            metadata={"processed_at": processed_at.isoformat(), **metadata},
        )

        return RecognitionResult(
            receipt_id=record.receipt_id,
            draft=normalized,
            raw_prediction=raw_prediction,
            status=normalized["status"],
            model_name=self.settings.model_name,
            processed_at=processed_at,
            processing_time_ms=processing_time_ms,
            metadata=metadata,
        )

    def preprocess_image(self, data: bytes) -> PreparedImage:
        return prepare_image(data, self.settings)

    def run_inference(self, prepared: PreparedImage) -> str:
        if not self.processor or not self.model:
            raise ReceiptProcessingError("Model is not ready", status_code=503)

        encoded = self.processor(prepared.image, return_tensors="pt")
        pixel_values = encoded["pixel_values"] if isinstance(encoded, dict) else encoded.pixel_values
        pixel_values = pixel_values.to(self.device)

        generate_kwargs: Dict[str, Any] = {
            "pixel_values": pixel_values,
            "max_length": self.settings.max_generation_length,
        }
        tokenizer = getattr(self.processor, "tokenizer", None)
        if tokenizer is not None:
            decoder = tokenizer(
                self.settings.task_prompt,
                add_special_tokens=False,
                return_tensors="pt",
            )
            decoder_input_ids = decoder["input_ids"].to(self.device)
            generate_kwargs["decoder_input_ids"] = decoder_input_ids
            generate_kwargs["pad_token_id"] = getattr(tokenizer, "pad_token_id", None)
            generate_kwargs["eos_token_id"] = getattr(tokenizer, "eos_token_id", None)

        with torch.inference_mode():
            output_ids = self.model.generate(**generate_kwargs)

        decoded = self.processor.batch_decode(output_ids, skip_special_tokens=True)
        return decoded[0]

    def parse_prediction(self, prediction_text: str) -> Dict[str, Any]:
        return parse_prediction_output(prediction_text)

    def normalize_result(self, parsed: Dict[str, Any], raw_prediction: str) -> Dict[str, Any]:
        normalized = normalize_receipt(
            parsed,
            raw_prediction=raw_prediction,
            model_name=self.settings.model_name,
        )

        if normalized.get("total_amount") is None:
            normalized["total_amount"] = _extract_total_amount(raw_prediction)

        if normalized.get("purchase_date") is None:
            normalized["purchase_date"] = _extract_purchase_date(raw_prediction)

        if normalized.get("vendor_name") is None:
            normalized["vendor_name"] = _extract_vendor_name(raw_prediction)

        return normalized