from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any, Dict, Optional
from uuid import uuid4


@dataclass
class ReceiptUpload:
    filename: str
    content_type: str
    data: bytes


@dataclass
class ReceiptRecord:
    receipt_id: str
    filename: str
    content_type: str
    file_path: Path
    raw_prediction: Optional[str] = None
    normalized_result: Optional[Dict[str, Any]] = None
    status: str = "pending"
    metadata: Dict[str, Any] = field(default_factory=dict)


class InMemoryReceiptStorage:
    """
    Minimal storage adapter that keeps metadata in memory while persisting files on disk.
    """

    def __init__(self, base_dir: str) -> None:
        self.base_path = Path(base_dir)
        self.base_path.mkdir(parents=True, exist_ok=True)
        self._records: Dict[str, ReceiptRecord] = {}
        self._lock = Lock()

    def create_record(self, upload: ReceiptUpload) -> ReceiptRecord:
        receipt_id = uuid4().hex
        suffix = Path(upload.filename).suffix or ".bin"
        file_path = self.base_path / f"{receipt_id}{suffix}"
        file_path.write_bytes(upload.data)

        record = ReceiptRecord(
            receipt_id=receipt_id,
            filename=upload.filename,
            content_type=upload.content_type,
            file_path=file_path,
        )
        with self._lock:
            self._records[receipt_id] = record
        return record

    def update_record(self, receipt_id: str, **kwargs: Any) -> ReceiptRecord:
        with self._lock:
            record = self._records.get(receipt_id)
            if record is None:
                raise KeyError(f"Receipt {receipt_id} not found")
            for key, value in kwargs.items():
                if key == "metadata" and isinstance(value, dict):
                    record.metadata.update(value)
                elif hasattr(record, key):
                    setattr(record, key, value)
                else:
                    record.metadata[key] = value
            return record

    def get_record(self, receipt_id: str) -> ReceiptRecord:
        with self._lock:
            record = self._records.get(receipt_id)
            if record is None:
                raise KeyError(f"Receipt {receipt_id} not found")
            return record
