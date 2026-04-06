from __future__ import annotations

from typing import Any, Dict, Optional


class ReceiptProcessingError(Exception):
    """Custom exception for predictable processing errors."""

    def __init__(self, detail: str, *, status_code: int = 400, payload: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code
        self.payload = payload or {}
