from __future__ import annotations

from threading import Lock
from typing import Optional

from typing import TYPE_CHECKING

from ..adapters.storage_adapter import InMemoryReceiptStorage
from ..core.config import Settings, get_settings

if TYPE_CHECKING:
    from ..services.donut_service import DonutReceiptService

_service_lock = Lock()
_service_instance: Optional["DonutReceiptService"] = None


def _build_service(settings: Settings):
    from ..services.donut_service import DonutReceiptService

    storage = InMemoryReceiptStorage(settings.storage_dir)
    return DonutReceiptService(settings=settings, storage=storage)


def get_receipt_service():
    """Return a singleton DonutReceiptService instance."""
    global _service_instance
    if _service_instance is None:
        with _service_lock:
            if _service_instance is None:
                settings = get_settings()
                _service_instance = _build_service(settings)
    return _service_instance


def override_receipt_service(service) -> None:
    """Force a given service instance, handy for tests."""
    global _service_instance
    with _service_lock:
        _service_instance = service
