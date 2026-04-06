import io

import pytest
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from PIL import Image

torch = pytest.importorskip("torch")

from app.api import deps
from app.main import app
from app.core.config import Settings
from app.services.donut_service import DonutReceiptService
from app.adapters.storage_adapter import InMemoryReceiptStorage


class DummyProcessor:
    tokenizer = None

    def __call__(self, image, return_tensors: str = "pt"):
        return {"pixel_values": torch.zeros((1, 3, 64, 64))}

    def batch_decode(self, output_ids, skip_special_tokens: bool = True):
        return [
            '{"vendor_name": "Demo Store", "total_amount": "99.99", "currency": "USD", "purchase_date": "2024-01-01"}'
        ]


class DummyModel:
    def generate(self, pixel_values, **kwargs):
        return torch.zeros((1, 5), dtype=torch.long)


def create_image_bytes() -> bytes:
    image = Image.new("RGB", (800, 800), color=(255, 255, 255))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture()
def test_client(tmp_path) -> TestClient:
    settings = Settings(
        mock_model=True,
        load_model_on_startup=False,
        storage_dir=str(tmp_path / "storage"),
    )
    storage = InMemoryReceiptStorage(settings.storage_dir)
    service = DonutReceiptService(settings=settings, storage=storage, processor=DummyProcessor(), model=DummyModel())
    deps.override_receipt_service(service)
    return TestClient(app)


def test_recognize_receipt_returns_draft(test_client: TestClient):
    response = test_client.post(
        "/api/v1/receipts/recognize",
        files={"file": ("receipt.png", create_image_bytes(), "image/png")},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["draft"]["vendor_name"] == "Demo Store"
    assert payload["receipt_id"]

    retry_response = test_client.post(f"/api/v1/receipts/{payload['receipt_id']}/retry")
    assert retry_response.status_code == 200


def test_retry_receipt_not_found(test_client: TestClient):
    response = test_client.post("/api/v1/receipts/unknown/retry")
    assert response.status_code == 404
