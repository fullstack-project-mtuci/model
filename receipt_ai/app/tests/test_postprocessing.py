from app.services.postprocessing import normalize_receipt


def test_normalize_receipt_converts_values():
    parsed = {
        "vendor": "  Local Store ",
        "date": "2024-03-02",
        "total": "42,33",
        "currency": "eur",
        "items": [{"description": "Coffee", "quantity": "2", "amount": "2.50"}],
    }
    result = normalize_receipt(parsed, raw_prediction="{}", model_name="test-model")

    assert result["vendor_name"] == "Local Store"
    assert result["purchase_date"] == "2024-03-02"
    assert result["total_amount"] == 42.33
    assert result["currency"] == "EUR"
    assert result["items"][0]["name"] == "Coffee"
    assert result["items"][0]["quantity"] == 2.0
