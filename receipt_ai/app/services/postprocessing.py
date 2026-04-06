from __future__ import annotations

from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, Iterable, List, Optional


FIELD_ALIASES = {
    "vendor_name": ["vendor_name", "vendor", "seller", "store_name", "company_name", "merchant_name"],
    "purchase_date": ["purchase_date", "date", "datetime", "issue_date"],
    "total_amount": ["total_amount", "total", "total_price", "amount_due"],
    "currency": ["currency", "currency_code"],
    "tax_amount": ["tax_amount", "tax", "vat"],
    "items": ["items", "line_items", "products"],
}

SUPPORTED_DATE_FORMATS = ("%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y", "%Y/%m/%d")


def _clean_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _normalize_decimal(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        normalized = Decimal(str(value).replace(",", "."))
    except InvalidOperation:
        return None
    return float(normalized)


def _normalize_date(value: Any) -> Optional[str]:
    text = _clean_str(value)
    if not text:
        return None
    for fmt in SUPPORTED_DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    try:
        parsed = datetime.fromisoformat(text)
        return parsed.date().isoformat()
    except ValueError:
        return None


def _normalize_currency(value: Any) -> Optional[str]:
    text = _clean_str(value)
    if not text:
        return None
    text = text.upper()
    if len(text) == 3 and text.isalpha():
        return text
    return None


def _normalize_items(value: Any) -> List[Dict[str, Optional[float]]]:
    items: List[Dict[str, Optional[float]]] = []
    if isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                items.append(
                    {
                        "name": _clean_str(item.get("name") or item.get("description")),
                        "quantity": _normalize_decimal(item.get("quantity")),
                        "price": _normalize_decimal(item.get("price") or item.get("amount")),
                    }
                )
    return items


def _extract_value(obj: Any, aliases: Iterable[str]) -> Any:
    if isinstance(obj, dict):
        for alias in aliases:
            if alias in obj and obj[alias] not in (None, "", []):
                return obj[alias]
        for value in obj.values():
            result = _extract_value(value, aliases)
            if result is not None:
                return result
    elif isinstance(obj, list):
        for value in obj:
            result = _extract_value(value, aliases)
            if result is not None:
                return result
    return None


def normalize_receipt(parsed: Dict[str, Any], *, raw_prediction: Optional[str], model_name: str) -> Dict[str, Any]:
    vendor = _clean_str(_extract_value(parsed, FIELD_ALIASES["vendor_name"]))
    purchase_date = _normalize_date(_extract_value(parsed, FIELD_ALIASES["purchase_date"]))
    total_amount = _normalize_decimal(_extract_value(parsed, FIELD_ALIASES["total_amount"]))
    currency = _normalize_currency(_extract_value(parsed, FIELD_ALIASES["currency"]))
    tax_amount = _normalize_decimal(_extract_value(parsed, FIELD_ALIASES["tax_amount"]))
    items = _normalize_items(_extract_value(parsed, FIELD_ALIASES["items"]))

    extracted_fields = [vendor, purchase_date, total_amount]
    if all(value is None for value in parsed.values()):
        status = "error"
    elif sum(value is not None for value in extracted_fields) >= 2:
        status = "success"
    elif any(extracted_fields):
        status = "partial_success"
    else:
        status = "partial_success"

    return {
        "vendor_name": vendor,
        "purchase_date": purchase_date,
        "total_amount": total_amount,
        "currency": currency,
        "tax_amount": tax_amount,
        "items": items,
        "raw_text_like_output": raw_prediction or parsed.get("raw_output"),
        "source": "donut",
        "model_name": model_name,
        "status": status,
    }
