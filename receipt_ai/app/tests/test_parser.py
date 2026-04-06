from app.services import parser


def test_parse_prediction_output_with_json():
    output = '<s>{"vendor_name": "Shop", "total_amount": "12.34"}</s>'
    parsed = parser.parse_prediction_output(output)
    assert parsed["vendor_name"] == "Shop"
    assert parsed["total_amount"] == "12.34"


def test_parse_prediction_output_returns_raw_on_failure():
    output = "<s>not a json</s>"
    parsed = parser.parse_prediction_output(output)
    assert parsed["raw_output"].startswith("not a json")
