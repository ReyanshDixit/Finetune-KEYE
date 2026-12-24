"""Offline checks for contracts/usage.schema.json. Stdlib only; no network."""
import json
import math
import unittest
from pathlib import Path

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "contracts" / "usage.schema.json"
REQUIRED_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "retrieval_tokens",
    "compression_ratio",
)
INTEGER_FIELDS = REQUIRED_FIELDS[:4]


def load_schema():
    raw = SCHEMA_PATH.read_text(encoding="utf-8")
    return json.loads(raw), raw


def is_json_integer(value):
    return type(value) is int


def is_json_number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def validate_usage(payload, schema):
    """Validate a usage object against the published v1 schema subset."""
    errors = []
    if not isinstance(payload, dict):
        return ["payload must be an object"]
    properties = schema["properties"]
    if schema.get("additionalProperties") is False:
        extra = sorted(set(payload) - set(properties))
        if extra:
            errors.append("additional properties: " + ", ".join(extra))
    for field in schema["required"]:
        if field not in payload:
            errors.append("missing " + field)
    for field, value in payload.items():
        spec = properties.get(field)
        if spec is None:
            continue
        expected = spec["type"]
        if expected == "integer":
            if not is_json_integer(value):
                errors.append(field + " must be an integer")
                continue
        elif expected == "number":
            if not is_json_number(value):
                errors.append(field + " must be a number")
                continue
        else:
            errors.append(field + " has unsupported schema type")
            continue
        if "minimum" in spec and value < spec["minimum"]:
            errors.append(field + " below minimum")
        if "maximum" in spec and value > spec["maximum"]:
            errors.append(field + " above maximum")
    return errors


VALID_PAYLOADS = (
    {
        "prompt_tokens": 120,
        "completion_tokens": 32,
        "cached_tokens": 80,
        "retrieval_tokens": 24,
        "compression_ratio": 0.5,
    },
    {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "retrieval_tokens": 0,
        "compression_ratio": 1.0,
    },
    {
        "prompt_tokens": 16,
        "completion_tokens": 4,
        "cached_tokens": 0,
        "retrieval_tokens": 8,
        "compression_ratio": 0,
    },
    {
        "prompt_tokens": 16,
        "completion_tokens": 4,
        "cached_tokens": 16,
        "retrieval_tokens": 8,
        "compression_ratio": 1,
    },
)


class UsageContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema, cls.raw = load_schema()

    def test_schema_file_is_valid_json_object(self):
        self.assertTrue(SCHEMA_PATH.is_file())
        parsed = json.loads(self.raw)
        self.assertIsInstance(parsed, dict)
        self.assertEqual(parsed, self.schema)

    def test_schema_is_closed_v1_object_with_exact_required_fields(self):
        self.assertEqual(self.schema.get("type"), "object")
        self.assertIs(self.schema.get("additionalProperties"), False)
        self.assertEqual(tuple(self.schema.get("required")), REQUIRED_FIELDS)
        self.assertEqual(set(self.schema.get("properties", {})), set(REQUIRED_FIELDS))
        self.assertIn("Version 1", self.schema.get("description", ""))

    def test_integer_token_fields_have_expected_type_and_bounds(self):
        for field in INTEGER_FIELDS:
            spec = self.schema["properties"][field]
            self.assertEqual(spec.get("type"), "integer", field)
            self.assertEqual(spec.get("minimum"), 0, field)
            self.assertNotIn("maximum", spec)

    def test_compression_ratio_bounds_and_definition(self):
        spec = self.schema["properties"]["compression_ratio"]
        self.assertEqual(spec.get("type"), "number")
        self.assertEqual(spec.get("minimum"), 0)
        self.assertEqual(spec.get("maximum"), 1)
        description = spec.get("description", "")
        self.assertIn("compressed_retrieval_tokens / raw_retrieval_tokens", description)
        self.assertIn("1.0", description)

    def test_valid_payloads_are_accepted(self):
        for payload in VALID_PAYLOADS:
            with self.subTest(payload=payload):
                self.assertEqual(validate_usage(payload, self.schema), [])

    def test_missing_required_field_is_rejected(self):
        payload = dict(VALID_PAYLOADS[0])
        del payload["cached_tokens"]
        errors = validate_usage(payload, self.schema)
        self.assertTrue(any("cached_tokens" in error for error in errors))

    def test_additional_property_is_rejected(self):
        payload = dict(VALID_PAYLOADS[0])
        payload["total_tokens"] = 152
        errors = validate_usage(payload, self.schema)
        self.assertTrue(any("additional properties" in error for error in errors))

    def test_negative_and_out_of_range_values_are_rejected(self):
        negative = dict(VALID_PAYLOADS[0], prompt_tokens=-1)
        self.assertTrue(validate_usage(negative, self.schema))
        too_high = dict(VALID_PAYLOADS[0], compression_ratio=1.01)
        self.assertTrue(validate_usage(too_high, self.schema))
        too_low = dict(VALID_PAYLOADS[0], compression_ratio=-0.01)
        self.assertTrue(validate_usage(too_low, self.schema))

    def test_wrong_types_are_rejected(self):
        as_string = dict(VALID_PAYLOADS[0], completion_tokens="32")
        self.assertTrue(validate_usage(as_string, self.schema))
        as_float = dict(VALID_PAYLOADS[0], retrieval_tokens=8.5)
        self.assertTrue(validate_usage(as_float, self.schema))
        as_bool = dict(VALID_PAYLOADS[0], cached_tokens=True)
        self.assertTrue(validate_usage(as_bool, self.schema))
        ratio_bool = dict(VALID_PAYLOADS[0], compression_ratio=False)
        self.assertTrue(validate_usage(ratio_bool, self.schema))
        self.assertTrue(validate_usage(["not", "an", "object"], self.schema))


if __name__ == "__main__":
    unittest.main()
