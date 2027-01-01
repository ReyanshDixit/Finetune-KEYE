import unittest
from unittest.mock import MagicMock, patch

from scripts.ollama_layer_calibration import inspect_ps, select_layers, snapshot

SHA = "c" * 64
MODEL = "gemma-calibrated:q4"
MIB = 1 << 20


def trial(request, actual, vram, context=65536, quant="Q4_K_M", digest=SHA):
    return {"requested_layers": request, "effective_layers": actual, "ps": {"models": [{
        "name": MODEL, "digest": digest, "context_length": context, "size": 12 * 1024 * MIB,
        "size_vram": vram * MIB, "details": {"family": "gemma4", "quantization_level": quant},
    }]}}


class CalibrationTests(unittest.TestCase):
    def select(self, rows):
        return select_layers(rows, model=MODEL, sha256=SHA, quantization="Q4_K_M", context=65536,
                             budget_bytes=8 * 1024 * MIB, reserve_bytes=1024 * MIB)

    def test_selects_maximum_verified_not_requested(self):
        result = self.select([trial(0, 0, 0), trial(12, 12, 4000),
                              trial(18, 18, 7000), trial(20, 20, 7300), trial(24, 17, 5000)])
        self.assertEqual(result["num_gpu"], 18)
        self.assertEqual(result["size_vram"], 7000 * MIB)
        self.assertEqual(result["tested"], 5)
        self.assertIn("tested", result["scope"])

    def test_wrong_identity_quantization_context_rejected(self):
        for row in [trial(1, 1, 10, context=32768), trial(1, 1, 10, quant="Q5_K_M"),
                    trial(1, 1, 10, digest="a" * 64)]:
            with self.assertRaises(ValueError):
                self.select([row])

    def test_no_proof_or_wrong_budget_fails(self):
        for rows in [[trial(10, 8, 100)], [trial(20, 20, 8000)],
                     [trial(10, 10, 0)], [trial(0, 0, 0), trial(0, 0, 0)]]:
            with self.assertRaises(ValueError):
                self.select(rows)

    def test_exclusive_inventory(self):
        item = trial(3, 3, 10)["ps"]["models"][0]
        with self.assertRaises(ValueError):
            inspect_ps({"models": [item, item]}, model=MODEL, sha256=SHA, quantization="Q4_K_M", context=65536)

    def test_capture_readonly_loopback(self):
        connection = MagicMock()
        connection.getresponse.return_value.status = 200
        connection.getresponse.return_value.read.return_value = b'{"models":[]}'
        with patch("scripts.ollama_layer_calibration.http.client.HTTPConnection", return_value=connection) as factory:
            self.assertEqual(snapshot(), {"models": []})
        factory.assert_called_once_with("127.0.0.1", 11434, timeout=3)
        connection.request.assert_called_once_with("GET", "/api/ps", headers={"Accept": "application/json"})
        connection.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
