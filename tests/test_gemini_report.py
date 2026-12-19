# Kiểm thử gọi Gemini API trong app_utils.generate_report_text():
# gửi key qua header, gửi đúng prompt, hiện thông báo lỗi HTTP và chặn khi thiếu key.
import io
import json
import unittest
import urllib.error
from unittest.mock import patch

import app_utils
from app_utils import generate_report_text


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self._payload, ensure_ascii=False).encode("utf-8")


class GeminiReportTests(unittest.TestCase):
    def test_returns_report_text_and_sends_key_header(self):
        captured = {}

        def fake_urlopen(request, timeout=None):
            captured["url"] = request.full_url
            captured["key"] = request.get_header("X-goog-api-key")
            captured["body"] = json.loads(request.data.decode("utf-8"))
            return _FakeResponse(
                {
                    "candidates": [
                        {"content": {"parts": [{"text": "## Kết luận\nỔn."}]}}
                    ]
                }
            )

        with patch.object(app_utils.urllib.request, "urlopen", fake_urlopen):
            text = generate_report_text("test-key", "gemini-test", "prompt mẫu")

        self.assertEqual(text, "## Kết luận\nỔn.")
        self.assertIn("models/gemini-test:generateContent", captured["url"])
        self.assertEqual(captured["key"], "test-key")
        self.assertEqual(
            captured["body"]["contents"][0]["parts"][0]["text"], "prompt mẫu"
        )
        self.assertIn(
            "parts", captured["body"]["systemInstruction"]
        )

    def test_http_error_surfaces_gemini_message(self):
        def failing_urlopen(request, timeout=None):
            raise urllib.error.HTTPError(
                request.full_url,
                429,
                "Too Many Requests",
                hdrs=None,
                fp=io.BytesIO(
                    json.dumps(
                        {"error": {"message": "quota exceeded"}}
                    ).encode("utf-8")
                ),
            )

        with patch.object(app_utils.urllib.request, "urlopen", failing_urlopen):
            with self.assertRaisesRegex(RuntimeError, "429.*quota exceeded"):
                generate_report_text("test-key", "gemini-test", "prompt")

    def test_missing_key_raises(self):
        with self.assertRaisesRegex(ValueError, "Chưa có Gemini API key"):
            generate_report_text("", "gemini-test", "prompt")


if __name__ == "__main__":
    unittest.main()
