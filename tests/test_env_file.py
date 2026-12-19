# Kiểm thử đọc file .env cục bộ (app_utils.load_env_file):
# bỏ qua dòng trống/chú thích, xử lý dấu ngoặc kép và không ghi đè biến môi
# trường đã có sẵn trên máy.
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app_utils import load_env_file


class EnvFileTests(unittest.TestCase):
    def test_loads_values_without_overriding_existing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            env_path = Path(temp_dir) / ".env"
            env_path.write_text(
                "# comment\n"
                "\n"
                "ENV_TEST_KEY=hello\n"
                'export ENV_TEST_QUOTED="world"\n'
                "ENV_TEST_EXISTING=from-file\n"
                "ENV_TEST_EMPTY=\n",
                encoding="utf-8-sig",
            )
            with patch.dict(
                os.environ,
                {"ENV_TEST_EXISTING": "real-env"},
                clear=False,
            ):
                os.environ.pop("ENV_TEST_KEY", None)
                os.environ.pop("ENV_TEST_QUOTED", None)
                os.environ.pop("ENV_TEST_EMPTY", None)
                load_env_file(env_path)

                self.assertEqual(os.environ.get("ENV_TEST_KEY"), "hello")
                self.assertEqual(os.environ.get("ENV_TEST_QUOTED"), "world")
                self.assertEqual(os.environ.get("ENV_TEST_EXISTING"), "real-env")
                self.assertNotIn("ENV_TEST_EMPTY", os.environ)

    def test_missing_file_is_ignored(self):
        load_env_file(Path("does-not-exist-anywhere") / ".env")


if __name__ == "__main__":
    unittest.main()
