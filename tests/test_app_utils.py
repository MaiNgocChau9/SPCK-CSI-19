# Kiểm thử lưu/đọc CSV phản hồi ẩn danh (app_utils.save_feedback / load_feedback):
# mỗi lần gửi chỉ ghi đúng một lần, mỗi ý một dòng và giữ nguyên thứ tự ý.
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app_utils import load_feedback, save_feedback


class FeedbackFileTests(unittest.TestCase):
    def test_appends_all_opinions_once_per_submission(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            feedback_path = Path(temp_dir) / "feedback.csv"
            with patch("app_utils.FEEDBACK_PATH", feedback_path):
                predictions = [
                    {
                        "opinion_index": 1,
                        "opinion_text": "Bài tập hơi nhiều.",
                        "aspect": "Khối lượng bài tập",
                        "sentiment": "Tiêu cực",
                        "sentiment_source": "Cụm từ đánh giá",
                        "sentiment_confidence": 0.81,
                        "topic": "Chương trình đào tạo",
                        "topic_source": "Từ khóa chủ đề",
                        "topic_confidence": 0.74,
                    },
                    {
                        "opinion_index": 2,
                        "opinion_text": "Phòng học tạm ổn.",
                        "aspect": "Cơ sở vật chất",
                        "sentiment": "Trung tính",
                        "sentiment_source": "Cụm từ đánh giá",
                        "sentiment_confidence": 0.62,
                        "topic": "Cơ sở vật chất",
                        "topic_source": "Từ khóa chủ đề",
                        "topic_confidence": 0.91,
                    },
                ]
                save_feedback(
                    "submission-1", "Bài tập hơi nhiều, phòng học tạm ổn.", predictions
                )
                save_feedback(
                    "submission-1", "Bài tập hơi nhiều, phòng học tạm ổn.", predictions
                )

                rows = load_feedback()
                content = feedback_path.read_bytes()

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows["feedback_text"].nunique(), 1)
        self.assertEqual(
            rows["opinion_text"].tolist(),
            ["Bài tập hơi nhiều.", "Phòng học tạm ổn."],
        )
        self.assertEqual(rows["sentiment"].tolist(), ["Tiêu cực", "Trung tính"])
        self.assertEqual(content.count(b"\xef\xbb\xbf"), 1)


if __name__ == "__main__":
    unittest.main()
