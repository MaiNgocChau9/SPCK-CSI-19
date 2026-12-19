# Kiểm thử lưu/đọc CSV phản hồi ẩn danh và quản lý giáo viên (app_utils):
# mỗi lần gửi chỉ ghi đúng một lần, mỗi ý một dòng, giữ nguyên thứ tự ý,
# lưu được giáo viên nhận xét, xóa theo lần gửi và thêm/bớt giáo viên.
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app_utils import (
    DEFAULT_TEACHER,
    FEEDBACK_COLUMNS,
    add_teacher,
    delete_feedback,
    load_feedback,
    load_teachers,
    remove_teacher,
    save_feedback,
)

PREDICTIONS = [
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


class FeedbackFileTests(unittest.TestCase):
    def test_appends_all_opinions_once_per_submission(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            feedback_path = Path(temp_dir) / "feedback.csv"
            with patch("app_utils.FEEDBACK_PATH", feedback_path):
                save_feedback(
                    "submission-1", "Bài tập hơi nhiều, phòng học tạm ổn.", PREDICTIONS
                )
                save_feedback(
                    "submission-1", "Bài tập hơi nhiều, phòng học tạm ổn.", PREDICTIONS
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

    def test_saves_session_date_and_teacher(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            feedback_path = Path(temp_dir) / "feedback.csv"
            with patch("app_utils.FEEDBACK_PATH", feedback_path):
                save_feedback(
                    "submission-1",
                    "Bài tập hơi nhiều, phòng học tạm ổn.",
                    PREDICTIONS,
                    session_date="2026-12-10",
                    teacher="Cô Lan",
                )
                rows = load_feedback()

        self.assertEqual(rows["session_date"].tolist(), ["2026-12-10", "2026-12-10"])
        self.assertEqual(rows["teacher"].tolist(), ["Cô Lan", "Cô Lan"])

    def test_deletes_every_opinion_of_one_submission(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            feedback_path = Path(temp_dir) / "feedback.csv"
            with patch("app_utils.FEEDBACK_PATH", feedback_path):
                save_feedback(
                    "submission-1",
                    "Bài tập hơi nhiều, phòng học tạm ổn.",
                    PREDICTIONS,
                    teacher="Cô Lan",
                )
                save_feedback(
                    "submission-2",
                    "Bài tập hơi nhiều.",
                    PREDICTIONS[:1],
                )

                removed = delete_feedback("submission-1")
                rows = load_feedback()
                raw = feedback_path.read_text(encoding="utf-8-sig")
                missing = delete_feedback("missing-token")

        self.assertEqual(removed, 2)
        self.assertEqual(missing, 0)
        self.assertEqual(rows["submission_token"].tolist(), ["submission-2"])
        self.assertTrue(rows["teacher"].isna().all() or (rows["teacher"] == "").all())
        self.assertNotIn("nan", raw.lower())

    def test_old_csv_without_teacher_is_migrated_on_save(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            feedback_path = Path(temp_dir) / "feedback.csv"
            old_columns = [c for c in FEEDBACK_COLUMNS if c != "teacher"]
            old_row = {
                "submission_token": "old-1",
                "opinion_index": 1,
                "created_at": "2026-12-01T01:00:00+00:00",
                "feedback_text": "Cũ.",
                "opinion_text": "Cũ.",
                "aspect": "Khác",
                "sentiment": "Trung tính",
                "sentiment_source": "Model",
                "sentiment_confidence": 0.6,
                "topic": "Khác",
                "topic_source": "Model",
                "topic_confidence": 0.6,
                "session_date": "2026-12-01",
            }
            with feedback_path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=old_columns)
                writer.writeheader()
                writer.writerow(old_row)

            with patch("app_utils.FEEDBACK_PATH", feedback_path):
                before = load_feedback()
                save_feedback(
                    "new-1",
                    "Bài tập hơi nhiều.",
                    PREDICTIONS[:1],
                    session_date="2026-12-10",
                    teacher="Thầy Minh",
                )
                after = load_feedback()

        self.assertEqual(len(before), 1)
        self.assertEqual(before["teacher"].tolist(), [""])
        self.assertEqual(len(after), 2)
        by_token = after.set_index("submission_token")
        self.assertEqual(by_token.loc["old-1", "teacher"], "")
        self.assertEqual(by_token.loc["new-1", "teacher"], "Thầy Minh")


class TeacherManagementTests(unittest.TestCase):
    def test_defaults_add_unique_and_remove(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            teachers_path = Path(temp_dir) / "teachers.csv"
            with patch("app_utils.TEACHERS_PATH", teachers_path):
                self.assertEqual(load_teachers(), [DEFAULT_TEACHER])

                add_teacher("  Cô   Lan ")
                add_teacher("Thầy Minh")
                self.assertEqual(
                    load_teachers(), [DEFAULT_TEACHER, "Cô Lan", "Thầy Minh"]
                )
                with self.assertRaisesRegex(ValueError, "đã có"):
                    add_teacher("cô lan")

                self.assertTrue(remove_teacher("Cô Lan"))
                self.assertEqual(load_teachers(), [DEFAULT_TEACHER, "Thầy Minh"])
                self.assertFalse(remove_teacher("Không có"))

                remove_teacher(DEFAULT_TEACHER)
                remove_teacher("Thầy Minh")
                self.assertEqual(load_teachers(), [])
                self.assertTrue(teachers_path.is_file())

    def test_rejects_empty_or_too_long_teacher_name(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            teachers_path = Path(temp_dir) / "teachers.csv"
            with patch("app_utils.TEACHERS_PATH", teachers_path):
                with self.assertRaisesRegex(ValueError, "không được để trống"):
                    add_teacher("   ")
                with self.assertRaisesRegex(ValueError, "tối đa 80"):
                    add_teacher("a" * 81)


if __name__ == "__main__":
    unittest.main()
