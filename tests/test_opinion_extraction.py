# Kiểm thử tách phản hồi hỗn hợp thành từng ý và phân loại cảm xúc / khía cạnh
# cho từng ý (app_utils.split_opinions, predict_opinions), không cần model thật.
import unittest

import numpy as np

from app_utils import predict_opinions, split_opinions


class MockClassifier:
    def __init__(self, classes):
        self.classes_ = np.array(classes)


class MockModel:
    def __init__(self, classes, probabilities):
        self.named_steps = {"classifier": MockClassifier(classes)}
        self.probabilities = np.array(probabilities)

    def predict_proba(self, texts):
        return np.tile(self.probabilities, (len(texts), 1))


class OpinionExtractionTests(unittest.TestCase):
    def setUp(self):
        self.models = {
            "sentiment": MockModel([0, 1, 2], [0.2, 0.6, 0.2]),
            "topic": MockModel([0, 1, 2, 3], [0.1, 0.1, 0.1, 0.7]),
        }

    def test_splits_and_labels_mixed_feedback_per_opinion(self):
        text = (
            "gv giảng bài dễ hiểu nhưng hơi nhiều bài tập, "
            "cơ sở vật chật tạm ổn"
        )

        opinions = predict_opinions(text, self.models)

        self.assertEqual(
            [opinion["opinion_text"] for opinion in opinions],
            [
                "gv giảng bài dễ hiểu",
                "hơi nhiều bài tập",
                "cơ sở vật chật tạm ổn",
            ],
        )
        self.assertEqual(
            [opinion["sentiment"] for opinion in opinions],
            ["Tích cực", "Tiêu cực", "Trung tính"],
        )
        self.assertEqual(
            [opinion["aspect"] for opinion in opinions],
            ["Giảng viên", "Khối lượng bài tập", "Cơ sở vật chất"],
        )

    def test_practical_examples_are_not_misread_as_negative(self):
        # "tế" trong "thực tế" không được lẫn với "tệ" (ý xấu) sau khi bỏ dấu;
        # mock model nghiêng về "Trung tính" nên kết quả phải đến từ luật.
        opinions = predict_opinions(
            "Giáo viên thường xuyên đưa ra ví dụ thực tế.", self.models
        )
        self.assertEqual(opinions[0]["sentiment"], "Tích cực")

        opinions = predict_opinions("Phòng học tệ quá.", self.models)
        self.assertEqual(opinions[0]["sentiment"], "Tiêu cực")

    def test_keeps_same_aspect_comma_list_as_one_opinion(self):
        self.assertEqual(
            split_opinions("Thầy giảng bài dễ hiểu, nhiệt tình."),
            ["Thầy giảng bài dễ hiểu, nhiệt tình"],
        )

    def test_empty_input_has_no_opinions(self):
        self.assertEqual(split_opinions("  "), [])

    def test_rejects_text_without_an_opinion_clause(self):
        with self.assertRaisesRegex(ValueError, "Không tìm thấy nội dung"):
            predict_opinions("... , ;", self.models)


if __name__ == "__main__":
    unittest.main()
