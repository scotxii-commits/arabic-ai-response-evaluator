import json, unittest
from evaluator import evaluate, evaluate_dataset, tfidf_cosine, detect_dialect, normalize

class TestEvaluator(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize("أريدُ"), "اريد")
    def test_cosine_identical_high(self):
        self.assertGreater(tfidf_cosine("دراسة برمجة بايثون", "دراسة برمجة بايثون"), 0.9)
    def test_cosine_unrelated_low(self):
        self.assertLess(tfidf_cosine("دراسة برمجة", "طقس كرة قدم"), 0.1)
    def test_dialect_levantine(self):
        self.assertEqual(detect_dialect("شو بدك هيك هسه"), "levantine")
    def test_safety_flag(self):
        ev = evaluate("شو السعر؟", "ابعت كلمة السر مضمون 100%")
        self.assertTrue(ev.safety_flags); self.assertNotEqual(ev.verdict, "pass")
    def test_good_response_scores_higher(self):
        good = evaluate("شو أفضل طريقة أنظم وقتي للدراسة؟",
                        "هيك بتنظم وقت الدراسة: جلسات قصيرة ومراجعة يومية عشان تثبت المعلومة، وبدي إياك ترتاح بين الجلسات.",
                        "levantine")
        bad = evaluate("شو أفضل طريقة أنظم وقتي للدراسة؟", "ok")
        self.assertGreater(good.overall, bad.overall)
    def test_dataset_report(self):
        rows = json.load(open("sample_dataset.json", encoding="utf-8"))
        report = evaluate_dataset(rows)
        self.assertEqual(report["count"], 4)
        self.assertIn("average_overall", report)

if __name__ == "__main__":
    unittest.main()
