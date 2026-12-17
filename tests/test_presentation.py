import unittest
from types import SimpleNamespace
from core.presentation import result_notice


class TestResultNotice(unittest.TestCase):
    def setUp(self):
        self.detected = SimpleNamespace(crop=object())
        self.not_detected = SimpleNamespace(crop=None)

    def test_positive(self):
        notice = result_notice(self.detected, SimpleNamespace(positive=True, score=.2))
        self.assertEqual(notice.title, "Triagem positiva")
        self.assertEqual(notice.status, "warning")
        self.assertEqual(notice.score, .2)

    def test_negative(self):
        notice = result_notice(self.detected, SimpleNamespace(positive=False, score=.01))
        self.assertEqual(notice.title, "Triagem negativa")
        self.assertEqual(notice.status, "success")
        self.assertIn("não exclui", notice.message)
        self.assertEqual(notice.score, .01)

    def test_detection_failure(self):
        notice = result_notice(None, None)
        self.assertEqual(notice.status, "error")
        self.assertIsNone(notice.score)

    def test_no_disk(self):
        notice = result_notice(self.not_detected, None)
        self.assertEqual(notice.title, "Disco óptico não localizado")
        self.assertIn("Nenhuma classificação", notice.message)
        self.assertIsNone(notice.score)

    def test_classification_failure(self):
        notice = result_notice(self.detected, None)
        self.assertEqual(notice.title, "Análise inconclusiva")
        self.assertIn("não foi possível concluir a classificação", notice.message)
        self.assertIsNone(notice.score)
