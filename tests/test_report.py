from datetime import datetime, timezone
import unittest
from PIL import Image
from core.detector import Detection
from core.classifier import Classification
from core.report import generate_report, report_fields

class TestReport(unittest.TestCase):
    def setUp(self):
        self.original = Image.new("RGB", (600, 480), "#815d49")
        self.det = Detection(self.original.copy(), self.original.crop((100, 100, 220, 230)),
                             .94, 34.5, (110, 110, 210, 220), (100, 100, 220, 230))
        self.now = datetime(2026, 12, 15, 4, 0, tzinfo=timezone.utc)
        self.positive = Classification(.8234, True, 67.8, None)
        self.negative = Classification(.03, False, 35., None)
        self.no_disk = Detection(self.original.copy(), None, None, 28., None)

    def test_classifications(self):
        self.assertEqual(report_fields(self.det, self.positive)["classifier_status"], "Triagem positiva")
        self.assertEqual(report_fields(self.det, self.negative)["classifier_status"], "Triagem negativa")

    def test_unclassified(self):
        for d, label in [(self.det, "Não concluída"), (self.no_disk, "Não realizada"), (None, "Não realizada")]:
            f = report_fields(d, None)
            self.assertEqual(f["classifier_status"], label)
            self.assertEqual(f["score"], "Não disponível")
            self.assertEqual(f["classifier_time"], "Não disponível")
        self.assertEqual(report_fields(self.no_disk, None)["confidence"], "Não disponível")
        self.assertEqual(report_fields(None, None)["yolo_time"], "Não disponível")

    def test_generate_pdf_all_states(self):
        for det, pred in [(self.det,self.positive),(self.det,self.negative),
                          (self.det,None),(self.no_disk,None),(None,None)]:
            with self.subTest(det=det is not None, pred=pred is not None):
                pdf = generate_report("Teste <&> imagem.jpg", self.original, det, pred,
                                      self.now, "a" * 64)
                self.assertTrue(pdf.startswith(b"%PDF-"))
                self.assertIn(b"%%EOF", pdf[-20:])
                self.assertGreater(len(pdf), 2000)
