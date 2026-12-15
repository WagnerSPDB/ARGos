import unittest
from PIL import Image
from types import SimpleNamespace
from core.detector import detect

class Value:
    def __init__(self,v): self.v=v
    def item(self): return self.v
    def tolist(self): return self.v

class Scores:
    def argmax(self): return Value(1)
    def __getitem__(self,i): return Value([.91,.96][i])

class Boxes:
    conf=Scores()
    xyxy=[Value([5,5,20,20]),Value([-1,10,80,110])]
    def __len__(self): return 2

class Model:
    def __init__(self,boxes): self.boxes=boxes
    def predict(self,**kwargs):
        assert kwargs["conf"] == .50 and kwargs["imgsz"] == 640
        return [SimpleNamespace(boxes=self.boxes)]

class TestDetector(unittest.TestCase):
    def test_crop(self):
        d=detect(Model(Boxes()),Image.new("RGB",(100,100)))
        self.assertEqual(d.box,(0,10,80,100))
        self.assertEqual(d.crop_box,(0,0,90,100))
        self.assertEqual(d.crop.size,(90,100))
        self.assertEqual(d.confidence,.96)
    def test_empty(self):
        self.assertIsNone(detect(Model([]),Image.new("RGB",(100,100))).crop)
    def test_low_confidence(self):
        class LowScores(Scores):
            def __getitem__(self,i): return Value(.49)
        boxes = Boxes()
        boxes.conf = LowScores()
        d = detect(Model(boxes),Image.new("RGB",(100,100)))
        self.assertIsNone(d.crop)
        self.assertIsNone(d.box)
