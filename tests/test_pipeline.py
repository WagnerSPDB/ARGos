import unittest
from io import BytesIO
from PIL import Image
from core.pipeline import prepare_image
class TestPipeline(unittest.TestCase):
    def test_preview(self):
        buf = BytesIO()
        Image.new("RGB", (1200,600)).save(buf, format="PNG")
        result = prepare_image(buf.getvalue())
        self.assertEqual(result.original.size,(1200,600))
        self.assertEqual(result.preview.size,(300,150))
    def test_portrait(self):
        buf = BytesIO()
        original = Image.new("RGB",(400,1200),(9,34,56))
        original.save(buf,format="PNG")
        result = prepare_image(buf.getvalue())
        self.assertEqual(result.original.size,(400,1200))
        self.assertEqual(result.preview.size,(100,300))
        self.assertEqual(result.original.tobytes(),original.tobytes())
    def test_small_image_not_enlarged(self):
        buf = BytesIO()
        Image.new("RGB",(90,60)).save(buf,format="PNG")
        result=prepare_image(buf.getvalue())
        self.assertEqual(result.preview.size,(90,60))
    def test_invalid(self):
        with self.assertRaises(OSError):
            prepare_image(b"invalid")
if __name__ == "__main__":
    unittest.main()
