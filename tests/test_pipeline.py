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
        self.assertEqual(result.preview.size,(768,384))
    def test_invalid(self):
        with self.assertRaises(OSError):
            prepare_image(b"invalid")
if __name__ == "__main__":
    unittest.main()
