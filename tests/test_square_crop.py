import unittest
from core.detector import square_crop_box
from PIL import Image


class TestSquareCrop(unittest.TestCase):
    def check_contains(self, original, square, size):
        self.assertIsNotNone(square)
        x0,y0,x1,y1 = square
        w,h = size
        self.assertEqual(x1-x0, y1-y0)
        self.assertGreaterEqual(x0,0)
        self.assertGreaterEqual(y0,0)
        self.assertLessEqual(x1,w)
        self.assertLessEqual(y1,h)
        self.assertLessEqual(x0,original[0])
        self.assertLessEqual(y0,original[1])
        self.assertGreaterEqual(x1,original[2])
        self.assertGreaterEqual(y1,original[3])
        self.assertEqual(x1-x0,max(original[2]-original[0],original[3]-original[1]))

    def test_tall_detection(self):
        original = (50,30,90,100)
        square = square_crop_box(original,(200,200))
        self.assertEqual(square,(35,30,105,100))
        self.check_contains(original,square,(200,200))

    def test_wide_detection(self):
        original = (20,55,100,95)
        square = square_crop_box(original,(200,200))
        self.assertEqual(square,(20,35,100,115))
        self.check_contains(original,square,(200,200))

    def test_corners(self):
        for original in [(0,0,20,70),(80,0,100,70),(0,80,70,100),(30,80,100,100)]:
            with self.subTest(original=original):
                self.check_contains(original,square_crop_box(original,(100,100)),(100,100))

    def test_square_unchanged(self):
        box = (5,5,65,65)
        self.assertEqual(square_crop_box(box,(100,100)),box)

    def test_insufficient_space(self):
        self.assertIsNone(square_crop_box((5,0,95,40),(100,50)))

    def test_no_detection(self):
        self.assertIsNone(square_crop_box(None,(100,100)))

    def test_invalid_crop(self):
        with self.assertRaises(ValueError):
            square_crop_box((-1,0,8,8),(10,10))

    def test_uses_real_pixels_no_padding(self):
        image = Image.new("RGB",(100,100),(13,27,51))
        box = square_crop_box((5,10,20,45),image.size)
        roi = image.crop(box)
        self.assertEqual(roi.size,(35,35))
        self.assertEqual(roi.getextrema(),((13,13),(27,27),(51,51)))

    def test_many_valid_rectangles(self):
        import random
        rand=random.Random(42)
        for _ in range(1000):
            w,h = rand.randint(2,300),rand.randint(2,300)
            x0,y0=rand.randrange(w),rand.randrange(h)
            x1,y1=rand.randint(x0+1,w),rand.randint(y0+1,h)
            box=(x0,y0,x1,y1)
            out=square_crop_box(box,(w,h))
            if max(x1-x0,y1-y0)>min(w,h):
                self.assertIsNone(out)
            else:
                self.check_contains(box,out,(w,h))


if __name__=="__main__":
    unittest.main()
