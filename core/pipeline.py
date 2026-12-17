from PIL import Image, ImageOps
from dataclasses import dataclass
from time import perf_counter
from io import BytesIO

@dataclass
class Preview:
    original: Image.Image
    preview: Image.Image
    elapsed: float

def prepare_image(data: bytes) -> Preview:
    start = perf_counter()
    with Image.open(BytesIO(data)) as source:
        if source.width * source.height > 25_000_000:
            raise ValueError("Imagem excede 25 megapixels.")
        image = ImageOps.exif_transpose(source).convert("RGB")
    preview = image.copy()
    preview.thumbnail((300, 300))
    return Preview(image, preview, perf_counter()-start)
