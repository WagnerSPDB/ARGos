from dataclasses import dataclass
from math import floor, ceil, isfinite
from time import perf_counter
from PIL import Image, ImageDraw
from pathlib import Path

WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "Yolov11n_TCC.pt"

CONFIDENCE = 0.50
IMGSZ = 640
CROP_MARGIN = 10

@dataclass
class Detection:
    annotated: Image.Image
    crop: Image.Image | None
    confidence: float | None
    elapsed_ms: float
    box: tuple | None
    crop_box: tuple | None = None

def load_detector(path=WEIGHTS):
    from ultralytics import YOLO
    if not path.is_file():
        raise FileNotFoundError(str(path))
    model = YOLO(str(path))
    if model.task != "detect" or len(model.names) != 1:
        raise ValueError("Esperado um detector de classe única (disco óptico).")
    return model

def detect(model, image):
    start = perf_counter()
    result = model.predict(source=image, conf=CONFIDENCE, imgsz=IMGSZ, device="cpu", verbose=False, save=False)[0]
    ms = (perf_counter()-start)*1000
    annotated = image.copy()
    if result.boxes is None or len(result.boxes)==0:
        return Detection(annotated,None,None,ms,None)
    i = int(result.boxes.conf.argmax().item())
    score = float(result.boxes.conf[i].item())
    x1,y1,x2,y2 = result.boxes.xyxy[i].tolist()
    if not isfinite(score) or score < CONFIDENCE or not all(map(isfinite, (x1,y1,x2,y2))):
        return Detection(annotated,None,None,ms,None)
    box = (max(0,floor(x1)),max(0,floor(y1)),min(image.width,ceil(x2)),min(image.height,ceil(y2)))
    if box[2]<=box[0] or box[3]<=box[1]:
        return Detection(annotated,None,None,ms,None)
    ImageDraw.Draw(annotated).rectangle(box,outline="#00FF80",width=max(3,min(image.size)//150))
    crop_box = (max(0,box[0]-CROP_MARGIN),max(0,box[1]-CROP_MARGIN),
                min(image.width,box[2]+CROP_MARGIN),min(image.height,box[3]+CROP_MARGIN))
    return Detection(annotated,image.crop(crop_box),score,ms,box,crop_box)
