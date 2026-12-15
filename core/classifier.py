"""Inferência do checkpoint ViT-B/16 definitivo (notebook 05)."""
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import perf_counter

WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "ViT_B16_TCC.pth"
THRESHOLD = 0.101011574268341
SIZE = 224

@dataclass(frozen=True)
class Classification:
    score: float
    positive: bool
    elapsed_ms: float
    model_input: object

def is_positive(score):
    if not isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Escore inválido.")
    return score >= THRESHOLD

def validate_checkpoint(ckpt):
    expected = {
        "architecture": "vit_b16",
        "stage": "final_full_development_refit",
        "run_tag": "principal_final_refit_v1",
        "epoch": 10,
        "input_size": 224,
        "clahe": True,
        "clahe_clip": 2.0,
    }
    for key, value in expected.items():
        if ckpt.get(key) != value:
            raise ValueError(f"Checkpoint incompatível: {key} deve ser {value!r}.")
    if tuple(ckpt.get("clahe_grid", ())) != (8, 8):
        raise ValueError("Grade CLAHE incompatível.")
    hp = ckpt.get("hyperparameters", {})
    for k, v in {"learning_rate": 0.0001, "effective_batch": 32,
                 "weight_decay": 0.0001, "optimizer": "AdamW"}.items():
        if hp.get(k) != v:
            raise ValueError(f"Hiperparâmetro incompatível: {k}.")
    mean, std = ckpt["mean"], ckpt["std"]
    if (len(mean) != 3 or len(std) != 3 or
        not all(isfinite(float(m)) and 0 <= float(m) <= 1 for m in mean) or
        not all(isfinite(float(s)) and float(s) > 0 for s in std)):
        raise ValueError("Normalização RGB inválida.")
    if not isinstance(ckpt.get("model_state_dict"), dict):
        raise ValueError("Checkpoint sem model_state_dict.")
    return tuple(map(float, mean)), tuple(map(float, std))

def load_classifier(path=WEIGHTS):
    import torch
    from torchvision.models import vit_b_16
    from torch import nn
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    mean, std = validate_checkpoint(ckpt)
    model = vit_b_16(weights=None)
    model.heads.head = nn.Linear(model.heads.head.in_features, 2)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model.cpu().eval(), mean, std

def prepare_crop(image):
    import cv2
    import numpy as np
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(image).convert("RGB")
    a = np.asarray(im, dtype=np.uint8)
    l, a, b = cv2.split(cv2.cvtColor(a, cv2.COLOR_RGB2LAB))
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    im = Image.fromarray(cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB))
    return ImageOps.pad(im, (SIZE, SIZE), method=Image.Resampling.BICUBIC, color=(0,0,0))

def classify(model, crop, mean, std):
    import torch
    from torchvision import transforms as T
    if crop is None or crop.width <= 0 or crop.height <= 0:
        raise ValueError("Classificação requer um recorte válido do disco óptico.")
    tic = perf_counter()
    prepared = prepare_crop(crop)
    x = T.Normalize(mean, std)(T.ToTensor()(prepared)).unsqueeze(0)
    with torch.inference_mode():
        logits = model(x)
        if tuple(logits.shape) != (1,2):
            raise ValueError("Esperadas duas saídas do classificador.")
        score = float(torch.softmax(logits.float(), dim=1)[0,1].item())
    return Classification(score, is_positive(score), (perf_counter()-tic)*1000, prepared)
