from pathlib import Path
from urllib.request import urlretrieve
from tempfile import NamedTemporaryFile

VIT_URL = (
    "https://github.com/WagnerSPDB/ARGos/releases/download/"
    "argos_vit_weights/ViT_B16_TCC.pth"
)


def garantir_pesos_vit(path):
    path = Path(path)

    if path.is_file():
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    with NamedTemporaryFile(
        dir=path.parent, suffix=".part", delete=False
    ) as arquivo:
        temporario = Path(arquivo.name)

    try:
        print("Baixando pesos do ViT-B/16...")

        urlretrieve(VIT_URL, str(temporario))

        temporario.replace(path)

        print("Download concluído!")

    finally:
        temporario.unlink(missing_ok=True)