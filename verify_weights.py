"""Executar no Docker para conferir pesos reais e passagem de uma entrada sintética."""
from core.detector import load_detector
from core.classifier import load_classifier, classify, THRESHOLD
from PIL import Image

def main():
    load_detector()
    print("YOLO11n: peso carregado.", flush=True)
    model, mean, std = load_classifier()
    print("ViT-B/16: checkpoint carregado estritamente.", flush=True)
    print("Normalização RGB:", mean, std, flush=True)
    out = classify(model, Image.new("RGB",(300,280),(128,64,32)), mean, std)
    print("Teste sintético: entrada", out.model_input.size, "escore", out.score, "limiar", THRESHOLD)
    print("OK — teste técnico, não uma avaliação de desempenho clínico.")

if __name__ == "__main__":
    main()
