import streamlit as st
from core.pipeline import prepare_image
from core.detector import WEIGHTS as YOLO_WEIGHTS, CONFIDENCE, IMGSZ, CROP_MARGIN, load_detector, detect
from core.classifier import WEIGHTS as VIT_WEIGHTS, THRESHOLD, load_classifier, classify
from PIL import Image
from hashlib import sha256
from io import BytesIO
from threading import Lock

st.set_page_config(page_title="ARGos", page_icon="👁️", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1180px; padding-top: 2rem;}
[data-testid="stSidebar"] {border-right: 1px solid #dce5ed;}
.hero {background:#0f2941;color:white;border-radius:16px;padding:26px 30px;margin-bottom:20px;}
.hero h1 {color:white;font-size:2.2rem;margin:0;}
.hero p {color:#d4e8f2;margin:7px 0 0;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def cached_detector(path, version):
    return load_detector(path), Lock()

@st.cache_resource
def cached_classifier(path, version):
    model, mean, std = load_classifier(path)
    return model, mean, std, Lock()

def version(path):
    if path.is_file():
        info = path.stat()
        return (info.st_mtime_ns, info.st_size)
    return None

with st.sidebar:
    st.title("ARGos")
    st.caption("Análise Retiniana de Glaucoma")
    page = st.radio("Navegação", ["Nova análise", "Metodologia", "Sobre o sistema"])
    st.divider()
    st.warning("Protótipo de pesquisa")
    st.caption("YOLO11n + ViT-B/16 • CPU")
    for name, path in [("Detector YOLO11n", YOLO_WEIGHTS), ("Classificador ViT-B/16", VIT_WEIGHTS)]:
        if path.is_file():
            st.success(f"{name}: arquivo encontrado")
        else:
            st.error(f"{name}: falta {path.name}")
    st.caption(f"Confiança mínima YOLO: {CONFIDENCE:.2f}")
    st.caption(f"Limiar ViT: {THRESHOLD:.4f}")
    st.caption("Versão 0.3")

if page == "Nova análise":
    st.markdown('<div class="hero"><h1>Nova análise</h1><p>Localização do disco óptico e classificação de imagens de fundoscopia.</p></div>', unsafe_allow_html=True)
    st.info("Uso exclusivamente acadêmico. O resultado é uma estimativa do modelo, não um diagnóstico médico.")
    upload = st.file_uploader("Carregue uma imagem de fundoscopia completa", type=["jpg","jpeg","png"], help="Até 20 MB e 25 megapixels.")
    if upload is None:
        st.session_state.pop("analysis", None)
        st.session_state.pop("signature", None)
    else:
        data = upload.getvalue()
        try:
            if len(data) > 20 * 1024 * 1024:
                raise ValueError("Arquivo excede 20 MB.")
            preview = prepare_image(data)
        except (ValueError, OSError, RuntimeError, Image.DecompressionBombError):
            st.error("Imagem inválida ou acima dos limites permitidos.")
            st.session_state.pop("analysis", None)
            st.session_state.pop("signature", None)
        else:
            left, right = st.columns([2,1])
            with left:
                st.image(preview.preview, caption="Imagem original", use_container_width=True)
            with right:
                st.subheader("Informações da imagem")
                st.write(f"Arquivo: {upload.name}")
                st.metric("Resolução", f"{preview.original.width} × {preview.original.height}")
                st.metric("Tamanho", f"{len(data)/1024:.1f} KB")
                st.caption("A imagem não é gravada em disco pelo aplicativo.")
            sig = (sha256(data).hexdigest(), version(YOLO_WEIGHTS), version(VIT_WEIGHTS))
            if st.session_state.get("signature") != sig:
                st.session_state.pop("analysis", None)
                st.session_state["signature"] = sig
            if st.button("Analisar imagem", type="primary", use_container_width=True, disabled=sig[1] is None or sig[2] is None):
                st.session_state.pop("analysis", None)
                try:
                    with st.spinner("Localizando o disco óptico..."):
                        detector, lock = cached_detector(YOLO_WEIGHTS, sig[1])
                        with lock:
                            detection = detect(detector, preview.original)
                    result = None
                    error = None
                    if detection.crop is not None:
                        try:
                            with st.spinner("Classificando o recorte com o ViT-B/16..."):
                                model, mean, std, lock = cached_classifier(VIT_WEIGHTS, sig[2])
                                with lock:
                                    result = classify(model, detection.crop, mean, std)
                        except Exception as exc:
                            error = f"Falha na classificação: {exc}"
                    st.session_state["analysis"] = (detection, result, error)
                except Exception as exc:
                    st.error(f"Falha na detecção: {exc}")
            analysis = st.session_state.get("analysis")
            if analysis is not None:
                detection, result, error = analysis
                st.subheader("Etapas do processamento")
                a,b,c = st.columns(3)
                with a:
                    st.image(detection.annotated, caption="Localização do disco óptico", use_container_width=True)
                with b:
                    if detection.crop is not None:
                        st.image(detection.crop, caption="Recorte original", use_container_width=True)
                    else:
                        st.warning("Disco óptico não localizado")
                with c:
                    if result is not None:
                        st.image(result.model_input, caption="Entrada ViT: CLAHE + 224 × 224", use_container_width=True)
                if detection.crop is None:
                    st.error("Análise inconclusiva: não foi possível localizar o disco óptico com confiança suficiente.")
                    st.write("Nenhuma classificação foi realizada. Tente outra imagem completa e nítida.")
                else:
                    st.caption(f"Confiança da localização: {detection.confidence:.1%} • não representa risco de glaucoma.")
                    out = BytesIO()
                    detection.crop.save(out, format="PNG")
                    st.download_button("Baixar recorte", out.getvalue(), "disco_optico.png", "image/png")
                    if error:
                        st.error(error)
                        st.warning("Análise inconclusiva: classificação não realizada.")
                if result is not None:
                    st.subheader("Resultado da classificação")
                    if result.positive:
                        st.warning("Triagem positiva — alterações compatíveis com a classe glaucoma segundo o modelo.")
                    else:
                        st.info("Triagem negativa segundo o modelo — não exclui glaucoma.")
                    m1,m2 = st.columns(2)
                    m1.metric("Escore da classe glaucoma", f"{result.score:.4f}")
                    m2.metric("Limiar de decisão", f"{THRESHOLD:.4f}")
                    st.progress(result.score)
                    st.caption("Escore softmax não calibrado; não é uma probabilidade clínica de doença.")
                st.subheader("Desempenho da análise")
                t1,t2 = st.columns(2)
                t1.metric("Detecção (CPU)", f"{detection.elapsed_ms:.1f} ms")
                if result is not None:
                    t2.metric("Pré-processamento + classificação (CPU)", f"{result.elapsed_ms:.1f} ms")
                st.caption("Tempos das chamadas; não incluem o carregamento inicial dos pesos.")
elif page == "Metodologia":
    st.title("Metodologia")
    for title, desc in [
        ("Imagem de entrada", "Leitura RGB e correção da orientação EXIF."),
        ("Localização do disco óptico", f"YOLO11n, entrada de {IMGSZ} px e confiança mínima {CONFIDENCE:.2f}. Seleção da caixa de maior confiança; recorte original com margem de {CROP_MARGIN} px."),
        ("Pré-processamento do recorte", "CLAHE no canal L do espaço LAB (clip 2,0; grade 8 × 8), redimensionamento proporcional com preenchimento preto para 224 × 224, normalização RGB do treinamento."),
        ("Classificação", "ViT-B/16 adaptado no AIROGS e retreinado nas 2.400 imagens de desenvolvimento por 10 épocas. Softmax de duas classes."),
        ("Decisão", f"Triagem positiva quando o escore da classe glaucoma é maior ou igual a {THRESHOLD:.15f}. Sem recorte válido, o resultado é inconclusivo.")
    ]:
        with st.container(border=True):
            st.subheader(title)
            st.write(desc)
    st.caption("O limiar foi escolhido exploratoriamente com apoio dos resultados externos; não constitui validação clínica independente.")
else:
    st.title("Sobre o ARGos")
    st.write("ARGos — Análise Retiniana de Glaucoma é um sistema acadêmico de auxílio à triagem em imagens de fundoscopia.")
    st.subheader("Arquiteturas avaliadas no TCC")
    st.write("ResNet-50, DenseNet-121, MobileNetV3-Small, EfficientNet-B0, ViT-B/16 e Swin-Tiny.")
    st.subheader("Classificador integrado")
    st.write("ViT-B/16 • estratégia da mediana das épocas • limiar orientado à sensibilidade OOF de 88%.")
    st.subheader("Limitações")
    st.write("A classificação pode conter erros, inclusive em imagens de boa qualidade. O protótipo não foi validado para uso clínico e não substitui avaliação profissional.")
    st.caption("Autor: Wagner Vasconcelos • Versão 0.3")
st.divider()
st.caption("ARGos · Protótipo de pesquisa · Não substitui avaliação profissional.")
