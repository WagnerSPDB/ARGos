import streamlit as st
from core.pipeline import prepare_image
from core.presentation import result_notice
from core.report import generate_report
from datetime import datetime, timezone
from core.download_weights import garantir_pesos_vit
from core.detector import (
    WEIGHTS as YOLO_WEIGHTS, CONFIDENCE, IMGSZ, CROP_MARGIN,
    load_detector, detect, square_crop_box,
)
from core.classifier import (
    WEIGHTS as VIT_WEIGHTS, THRESHOLD, SIZE, load_classifier, classify,
)
from PIL import Image, ImageDraw
from hashlib import sha256
from io import BytesIO
from threading import Lock

st.set_page_config(page_title="ARGos", page_icon="👁️", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1200px; padding-top: 2.25rem;}
[data-testid="stSidebar"] {border-right: 1px solid #dce5ed;}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding-top: 1rem;}
[data-testid="stSidebar"] [data-testid="stButton"] button {
    width: 100%; min-height: 44px; justify-content: flex-start;
    border: 0; border-radius: 8px; padding: 0.65rem 0.9rem;
    text-align: left; box-shadow: none; transition: background .15s ease;
}
[data-testid="stSidebar"] [data-testid="stButton"] button p {
    font-size: 0.98rem; font-weight: 600; text-align: left;
}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] {
    background: #17324a !important; color: #fff !important;
}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] p {
    color: #fff !important;
}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"] {
    background: transparent; color: #254052;
}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"]:hover {
    background: #dbe7ec; color: #17324a;
}
[data-testid="stSidebar"] [data-testid="stButton"] button:focus-visible {
    outline: 2px solid #087e96; outline-offset: 2px;
}
.argos-brand {padding: .4rem 0 .7rem;}
.argos-brand h1 {font-size: 2rem; font-weight: 750; letter-spacing: -.05em; margin: 0; color: #17324a;}
.argos-brand p {font-size: .84rem; line-height: 1.45; color: #526779; margin: .15rem 0 0;}
.hero {background:#0f2941;color:white;border-radius:14px;padding:26px 30px;margin-bottom:20px;}
.hero h1 {color:white;font-size:2rem;margin:0;}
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


def navigate(page):
    st.session_state["page"] = page


def clear_result():
    for key in ("analysis", "signature", "experiment", "analysis_failure", "analysis_at", "report_pdf"):
        st.session_state.pop(key, None)


def receive_upload(widget_key):
    upload = st.session_state.get(widget_key)
    clear_result()
    if upload is None:
        st.session_state.pop("current_upload", None)
    else:
        st.session_state["current_upload"] = (upload.name, upload.getvalue())


def clear_upload():
    clear_result()
    st.session_state.pop("current_upload", None)
    st.session_state["upload_generation"] += 1


def png_bytes(image):
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def classify_roi(crop, weight_version):
    model, mean, std, lock = cached_classifier(VIT_WEIGHTS, weight_version)
    with lock:
        return classify(model, crop, mean, std)


@st.dialog("Resultado da análise", width="small")
def show_result_dialog(detection, result):
    notice = result_notice(detection, result)
    getattr(st, notice.status)(f"**{notice.title}**")
    st.write(notice.message)
    if notice.score is not None:
        st.metric("Escore da classe glaucoma", f"{notice.score:.4f}")
        st.caption("Escore do modelo, não uma probabilidade clínica de doença.")
    st.caption("Uso acadêmico. Não substitui a avaliação profissional.")
    if st.button("Fechar", key="close_classification_modal", type="primary", use_container_width=True):
        # A chamada do diálogo só ocorre no clique de Analisar, não neste rerun.
        st.rerun()


st.session_state.setdefault("page", "Nova análise")
st.session_state.setdefault("upload_generation", 0)
page = st.session_state["page"]
@st.cache_resource
def preparar_pesos_vit():
    garantir_pesos_vit(VIT_WEIGHTS)
    return True


if not VIT_WEIGHTS.is_file():
    try:
        with st.spinner("Baixando pesos do ViT-B/16..."):
            preparar_pesos_vit()
    except Exception as exc:
        st.error(f"Erro ao baixar os pesos: {exc}")
        st.stop()
yolo_version, vit_version = version(YOLO_WEIGHTS), version(VIT_WEIGHTS)

# Invalidar também quando os pesos mudam enquanto o usuário está em Sobre.
saved_signature = st.session_state.get("signature")
if saved_signature is not None and saved_signature[1:] != (yolo_version, vit_version):
    clear_result()

with st.sidebar:
    st.markdown(
        '<div class="argos-brand"><h1>ARGos</h1><p>Análise Retiniana de Glaucoma</p></div>',
        unsafe_allow_html=True,
    )
    for label in ("Nova análise", "Sobre"):
        st.button(
            label, key=f"nav_{label}", type="primary" if page == label else "secondary",
            use_container_width=True, on_click=navigate, args=(label,),
        )
    st.divider()
    st.caption("Protótipo acadêmico • v0.6")

if page == "Nova análise":
    st.markdown(
        '<div class="hero"><h1>Nova análise</h1><p>Localização do disco óptico e triagem de imagens de fundoscopia.</p></div>',
        unsafe_allow_html=True,
    )
    st.info("Uso exclusivamente acadêmico. O resultado não substitui a avaliação profissional.")
    widget_key = f"fundus_upload_{st.session_state['upload_generation']}"
    st.file_uploader(
        "Carregue uma imagem de fundoscopia completa",
        type=["jpg", "jpeg", "png"], help="Até 20 MB e 25 megapixels.",
        key=widget_key, on_change=receive_upload, args=(widget_key,),
    )
    # A imagem em memória permanece ao visitar Sobre e retornar.
    upload = st.session_state.get("current_upload")
    if not (yolo_version and vit_version):
        st.warning("A análise ainda não está disponível. Confira a configuração dos modelos em Sobre.")

    if upload is not None:
        name, data = upload
        try:
            if len(data) > 20 * 1024 * 1024:
                raise ValueError("Arquivo excede 20 MB.")
            preview = prepare_image(data)
        except (ValueError, OSError, RuntimeError, Image.DecompressionBombError):
            st.error("Imagem inválida ou acima dos limites permitidos.")
            clear_result()
            st.button("Limpar imagem", on_click=clear_upload)
        else:
            left, right = st.columns([1, 2])
            with left:
                st.image(preview.preview, caption="Imagem original", width=preview.preview.width)
            with right:
                st.subheader("Imagem selecionada")
                st.write(name)
                st.caption(f"{preview.original.width} × {preview.original.height} pixels")
                st.button("Limpar imagem", on_click=clear_upload)

            sig = (sha256(data).hexdigest(), yolo_version, vit_version)
            if st.session_state.get("signature") != sig:
                clear_result()
                st.session_state["signature"] = sig

            if st.button("Analisar imagem", type="primary", use_container_width=True,
                         disabled=yolo_version is None or vit_version is None):
                st.session_state.pop("analysis", None)
                st.session_state.pop("experiment", None)
                st.session_state.pop("analysis_failure", None)
                st.session_state.pop("report_pdf", None)
                st.session_state.pop("analysis_at", None)
                detection, result = None, None
                try:
                    with st.spinner("Localizando o disco óptico..."):
                        detector, lock = cached_detector(YOLO_WEIGHTS, yolo_version)
                        with lock:
                            detection = detect(detector, preview.original)
                    result, error = None, None
                    if detection.crop is not None:
                        try:
                            with st.spinner("Classificando o recorte..."):
                                result = classify_roi(detection.crop, vit_version)
                        except Exception as exc:
                            error = f"Falha na classificação: {exc}"
                    st.session_state["analysis"] = (detection, result, error)
                except Exception as exc:
                    st.session_state["analysis_failure"] = f"Falha na detecção: {exc}"
                st.session_state["analysis_at"] = datetime.now(timezone.utc)
                # Uma única abertura ao fim de cada execução solicitada.
                show_result_dialog(detection, result)

            if st.session_state.get("analysis_failure"):
                st.error(st.session_state["analysis_failure"])
                st.warning("Análise inconclusiva: nenhuma classificação válida foi produzida.")

            analysis = st.session_state.get("analysis")
            if analysis is not None:
                detection, result, error = analysis
                st.subheader("Etapas do processamento")
                a, b = st.columns(2)
                with a:
                    st.image(detection.annotated, caption="Localização do disco óptico", use_container_width=True)
                with b:
                    if detection.crop is not None:
                        st.image(detection.crop, caption="Recorte do disco óptico", use_container_width=True)
                    else:
                        st.warning("Disco óptico não localizado")
                if detection.crop is None:
                    st.error("Análise inconclusiva: não foi possível localizar o disco óptico com confiança suficiente.")
                    st.write("Nenhuma classificação foi realizada. Tente outra imagem completa e nítida.")
                else:
                    st.download_button("Baixar recorte", png_bytes(detection.crop),
                                       "disco_optico.png", "image/png")
                    if error:
                        st.error(error)
                        st.warning("Análise inconclusiva: classificação não realizada.")

                if result is not None:
                    st.subheader("Resultado da classificação")
                    if result.positive:
                        st.warning("Triagem positiva — alterações compatíveis com a classe glaucoma segundo o modelo.")
                    else:
                        st.info("Triagem negativa segundo o modelo — não exclui glaucoma.")
                    st.metric("Escore da classe glaucoma", f"{result.score:.4f}")
                    st.progress(result.score)
                    st.caption("Escore do modelo, não uma probabilidade clínica de doença. "
                               "Os detalhes técnicos desta análise estão em Sobre.")
            if analysis is not None or st.session_state.get("analysis_failure"):
                st.divider()
                st.subheader("Relatório da análise")
                st.caption("PDF com a localização do disco óptico e a classificação, incluindo os dados técnicos disponíveis.")
                try:
                    if st.session_state.get("report_pdf") is None:
                        report_detection, report_result = analysis[:2] if analysis is not None else (None, None)
                        analyzed_at = st.session_state.setdefault("analysis_at", datetime.now(timezone.utc))
                        st.session_state["report_pdf"] = generate_report(
                            name, preview.original, report_detection, report_result,
                            analyzed_at, sig[0],
                        )
                    analyzed_at = st.session_state["analysis_at"]
                    st.download_button(
                        "Baixar relatório em PDF",
                        data=st.session_state["report_pdf"],
                        file_name=f"ARGos_relatorio_{analyzed_at.strftime('%Y%m%d_%H%M%S')}.pdf",
                        mime="application/pdf", type="primary", use_container_width=True,
                        key="download_analysis_report",
                    )
                except Exception:
                    st.error("Não foi possível gerar o PDF. O resultado da análise permanece disponível.")

else:
    st.title("Sobre o ARGos")
    st.write("ARGos — Análise Retiniana de Glaucoma é um sistema acadêmico de auxílio à triagem em imagens de fundoscopia.")

    st.subheader("Metodologia")
    for title, desc in [
        ("Imagem de entrada", "Leitura RGB e correção da orientação EXIF."),
        ("Localização do disco óptico",
         f"YOLO11n, entrada de {IMGSZ} px, confiança mínima {CONFIDENCE:.2f}. "
         f"Seleção da caixa de maior confiança; recorte com margem de {CROP_MARGIN} px."),
        ("Pré-processamento do recorte",
         "CLAHE no canal L do espaço LAB (clip 2,0; grade 8 × 8), redimensionamento proporcional "
         "com preenchimento preto para 224 × 224 e normalização RGB do treinamento."),
        ("Classificação",
         "ViT-B/16 adaptado no AIROGS e retreinado nas 2.400 imagens de desenvolvimento por 10 épocas. Softmax de duas classes."),
        ("Decisão",
         f"Triagem positiva quando o escore da classe glaucoma é maior ou igual a {THRESHOLD:.15f}. "
         "Sem recorte válido, o resultado é inconclusivo."),
    ]:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(desc)

    st.subheader("Configuração dos modelos")
    for name, path in [("Detector YOLO11n", YOLO_WEIGHTS), ("Classificador ViT-B/16", VIT_WEIGHTS)]:
        if path.is_file():
            st.success(f"{name}: arquivo encontrado")
        else:
            st.error(f"{name}: falta {path.name}")
    st.caption("Execução em CPU. Estratégia da mediana das épocas; limiar orientado à sensibilidade OOF de 88%.")
    st.write("Arquiteturas avaliadas no TCC: ResNet-50, DenseNet-121, MobileNetV3-Small, EfficientNet-B0, ViT-B/16 e Swin-Tiny.")

    analysis = st.session_state.get("analysis")
    if analysis is not None:
        detection, result, error = analysis
        st.subheader("Detalhes da última análise")
        if detection.confidence is not None:
            st.metric("Confiança da localização", f"{detection.confidence:.1%}")
            st.caption("Confiança de localização; não representa escore de glaucoma.")
        t1, t2 = st.columns(2)
        t1.metric("Detecção (CPU)", f"{detection.elapsed_ms:.1f} ms")
        if result is not None:
            t2.metric("Pré-processamento + classificação (CPU)", f"{result.elapsed_ms:.1f} ms")
        st.caption("Tempos das chamadas; não incluem o carregamento inicial dos pesos.")
        if detection.crop is not None:
            st.write(f"Dimensões do recorte original: {detection.crop.width} × {detection.crop.height} px.")
        if result is not None:
            st.write(f"Entrada do modelo: {SIZE} × {SIZE} px. Limiar de decisão: {THRESHOLD:.15f}.")

    st.subheader("Comparação experimental de recortes")
    st.write("A expansão quadrada utiliza pixels reais ao redor da caixa detectada, evitando o preenchimento artificial quando a ROI quadrada cabe na imagem. "
             "O teste não altera o resultado da tela Nova análise nem o protocolo adotado no TCC.")
    if analysis is None or analysis[1] is None or st.session_state.get("current_upload") is None:
        st.caption("Conclua uma análise para habilitar a comparação da mesma imagem.")
    else:
        detection, result, _ = analysis
        if st.button("Comparar com recorte quadrado", key="square_experiment"):
            st.session_state.pop("experiment", None)
            try:
                with st.spinner("Preparando recorte quadrado e repetindo a classificação..."):
                    _, data = st.session_state["current_upload"]
                    source = prepare_image(data).original
                    coords = square_crop_box(detection.crop_box, source.size)
                    if coords is None:
                        st.warning("Não é possível formar um quadrado nessa imagem sem cortar a ROI ou adicionar preenchimento.")
                    else:
                        square = source.crop(coords)
                        alternative = classify_roi(square, vit_version)
                        annotated = source.copy()
                        ImageDraw.Draw(annotated).rectangle(coords, outline="#00a6d6", width=max(3, min(source.size)//150))
                        st.session_state["experiment"] = (square, alternative, annotated, coords)
            except Exception as exc:
                st.error(f"Falha no experimento: {exc}")
        experiment = st.session_state.get("experiment")
        if experiment is not None:
            square, alternative, annotated, coords = experiment
            st.image(annotated, caption="Região quadrada expandida na imagem original", width=320)
            l, r = st.columns(2)
            with l:
                st.markdown("**Recorte de referência**")
                st.image(detection.crop, caption=f"{detection.crop.width} × {detection.crop.height} px", use_container_width=True)
                st.metric("Escore de glaucoma", f"{result.score:.6f}")
            with r:
                st.markdown("**Recorte quadrado experimental**")
                st.image(square, caption=f"{square.width} × {square.height} px", use_container_width=True)
                st.metric("Escore de glaucoma", f"{alternative.score:.6f}")
            st.write(f"Diferença de escore (quadrado − referência): {alternative.score - result.score:+.6f}")
            st.warning("Uma diferença de escore não indica qual recorte é melhor. "
                       "O recorte quadrado não foi validado com o limiar adotado e não gera uma nova decisão de triagem.")
            st.download_button("Baixar recorte quadrado experimental", png_bytes(square),
                               "disco_optico_quadrado.png", "image/png")

    st.subheader("Limitações")
    st.write("A classificação pode conter erros, inclusive em imagens de boa qualidade. "
             "O limiar foi escolhido exploratoriamente com apoio dos resultados externos. "
             "O protótipo não foi validado para uso clínico e não substitui avaliação profissional.")
    st.caption("Autor: Wagner Vasconcelos • Versão 0.6")

st.divider()
st.caption("ARGos · Protótipo de pesquisa · Não substitui avaliação profissional.")
