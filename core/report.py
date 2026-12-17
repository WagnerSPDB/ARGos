"""Relatório acadêmico de uma única análise, criado em memória."""
from datetime import datetime, timezone
from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    Image as PDFImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)
from core.detector import CONFIDENCE, CROP_MARGIN, IMGSZ
from core.classifier import THRESHOLD, SIZE
from core.presentation import result_notice

APP_VERSION = "0.6"
INK = colors.HexColor("#17324a")
MUTED = colors.HexColor("#536777")
LINE = colors.HexColor("#dce5ed")
PALE = colors.HexColor("#f3f7f9")
TEAL = colors.HexColor("#087e96")
GREEN = colors.HexColor("#176847")
AMBER = colors.HexColor("#9a5b12")
RED = colors.HexColor("#a83232")


def _fmt(value, decimals=2):
    return f"{value:.{decimals}f}".replace(".", ",") if value is not None else "Não disponível"


def _coords(box):
    return ", ".join(map(str, box)) if box is not None else "Não disponível"


def _short_name(filename):
    # Apenas metadados fornecidos pelo usuário; nunca interpreta como marcação.
    value = str(filename).replace("\\", "/").split("/")[-1]
    value = "".join(c if c.isprintable() else " " for c in value)
    return value if len(value) <= 120 else value[:75] + "..." + value[-40:]


def report_fields(detection, result):
    """Distingue ausência de detecção, falha e resultado negativo."""
    if detection is None:
        yolo_status = "Falha na localização"
        confidence = "Não disponível"
        yolo_time = "Não disponível"
        box = crop_box = roi_size = "Não disponível"
    else:
        yolo_status = "Disco óptico localizado" if detection.crop is not None else "Disco óptico não localizado"
        confidence = (_fmt(detection.confidence * 100, 2) + "%"
                      if detection.crop is not None and detection.confidence is not None else "Não disponível")
        yolo_time = _fmt(detection.elapsed_ms) + " ms"
        box = _coords(detection.box)
        crop_box = _coords(detection.crop_box)
        roi_size = f"{detection.crop.width} × {detection.crop.height} px" if detection.crop is not None else "Não disponível"
    notice = result_notice(detection, result)
    if detection is None or detection.crop is None or result is None:
        classifier_status = "Não realizada" if detection is None or detection.crop is None else "Não concluída"
        score = classifier_time = "Não disponível"
    else:
        classifier_status = notice.title
        score = _fmt(result.score, 9)
        classifier_time = _fmt(result.elapsed_ms) + " ms"
    return dict(yolo_status=yolo_status, confidence=confidence, yolo_time=yolo_time,
                box=box, crop_box=crop_box, roi_size=roi_size,
                classifier_status=classifier_status, score=score,
                classifier_time=classifier_time, notice=notice)


def _image(im, max_width=237, max_height=205):
    im = im.convert("RGB")
    im.thumbnail((1400, 1400))
    stream = BytesIO()
    im.save(stream, format="JPEG", quality=93)
    stream.seek(0)
    scale = min(max_width / im.width, max_height / im.height)
    return PDFImage(stream, width=im.width * scale, height=im.height * scale)


def generate_report(filename, original, detection, result, analyzed_at, source_sha256):
    """Retorna bytes PDF; sem gravação em disco, sem executar modelos."""
    fields = report_fields(detection, result)
    notice = fields["notice"]
    # Data da análise, não do clique de download.
    timestamp = analyzed_at.astimezone(timezone.utc).strftime("%d/%m/%Y às %H:%M:%S UTC")
    output = BytesIO()
    doc = SimpleDocTemplate(output, pagesize=A4, leftMargin=34, rightMargin=34,
                            topMargin=32, bottomMargin=52, title="ARGos - Relatório de análise",
                            author="ARGos", subject="Registro acadêmico da predição")
    width = A4[0] - 68
    title = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=27, leading=31, textColor=INK)
    heading = ParagraphStyle("heading", fontName="Helvetica-Bold", fontSize=13, leading=17, textColor=INK)
    body = ParagraphStyle("body", fontName="Helvetica", fontSize=9.5, leading=13, textColor=INK)
    small = ParagraphStyle("small", fontName="Helvetica", fontSize=8.5, leading=11.5, textColor=MUTED)
    caption = ParagraphStyle("caption", parent=small, alignment=1, spaceBefore=7)
    status_color = {"warning": AMBER, "success": GREEN, "error": RED}.get(notice.status, RED)
    status = ParagraphStyle("status", parent=heading, textColor=status_color, fontSize=14, leading=18)

    def p(txt, style=body):
        return Paragraph(txt, style)

    def kv(label, val):
        return p(f"<b>{escape(label)}:</b> {escape(val)}")

    def panel(items, bg=PALE):
        t = Table([[items]], colWidths=[width - 12])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), bg),
            ("BOX", (0, 0), (-1, -1), .65, LINE),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 12),
            ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ]))
        return t

    story = [
        p("ARGos", title),
        p("ANÁLISE RETINIANA DE GLAUCOMA", small),
        Spacer(1, 13),
        p("Relatório de predição", heading),
        p("Registro técnico de uma análise de fundoscopia • Uso exclusivamente acadêmico", small),
        Spacer(1, 8),
        kv("Arquivo", _short_name(filename)), kv("Data da análise", timestamp),
        kv("Resolução original", f"{original.width} × {original.height} px"),
        kv("Identificador da imagem (SHA-256, primeiros 12 caracteres)", str(source_sha256)[:12]),
        Spacer(1, 9),
        panel([p(escape(notice.title), status), p(escape(notice.message))]),
        Spacer(1, 11),
        p("Resultados dos modelos", heading),
        Spacer(1, 4),
    ]
    yolo = [
        p("<b>YOLO11n | Disco óptico</b>"),
        Spacer(1, 3),
        p(escape(fields["yolo_status"])),
        kv("Confiança da detecção", fields["confidence"]),
        kv("Limiar mínimo", _fmt(CONFIDENCE)),
        kv("Tempo da detecção", fields["yolo_time"]),
        kv("Caixa (x1, y1, x2, y2)", fields["box"]),
        kv("Recorte com margem", fields["roi_size"]),
    ]
    vit = [
        p("<b>ViT-B/16 | Glaucoma</b>"),
        Spacer(1, 3),
        p(escape(fields["classifier_status"])),
        kv("Escore da classe glaucoma", fields["score"]),
        kv("Limiar de decisão", _fmt(THRESHOLD, 15)),
        kv("Tempo de preparo + classificação", fields["classifier_time"]),
        kv("Entrada do modelo", f"{SIZE} × {SIZE} px"),
        p("Decisão baseada no escore sem arredondamento.", small),
    ]
    result_table = Table([[yolo, vit]], colWidths=[width/2, width/2])
    result_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), PALE),
        ("BOX", (0,0), (-1,-1), .65, LINE),
        ("LINEBEFORE", (1,0), (1,0), .65, LINE),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("LEFTPADDING", (0,0), (-1,-1), 10),
        ("RIGHTPADDING", (0,0), (-1,-1), 10),
        ("TOPPADDING", (0,0), (-1,-1), 9),
        ("BOTTOMPADDING", (0,0), (-1,-1), 9),
    ]))
    story += [result_table, Spacer(1, 5),
              p("Tempos em CPU, sem carregamento inicial dos pesos. A confiança do detector não é o escore de glaucoma.", small),
              Spacer(1, 11), p("Registro visual", heading), Spacer(1, 5)]
    annotated = detection.annotated if detection is not None else original
    image_l = [_image(annotated), p("Localização do disco óptico" if detection is not None and detection.crop is not None
                                   else "Fundoscopia sem localização válida", caption)]
    if detection is not None and detection.crop is not None:
        image_r = [_image(detection.crop), p("Recorte original da região de interesse", caption)]
    else:
        image_r = [Spacer(1, 65), p("Recorte indisponível", caption)]
    visual_table = Table([[image_l, image_r]], colWidths=[width/2, width/2])
    visual_table.setStyle(TableStyle([
        ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("ALIGN", (0,0), (-1,-1), "CENTER"),
        ("LEFTPADDING", (0,0), (-1,-1), 6),
        ("RIGHTPADDING", (0,0), (-1,-1), 6),
        ("TOPPADDING", (0,0), (-1,-1), 2),
        ("BOTTOMPADDING", (0,0), (-1,-1), 2),
    ]))
    story += [visual_table, Spacer(1, 10),
              p(f"Protocolo: YOLO11n ({IMGSZ} px; margem de {CROP_MARGIN} px); "
                "ViT-B/16 com CLAHE, redimensionamento proporcional, preenchimento e normalização do treinamento. "
                "A imagem pré-processada não é exibida.", small),
              Spacer(1, 8),
              p("<b>Limitações:</b> o escore não é uma probabilidade clínica calibrada. "
                "O sistema é um protótipo de pesquisa, não validado para decisões clínicas. "
                "Este documento não é um laudo médico e não substitui avaliação profissional.", small)]

    def footer(canvas, doc):
        canvas.setStrokeColor(LINE)
        canvas.line(34, 40, A4[0]-34, 40)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(MUTED)
        canvas.drawString(34, 27, f"ARGos v{APP_VERSION} | Protótipo de pesquisa")
        canvas.drawRightString(A4[0]-34, 27, f"Página {doc.page}")

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return output.getvalue()
