"""Apresentação do resultado da análise; não interfere na classificação."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ResultNotice:
    status: str
    title: str
    message: str
    score: float | None = None


def result_notice(detection, result):
    if detection is None:
        return ResultNotice(
            "error", "Análise inconclusiva",
            "Não foi possível concluir a localização do disco óptico. Tente novamente.",
        )
    if detection.crop is None:
        return ResultNotice(
            "error", "Disco óptico não localizado",
            "Não foi encontrada uma região válida para análise. Nenhuma classificação de glaucoma foi realizada. Tente outra imagem completa e nítida.",
        )
    if result is None:
        return ResultNotice(
            "error", "Análise inconclusiva",
            "O disco óptico foi localizado, mas não foi possível concluir a classificação.",
        )
    if result.positive:
        return ResultNotice(
            "warning", "Triagem positiva",
            "O modelo classificou a imagem como compatível com a classe glaucoma. O resultado não confirma um diagnóstico.",
            result.score,
        )
    return ResultNotice(
        "success", "Triagem negativa",
        "O modelo não classificou a imagem como compatível com a classe glaucoma. Este resultado não exclui glaucoma.",
        result.score,
    )
