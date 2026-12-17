# ARGos v0.6 — Análise Retiniana de Glaucoma

Projeto completo e independente em Streamlit + Docker, para demonstração acadêmica.
Não necessita das versões anteriores nem de novo treinamento.

## 1. Instalação dos pesos

Extraia o ZIP e abra a pasta ARGos. Coloque os dois arquivos na pasta `weights/`:

```text
ARGos/
├── app.py
├── compose.yaml
├── Dockerfile
├── core/
└── weights/
    ├── Yolov11n_TCC.pt
    └── ViT_B16_TCC.pth
```

O segundo é uma cópia de `/workspace/checkpoints/principal_final_refit_v1/vit_b16/best_model_final.pth` (327,35 MB, segundo informado). Se estiver dentro do Docker de treinamento, copie-o do diretório de checkpoints montado no host; renomear o arquivo não muda o conteúdo. Exemplo, executado no host a partir da pasta ARGos (substitua o caminho absoluto conforme sua máquina):

```bash
cp "/caminho/TCC_Treinamento_Principal_Docker_Jupyter/checkpoints/principal_final_refit_v1/vit_b16/best_model_final.pth" weights/ViT_B16_TCC.pth
cp "/caminho/do/Yolov11n_TCC.pt" weights/Yolov11n_TCC.pt
```

Nenhum checkpoint está embutido no ZIP. Use apenas os pesos próprios e confiáveis.

## 2. Executar

```bash
docker compose up --build
```

Abra http://localhost:8501. O servidor fica restrito ao host por padrão.
Para parar: Ctrl+C ou `docker compose down`.
A execução é em CPU, como na versão anterior; não requer CUDA, e os pesos são montados somente para leitura.

## 3. Conferir os pesos e o ambiente

Depois de construir a imagem:
```bash
docker compose run --rm app python verify_weights.py
docker compose run --rm app python -m unittest discover -s tests -v
```

O teste checa os metadados e o carregamento estrito dos parâmetros do ViT.
Se houver incompatibilidade de chaves, compare a implementação original `src/models.py` do projeto de treinamento com `core/classifier.py`. Não remova a validação nem use strict=False para contornar diferenças.
O construtor foi reconstruído com torchvision ViT-B/16 e cabeça binária; o arquivo original src/models.py não estava disponível para esta entrega.

## 4. Fluxo

- Entrada de fundoscopia completa em RGB, orientação EXIF corrigida.
- YOLO11n: confiança mínima fixa 0,50; imgsz 640; caixa de maior confiança e margem de 10 px, limitada às bordas.
- Sem detecção válida: análise inconclusiva, sem classificação.
- Recorte RGB: CLAHE no canal L (LAB), clip=2,0, grade 8×8; ImageOps.pad bicúbico com fundo preto em 224×224; ToTensor e normalização mean/std do checkpoint.
- ViT-B/16 com duas saídas, softmax e escore da classe 1 (glaucoma).
- Limiar exato: 0.101011574268341 (positivo quando escore >= limiar). Estratégia Mediana (10 épocas), critério de sensibilidade OOF 88%.
- Exibição da caixa, recorte, entrada do ViT, escore, decisão e tempos em CPU, sem carregamento inicial.

Os dados externos foram avaliados com recortes previamente produzidos; a execução de ponta a ponta ainda depende de confirmar que os recortes do aplicativo reproduzem o processo utilizado nas bases (inclusive margem e pré-processamento anterior). CPU FP32 pode diferir numericamente da GPU com AMP usada no notebook. Compare escores de ROIs de referência antes de demonstrar os resultados. O limiar foi selecionado exploratoriamente, não validado clinicamente em conjunto independente. Não utilizar para diagnóstico ou tomada de decisões clínicas.

## Estrutura

`core/detector.py`: localização e recorte; `core/classifier.py`: carregamento e classificação; `core/pipeline.py`: leitura de imagens; `app.py`: interface; `verify_weights.py`: teste dos pesos locais.

## Novidades da v0.4

- Navegação lateral com botões: Nova análise e Sobre. O item ativo tem fundo escuro; não há controles de rádio.
- Metodologia, informações dos pesos, limiares e tempos de inferência foram concentrados em Sobre. A imagem e o resultado da última análise permanecem na sessão ao navegar.
- Em Sobre, após concluir uma análise, use "Comparar com recorte quadrado". O experimento amplia a caixa com margem original para uma região 1:1, expandindo apenas o menor eixo sempre que possível. Se necessário, desloca o quadrado para dentro dos limites sem eliminar a ROI original. Se não houver espaço suficiente, o experimento é interrompido.
- O recorte experimental é passado pelo mesmo CLAHE, letterbox e normalização, usando o mesmo checkpoint. A saída tem 224 × 224 sem barras adicionadas pelo letterbox, pois o recorte já é quadrado. Regiões escuras já presentes na fundoscopia podem continuar visíveis.
- O experimento mostra os escores das duas abordagens, mas não altera o resultado principal. O recorte de referência e o limiar permanecem inalterados. Não transferir as métricas reportadas no TCC ao fluxo quadrado sem nova avaliação em conjunto rotulado.
- Para atualizar uma instalação anterior, copie os arquivos do ZIP para a raiz do projeto (preserve seus pesos e a pasta .git) e execute docker compose up --build.

## Novidades da v0.5

- A análise abre um diálogo nativo do Streamlit ao concluir, com mensagem de triagem positiva, negativa ou análise inconclusiva (disco não encontrado ou falha do processamento).
- O diálogo mostra o escore do modelo quando há classificação válida. Fechar o diálogo mantém o resultado e as imagens na página, sem executar novamente a inferência.
- O preview da imagem carregada tem até 300 × 300 px, preservando a proporção e evitando ampliação de imagens pequenas. A imagem original permanece intacta para o detector.
- Nenhum peso, parâmetro de inferência, limiar, recorte de referência ou experimento quadrado foi modificado.

## Novidades da v0.6

- A interface exibe somente a fundoscopia anotada e o recorte original, sem a visualização da entrada pré-processada do ViT. O protocolo de inferência permanece inalterado. A comparação experimental também não mostra entradas pré-processadas.
- Após uma tentativa de análise, o botão **Baixar relatório em PDF** exporta um relatório acadêmico único com os resultados do YOLO e do ViT, identificação da imagem, data/hora UTC da análise, parâmetros, tempos e imagens disponíveis.
- Relatórios de análises inconclusivas também são disponibilizados: quando uma etapa não é realizada, seus valores são marcados como indisponíveis, não substituídos por zero.
- O PDF é gerado em memória usando ReportLab; não dispara uma nova inferência nem grava automaticamente imagens ou relatórios no servidor. Contém a fundoscopia e o nome do arquivo, portanto compartilhe-o apenas com autorização. Não constitui laudo médico.
- O relatório se refere exclusivamente à análise principal, e não ao experimento quadrado da página Sobre.
- Recrie a imagem Docker para instalar a nova dependência: `docker compose up --build`.
