# TP1: baseline clássico para detecção de embolia pulmonar (RSNA-STR PE 2020)

**Disciplina:** Tópicos Especiais em Sistemas de Informação · **Grupo G2:** Rawenne da Silva Leite,
Wheverson de Abreu Lima, João Victor do Nascimento Silva

Este repositório é o baseline clássico do projeto. Ele usa descritores manuais
(*hand-crafted*) e aprendizado de máquina clássico, **sem redes profundas**, e define o
desempenho mínimo que os modelos do TP2 (transfer learning) terão de superar. O código já
foi feito para o TP2: a partição de avaliação é **fixa, por paciente, sobre o treino oficial
completo**, e o mesmo pipeline roda na amostra (TP1) ou no conjunto completo (TP2) mudando
apenas a configuração.

**TP2 (transferência de aprendizado, aumento de dados e explicabilidade):** ver a seção 8 e o
artigo em `paper/`. Redes pré-treinadas (CNN, ViT, DINOv2, RadImageNet) no treino oficial completo,
avaliadas no mesmo teste do baseline clássico.

---

## 1. Dados

| Item | Valor |
|---|---|
| Desafio | RSNA STR Pulmonary Embolism Detection (2020): <https://www.kaggle.com/competitions/rsna-str-pulmonary-embolism-detection> |
| Artigo do conjunto | Colak et al., *The RSNA Pulmonary Embolism CT Dataset*, Radiology: AI, 2021 |
| Modalidade | Angio-TC pulmonar (CTPA), DICOM, 512×512, cerca de 250 cortes por exame |
| Treino oficial | cerca de 7.279 exames (1 série por exame), cerca de 1,79 milhão de cortes |
| Rótulos | por corte (`pe_present_on_image`) e por exame (negativo, indeterminado, lateralidade, central, crônico, razão VD/VE, qualidade) |
| Teste oficial | **sem rótulos públicos**, por isso não é usado (ver §3) |

**Como obter:** crie uma conta no Kaggle, aceite as regras da competição e
(a) use os notebooks em `notebooks/` diretamente no Kaggle (recomendado: os dados ficam em
`/kaggle/input/...` sem download) ou (b) baixe com `kaggle competitions download -c
rsna-str-pulmonary-embolism-detection` e defina `PE_DATA_ROOT=/caminho/para/os/dados`.
**Nenhum dado bruto é versionado aqui.**

## 2. Formulação da tarefa

- **Unidade de amostra:** o exame (`StudyInstanceUID`). Os DICOMs da competição são
  anonimizados (`PatientID` e `Manufacturer` vêm vazios, conferido na EDA nos 7.279 exames),
  então **não é possível verificar** se um mesmo paciente aparece em mais de um exame. Assumimos
  1 exame = 1 paciente, como na descrição do conjunto, e particionamos sempre por exame; isso é
  uma limitação declarada.
- **Tarefa principal (exame):** o exame tem TEP? `pe = 1` se `negative_exam_for_pe = 0` e
  `indeterminate = 0`. Exames *indeterminados* (qualidade insuficiente para laudo) não têm
  verdade binária e ficam fora da amostra do TP1, mas recebem partição.
- **Tarefa auxiliar (corte):** o corte mostra TEP (`pe_present_on_image`)? As probabilidades
  de corte são agregadas por exame. Isso respeita a **hierarquia de rótulos** do desafio
  (exame positivo se e somente se existe ao menos um corte positivo).

## 3. Partição e amostra (a crítica da AP1 anterior foi "poucos dados")

1. **Partição fixa do treino completo** (`splits/split_full_train.csv`): 70% treino, 10%
   validação e 20% **teste**, estratificada pelo rótulo de exame, semente 42. Ela é gerada uma
   única vez e **não muda mais**. O TP2 usa o mesmo conjunto `test`.
2. **Amostra do TP1** (`splits/sample_tp1.csv`), grande mas não completa:

   | Subconjunto | Exames | Origem | Uso |
   |---|---|---|---|
   | dev | **2.400** | `train`+`val` | validação cruzada aninhada (seleção de modelo) |
   | test | **600** | `test` | avaliação final, **uma única vez** |
   | **total** | **3.000 (cerca de 41% dos exames)** | estratificado por classe | |

   Dentro de cada exame, os cortes são ordenados por z e usamos **1 a cada 2**
   (`slice_stride: 2`). Isso dá **cerca de 370 mil cortes** e preserva a cobertura do volume
   inteiro. As contagens exatas por classe saem em `results/sample_counts.csv`.
3. Os tamanhos ficam em `configs/config.yaml` (`sample.*`). Para o TP2, basta usar todos os
   exames e `slice_stride: 1`.

## 4. Pipeline

### 4.1 Pré-processamento (`src/pe_baseline/dicom_io.py`, `preprocess.py`)

| Etapa | Decisão | Por quê |
|---|---|---|
| Unidades | `HU = pixel·RescaleSlope + RescaleIntercept`, recorte em [-1024, 3071] | valores brutos variam entre fabricantes; HU é uma unidade física comparável |
| Ordem dos cortes | por `ImagePositionPatient[2]` (z) | `InstanceNumber` não é confiável entre fabricantes |
| Resolução | 512 → **256 px** (cerca de 1,4 mm/px), bilinear com anti-aliasing | reduz o custo cerca de 4×. Abaixo disso, êmbolos segmentares (poucos mm) começam a desaparecer, então 256 é o limite que adotamos |
| Janelas | CTPA (L100/W700), mediastino (L40/W400), pulmão (L-600/W1500) | a janela CTPA separa contraste arterial (cerca de 250–500 HU) de trombo (cerca de 20–100 HU) |
| ROI torácica | casco convexo dos pulmões (limiar de -400 HU, remoção de ar externo) | contém pulmões e mediastino, onde estão as artérias pulmonares. Exclui mesa, braços e parede |
| Máscara de vaso | ROI ∩ HU ∈ [150, 600], **sem osso** | lúmen arterial opacificado. Osso = componente conexo (HU ≥ 150) com pico local > 800 HU (máximo 2×2 antes da média, que dilui o córtex fino). Sem isso, na TC real o corpo vertebral gerava centenas de falsos candidatos (214 → 1 no corte de teste). Costelas e esterno ainda aparecem como vaso (limitação) |
| Máscara de falha de enchimento | partes moles (0–120 HU) **cercadas** por contraste (buraco no lúmen, ou vizinhança 7×7 com mais de 55% de vaso) | é o sinal radiológico direto de TEP. O critério "cercada" elimina a borda do vaso (volume parcial), que caía na mesma faixa de HU |

### 4.2 Descritores: 4 famílias (`src/pe_baseline/features/`)

| Família | Descritores | Justificativa |
|---|---|---|
| **Intensidade (HU)** | momentos, percentis, histograma em faixas de HU, frações de vaso e de falha, falha/vaso | HU é calibrado: as frações em faixas clínicas medem diretamente contraste e trombo |
| **Textura** | GLCM/Haralick (32 níveis, d = 1, 2, 4, média em 4 ângulos) + LBP uniforme rotação-invariante (P8R1, P16R2) | o LBP é invariante a mudanças monotônicas de intensidade (diferenças de contraste entre aquisições) |
| **Gradiente** | HOG (ROI 128×128, células de 32 px, 324 dims) + histograma de Sobel | geometria das bordas: contorno de vasos e interface trombo/contraste |
| **Wavelet** | Daubechies-2, 2 níveis: energia, média absoluta e desvio por sub-banda | textura multiescala: os detalhes finos respondem a vasos pequenos |

Também são calculadas versões **sem ROI** de intensidade e textura, para a ablação.

**Estratégia volumétrica:** descritores **2D por corte**, agregados por exame. Comparamos
duas formas de agregar (`aggregate.py`):
(i) *pooling de características*: média, desvio, máximo e p90 de cada descritor sobre os
cortes. O máximo e o p90 preservam sinais focais que a média diluiria.
(ii) *pooling de probabilidades*: um classificador de corte, depois o máximo ou a média dos
top-5 por exame. Descritores 3D diretos foram descartados porque diluiriam um trombo que
ocupa poucos dos cerca de 250 cortes.

### 4.3 Modelos (`models.py`)

- **Baseline trivial obrigatório:** `DummyClassifier(prior)`, que sempre prediz a classe
  majoritária (AUC = 0,5).
- Regressão logística L2, SVM RBF, Random Forest, LightGBM e MLP raso (sobre os vetores
  hand-crafted, o que é permitido).
- Padronização, PCA (95% da variância) e SMOTE ficam **dentro do `Pipeline`**: são ajustados
  só no treino de cada dobra.
- Desbalanceamento: `class_weight` (padrão), comparado na ablação com nenhum tratamento e com
  SMOTE.
- No nível de corte (cerca de 300 mil linhas), usamos apenas regressão logística e LightGBM:
  SVM com kernel e RF denso são inviáveis nessa escala.

### 4.4 Protocolo (`evaluate.py`)

- **Validação cruzada aninhada:** 5 dobras externas `StratifiedGroupKFold` (grupo = exame)
  para estimar o desempenho, e 3 internas para `RandomizedSearchCV` (AUC-ROC) e para escolher
  o **limiar** (Youden) sobre predições fora da dobra interna. A dobra externa de teste nunca
  participa de escolha nenhuma.
- As dobras são **as mesmas** para todos os experimentos de exame e de corte
  (`results/cv_folds.csv`), o que torna as comparações pareadas.
- Há uma asserção no código que impede o mesmo exame em treino e teste.
- **Métricas:** AUC-ROC, AUC-PR, sensibilidade, especificidade, F1 e acurácia balanceada
  (média ± desvio entre dobras). A acurácia é registrada só como referência.
- **Teste final:** a melhor configuração da CV (escolhida só pela AUC média da CV) é
  reajustada no `dev` e avaliada **uma vez** no `test`, com **IC 95% por bootstrap em nível de
  exame**.
- **Ablações** sobre a melhor configuração: desbalanceamento (nenhum, pesos, SMOTE), pooling
  (média, média+máx, as 4 estatísticas) e ROI (com ou sem).
- **Análises:**
  - importância por permutação **de grupo** (família e estatística de pooling);
  - sensibilidade por subtipo (central, lateralidade, crônico, VD/VE);
  - AUC por qualidade de exame (`qa_contrast`, `qa_motion`, `flow_artifact`);
  - galeria de VP/VN/FP/FN escolhidos por critério **pré-definido**: os k exames de maior
    confiança em cada célula da matriz de confusão.

## 4.5 O que a TC real mostrou (limitações conhecidas)

- **DICOMs reais:** 94% sem compressão; 474 exames (6,5%) em *JPEG Lossless*, que exigem
  `pylibjpeg` (`requirements-kaggle.txt`). `RescaleIntercept = 0` em 205 exames (2,8%) ainda
  precisa de conferência. Espessura de 0,6 a 5 mm; kVp de 80 a 140; pixel de 0,3 a 0,98 mm.
- **Cortes fora do tórax** (pescoço/abdome, nas pontas do exame) não têm pulmão: a ROI cai para o
  corpo todo (`int_roi_fallback`). Isso acontece em 56% dos cortes no primeiro décimo do exame e
  80% no último. Como o TEP só existe no tórax, `int_roi_fallback` e `z_rank` funcionam como
  atalho para o classificador de corte. Por isso reportamos o desempenho de corte **também só em
  cortes torácicos** e tratamos o nível de exame como a métrica principal.
- **Falha de enchimento:** a máscara é uma heurística de HU e forma, não um detector de trombo;
  ainda marca candidatos no coração (trabéculas) e na borda do esterno.

## 4.6 Resultados (3.000 exames, 370.388 cortes, 0 cortes ilegíveis)

Tabelas completas em `results/RESULTS.md`; figuras em `results/figures/`. CV aninhada (5 × 3)
sobre 2.400 exames de desenvolvimento; teste de 600 exames avaliado **uma única vez**.

| Nível (teste, 600 exames) | AUC-ROC [IC95% bootstrap] | AUC-PR | Sens. | Espec. |
|:--|:--|:--|:--|:--|
| Trivial (prevalência) | 0,500 | 0,310 | 0,00 | 1,00 |
| **Exame: todos os descritores + regressão logística** | **0,625 [0,577; 0,672]** | 0,414 [0,352; 0,492] | 0,43 | 0,75 |
| Corte (LightGBM) → exame, pooling max | 0,559 [0,508; 0,607] | 0,364 | – | – |
| Corte (LightGBM) → exame, pooling top-5 | 0,564 [0,512; 0,612] | 0,373 | – | – |

**Leitura honesta dos números**

- O baseline clássico tem sinal acima do acaso, mas **fraco** (AUC ≈ 0,63, IC95% não inclui 0,5).
  É o piso que o TP2 precisa superar com folga para ser considerado ganho real.
- Na CV, juntar as 4 famílias é a melhor opção (0,629 ± 0,030); isoladas ficam em 0,58–0,61
  (textura ≈ intensidade ≈ gradiente > wavelet). LightGBM (0,628) e regressão logística (0,629)
  empatam; **as diferenças entre os melhores modelos estão dentro do desvio entre dobras**
  (≈ 0,03) e não foram testadas com teste pareado, então não afirmamos que um é melhor.
- Ablações (melhor configuração): desbalanceamento (nenhum 0,630 / class_weight 0,629 /
  SMOTE 0,623), pooling (mean 0,625 / mean+max 0,620 / completo 0,629) e ROI (com 0,621 / sem
  0,619). Todas dentro do ruído: a ROI não melhorou a AUC (mudou apenas o equilíbrio
  sensibilidade/especificidade para o mesmo limiar) e SMOTE não ajudou.
- Importância por permutação (teste, queda de AUC): gradiente 0,069 > intensidade 0,036 ≈
  textura 0,034 >> wavelet 0,001. Wavelet quase não contribui.
- **Nível de corte:** AUC 0,84 na CV, mas **0,79 só em cortes torácicos**, porque parte do
  desempenho vem do atalho de posição descrito em 4.5. A agregação para exame cai para ≈ 0,56–0,61,
  pior que usar as características agregadas diretamente (0,63).
- O limiar é escolhido por Youden nas predições internas da CV; no teste a sensibilidade (0,43)
  ficou abaixo da CV (≈ 0,58), então o limiar não transfere perfeitamente.
- Subgrupos (teste, sensibilidade): central 0,49, esquerdo 0,46, direito 0,41, crônico 0,35,
  VD/VE ≥ 1 0,48 vs < 1 0,38. Os subgrupos têm 9 a 160 exames; os pequenos (crônico + agudo,
  n = 9) são apenas indicativos. `qa_motion=1` e `qa_contrast=1` têm 0 exames na amostra de
  teste (NaN), e `true_filling_defect_not_pe=1` tem 5 exames (AUC 0,000 não é interpretável:
  só há uma classe de rótulo em cada grupo).
- **Não verificado:** os 205 exames com `RescaleIntercept = 0` não tiveram o HU conferido; a
  unidade amostral é o exame, e a independência entre exames (1 exame = 1 paciente) é uma
  suposição, pois os DICOMs são anonimizados.

**Incidentes de execução (registrados por transparência):** dois kernels do Kaggle travaram sem
erro num bloco de extração (sem causa identificada), o que exigiu refazer esses exames em
kernels menores; a extração ganhou um limite de tempo por corte e por exame (processo separado
morto após 15 min, exame registrado como excluído). Nenhum exame precisou ser excluído, e as
características dos exames refeitos vêm do mesmo código, exceto essa proteção.

## 4.7 Análise de erro qualitativa (`results/figures/fig_error_gallery.png`)

![galeria](results/figures/fig_error_gallery.png)

**Critério (definido antes de olhar as imagens):** no conjunto de teste, para cada célula da
matriz de confusão (VP, VN, FP, FN) mostramos os 3 exames com a maior confiança *dentro da
célula* (mais alto para VP/FP, mais baixo para VN/FN) e, de cada um, o corte com maior
probabilidade do classificador de corte. Amarelo: ROI; vermelho: candidatos a falha de
enchimento. São **12 imagens escolhidas por confiança, não uma amostra aleatória**; servem para
levantar hipóteses, que **não foram testadas** (a evidência quantitativa está nas seções 4.6).

O que as imagens mostram, e as causas que hipotetizamos:

1. **A ROI falha em parte dos exames.** Em 5 das 12 imagens o casco convexo "vaza" para fora do
   tórax (cunha até a mesa de exame em VN 1 e FN 1; arestas retas em FP 1, FP 3 e VP 2). *Hipótese:* ar
   fora do corpo ou entre a mesa e o paciente é tomado como pulmão e entra no casco; isso
   contamina as estatísticas de intensidade, textura e gradiente do corte.
2. **Os candidatos a falha de enchimento caem em estruturas que não são trombo:** raiz da aorta e
   valvas/calcificações (VP 2, VP 3, VN 2), esterno (VN 2), corpo vertebral e esôfago (FP 1 tem o
   maior agrupamento vermelho justamente sobre a coluna). *Hipótese:* a heurística de HU e forma
   (seção 4.1) não distingue trombo de calcificação, osso esponjoso e parede cardíaca; a remoção
   de osso por pico local melhorou o caso da vértebra, mas não resolve o esterno nem as valvas.
3. **Acertar o exame não significa acertar o corte.** Em VP 1 e em FN 3 o corte mais suspeito
   tem rótulo 0 (sem êmbolo). *Hipótese:* o exame foi classificado como positivo (VP 1) ou
   negativo (FN 3) por características globais, e não por ver o trombo, o que combina com o
   nível de corte ter AUC 0,84 mas só 0,79 em cortes torácicos e com a agregação corte → exame
   (0,56) ser pior que o pooling das características (0,63).
4. **Falsos negativos com bom corte e exame baixo.** Em FN 1 o corte mais suspeito é de fato
   positivo (p = 0,73), mas a probabilidade do exame é 0,19. *Hipótese:* um êmbolo visível em
   poucos cortes é diluído pelo pooling (média, desvio e percentil 90 de ~125 cortes por exame).
   O pooling por máximo não resolveu na CV (0,607 vs 0,629), então o problema também está na
   variabilidade dos cortes negativos.
5. **Opacificação do contraste varia.** Em FN 2 as artérias pulmonares quase não realçam, e
   nesses exames a máscara de vaso (150–600 HU) tem pouco a detectar. *Hipótese:* a
   temporização do contraste degrada o sinal que nossos descritores exploram. Nos FP 1–2, o
   realce é intenso e o modelo ainda assim marca positivo, o que sugere que ele também reage a
   fatores de aquisição e anatomia, e não só a falhas de enchimento.

Limitação desta análise: sem leitura radiológica, não sabemos se o êmbolo de cada VP/FN está nos
cortes mostrados, e o rótulo de corte é a única verdade disponível.

## 5. Como reproduzir

### No Kaggle (recomendado: dados sem download)

1. `notebooks/00_eda.ipynb`: EDA e geração da partição e da amostra (`splits/`).
2. `notebooks/kaggle_01_extract.ipynb`: extração de características (CPU, ≈ 8,5 s por exame em 4 CPUs,
   ou ≈ 7 h de CPU para 3.000 exames; divida em *shards* e rode em paralelo; até 5 sessões
   de CPU simultâneas no Kaggle). Use **Save Version** para a saída virar um Dataset.
3. `notebooks/kaggle_02_experiments.ipynb`: adicione esse Dataset como Input e rode. Ele gera
   `results/` (tabelas, `RESULTS.md` e figuras).

Cada notebook clona este repositório (é preciso ligar **Internet** nas configurações) ou copia
o código de um Dataset chamado `ap2-topicos-code`, e depois instala `requirements-kaggle.txt`.

### Local ou outra máquina

```bash
pip install -r requirements.txt
```

```bash
export PE_DATA_ROOT=/caminho/rsna-str-pulmonary-embolism-detection
```

```bash
python scripts/01_make_split_and_sample.py
```

```bash
python scripts/02_extract_features.py
```

```bash
python scripts/03_run_experiments.py
```

```bash
python scripts/04_make_figures.py --gallery
```

### TP2: figura da grade de aumentos (CPU, sem baixar dados)

Mostra cada transformação isolada, no valor máximo da política `strong`, e amostras aleatórias
das políticas `main` e `strong`, sobre cortes reais de TC que já estão em
`results/tp2/xai/maps.npz` (semente 2026; não altera `src/pe_tp2/augment.py`):

```bash
python scripts/15_aug_grid.py
```

A saída é `results/tp2/fig_aug_grid.png`. Opções: `--rows` (índices dos cortes; padrão `0 2 13`),
`--samples` (amostras por política), `--out` e `--dpi`.

### Testes (sem os dados reais: geram DICOMs sintéticos)

```bash
python -m pytest -q
```

**Reprodutibilidade:**
- semente única (`seed: 42`) em `configs/config.yaml`;
- nenhum caminho absoluto no código (os caminhos são relativos à raiz do repositório ou vêm
  de `PE_DATA_ROOT`, `PE_FEATURES_DIR` ou `PE_RESULTS_DIR`);
- versões em `requirements.txt`, e as versões efetivamente usadas ficam em
  `results/environment.txt`;
- cortes ilegíveis são listados em `results/excluded_slices.csv`.

## 6. Estrutura

```
configs/config.yaml          parâmetros (amostra, pré-processamento, CV, modelos)
src/pe_baseline/             biblioteca: leitura DICOM, máscaras, descritores, modelos, protocolo
scripts/01..04_*.py          pipeline em 4 passos (cada tabela/figura sai de um script)
notebooks/                   EDA + notebooks prontos para o Kaggle
splits/                      partição fixa + amostra do TP1 (versionadas)
results/                     tabelas, figuras e RESULTS.md (versionados após a execução)
tests/                       gerador de DICOM sintético + testes do pipeline
src/pe_tp2/                  TP2: índice de cortes, dados 2.5D, modelos, treino, aumento, estatística, XAI
scripts/10..19_*.py          TP2 (redes, submissão, tabelas, explicabilidade, subgrupos, regeneração)
paper/                       artigo (IEEEtran, 4 páginas) e verificação das referências
results/tp2/                 tabelas, figuras e comprovantes do TP2
```

## 7. Referências das decisões

- Colak E. et al. The RSNA Pulmonary Embolism CT Dataset. *Radiology: Artificial Intelligence*, 3(2), 2021.
- Wittram C. et al. CT angiography of pulmonary embolism: diagnostic criteria and causes of misdiagnosis. *RadioGraphics*, 24(5), 2004.
- Haralick R., Shanmugam K., Dinstein I. Textural features for image classification. *IEEE Trans. SMC*, 3(6), 1973.
- Ojala T., Pietikäinen M., Mäenpää T. Multiresolution gray-scale and rotation invariant texture classification with local binary patterns. *IEEE TPAMI*, 24(7), 2002.
- Dalal N., Triggs B. Histograms of oriented gradients for human detection. *CVPR*, 2005.
- Mallat S. A theory for multiresolution signal decomposition: the wavelet representation. *IEEE TPAMI*, 11(7), 1989.
- Chawla N. et al. SMOTE: synthetic minority over-sampling technique. *JAIR*, 16, 2002.
- Varma S., Simon R. Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics*, 7, 2006.
- Saito T., Rehmsmeier M. The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE*, 10(3), 2015.
- Youden W. J. Index for rating diagnostic tests. *Cancer*, 3(1), 1950.
- Breiman L. Random forests. *Machine Learning*, 45, 2001. · Ke G. et al. LightGBM. *NeurIPS*, 2017.
- Huang S.-C. et al. PENet: a scalable deep-learning model for automated diagnosis of pulmonary embolism using volumetric CT imaging. *npj Digital Medicine*, 3, 2020 (referência para a fase profunda do TP2).

---

## 8. TP2: transferência de aprendizado, aumento de dados e explicabilidade

Artigo: `paper/main.tex` (IEEEtran, 4 páginas, PDF em `paper/main.pdf`). Números: `results/tp2/`.

### 8.1 Caso de avaliação e dados

- **Treino oficial completo**, sem amostragem: 7.279 exames, 1,75 milhão de cortes lidos. Os 157 exames
  indeterminados (sem verdade binária) ficam fora, como no TP1: **4.986 de treino, 712 de validação e
  1.424 de teste** (`splits/split_full_train.csv`, fixa e por exame; DICOMs anonimizados, então
  exame = paciente, suposição declarada). Nenhum corte ilegível (`n_slice_errors = 0`).
- **Teste oficial** (sem rótulos públicos): submissão tardia no Kaggle. DINOv2 ViT-S/14, ajuste fino com
  LLRD e aumento forte, 3 sementes: **log loss ponderada privada 0,282**, contra **0,560** do baseline
  trivial. Comprovantes: `results/tp2/kaggle_late_submission.md` e `*.png`.
- **Métricas complementares** na partição por exame acima: AUC por exame, IC 95% por bootstrap de exames,
  testes pareados de DeLong com correção de Holm. Época, hiperparâmetros e limiar vêm da validação.
- **Baselines do TP1** retreinados no treino completo e avaliados no mesmo teste:
  `results/tp2/tp1_full/` (clássico: AUC 0,626 [0,595; 0,658]; trivial: 0,500) e a comparação pareada
  com o DINOv2 em `results/tp2/tp1_full/vs_tp2.csv`.

### 8.2 Scripts e notebooks do TP2

| Passo | Script / notebook | Saída |
|---|---|---|
| Extração completa (todos os cortes: características do TP1 e volume uint8 256 px) | `02_extract_features.py --full --shard i --n-shards 10`; `kaggle_tp2_01_extract_full.ipynb` | `slices_*.parquet`, `volumes_*.npz` (datasets `tp2-features-s0` … `s9`) |
| Treino: congelado, ajuste fino (constante, cosseno, LLRD), aumento, 3 sementes | `10_tp2.py frozen`, `finetune`, `queue`; `kaggle_tp2_02_gpu*.ipynb` | `runs/<execução>/`: `model.pt` ou `head.pt`, `exam_{val,test}.csv`, `metrics.json` |
| Tabelas, ICs, DeLong e bootstrap pareado | `12_aggregate.py` | `results/tp2/{summary,ensemble,comparisons,seed_ensemble}.csv`, `tables.md` |
| Baseline clássico e trivial no treino completo | `17_tp1_full.py`; `kaggle_tp2_08_tp1_full.ipynb`; `18_tp1_vs_tp2.py` | `results/tp2/tp1_full/` |
| Grade visual de aumentos | `15_aug_grid.py` | `results/tp2/fig_aug_grid.png` |
| Explicabilidade (Grad-CAM, Chefer, oclusão, randomização, atalhos) | `14_explain.py`; `kaggle_tp2_06_xai.ipynb` | `results/tp2/xai/` |
| Análise por subgrupo | `16_subgroups.py`; `kaggle_tp2_07_rotulos.ipynb` (gera `exam_labels.csv`, não versionado) | `results/tp2/subgrupos/` |
| Submissão tardia (inferência a partir dos DICOMs, sem internet) | `13_kaggle_infer.py`, `11_submission.py`; `kaggle_tp2_03_sub_pacote.ipynb`, `04_submissao`, `05_trivial` | `submission.csv` no Kaggle |
| **Regenerar tabelas e figuras a partir dos pesos** | `10_tp2.py evaluate`, `19_regen_report.py`; `kaggle_tp2_09_regenerar.ipynb` | `regen/` (ver 8.4) |

Dependências com versões em `requirements.txt` (a parte de redes: `torch`, `torchvision`, `timm`);
no Kaggle, o `run.json` de cada execução grava as versões efetivamente usadas. Sementes: 0, 1 e 2 em toda
configuração; `seed: 42` na partição e no baseline clássico. Hardware: GPU T4 (2 por sessão), 2 a 4 h por
execução de ajuste fino; a extração completa leva 4 a 6,5 h por parte, em CPU, com 10 partes.

### 8.3 Pesos

Os pesos treinados ficam em pastas `ft_<modelo>_<estratégia>_<aumento>_s<semente>/model.pt` (ajuste fino;
`state_dict` em fp16) e `frozen_<modelo>_s<semente>/head.pt` (só a sonda linear: o backbone vem do timm,
com o nome e a revisão registrados em `run.json`). Cada pasta traz também as predições de validação e teste.

| Conjunto | Execuções | Onde |
|---|---|---|
| Sessões GPU A e B | 18: congelado DINOv2-S e DeiT-S; ajuste fino cosseno (DINOv2-S, DeiT-S), constante e LLRD (DINOv2-S), aumento principal | dataset Kaggle [`tp2-pesos-sessoes-ab`](https://www.kaggle.com/datasets/rawennedasilvaleite/tp2-pesos-sessoes-ab) (18 pastas, 521 MB) |
| Melhor modelo (DINOv2-S, LLRD, aumento forte, 3 sementes) | 3 | dataset Kaggle [`tp2-pesos-dinov2-llrd-strong`](https://www.kaggle.com/datasets/jaumthelink/tp2-pesos-dinov2-llrd-strong) (entrada da submissão tardia, notebook público [`tp2-submissao`](https://www.kaggle.com/code/jaumthelink/tp2-submissao)) |
| Modelos da explicabilidade (ResNet-50 cosseno forte, DINOv2 LLRD forte, DINOv2 congelado) | 3 | dataset Kaggle [`tp2-pesos-xai`](https://www.kaggle.com/datasets/jaumthelink/tp2-pesos-xai) |
| RadImageNet congelado e com ajuste fino; ResNet-50 cosseno, aumento principal | 9 | saída do notebook público [`tp2-bench`](https://www.kaggle.com/code/jaumthelink/tp2-bench/output) |
| DINOv2-S LLRD sem aumento e com aumento forte | 6 | saída do notebook público [`tp2-bech2`, versão 3](https://www.kaggle.com/code/jaumthelink/tp2-bech2/output) |
| ResNet-50 congelado; ResNet-50 cosseno forte, sementes 1 e 2 | 5 | saída do notebook público [`tp2-bech2`, versão 2](https://www.kaggle.com/code/jaumthelink/tp2-bech2/output?scriptVersionId=374663837) |
| ResNet-50 cosseno forte, semente 0 | 1 | dataset `tp2-pesos-xai` (acima) |
| ResNet-50 cosseno sem aumento | 3 | dataset Kaggle [`tp2-pesos-resnet50-sem-aumento`](https://www.kaggle.com/datasets/jaumthelink/tp2-pesos-resnet50-sem-aumento) (a versão 1 do `tp2-bech2`, que as treinou, foi interrompida antes de salvar a saída) |

Todos os links acima são públicos. RadImageNet: pesos oficiais (espelho `Lab-Rasool/RadImageNet`, revisão
fixa em `src/pe_tp2/models.py`).

### 8.4 Regenerar tabelas e figuras a partir dos pesos, sem retreinar

No Kaggle: `notebooks/kaggle_tp2_09_regenerar.ipynb`, com GPU, Internet ligada e como entradas os 10
datasets `tp2-features-*` e os pesos. Fora do Kaggle, o equivalente é:

```bash
python scripts/10_tp2.py evaluate --weights <pastas com as execuções> --out regen/runs
```

```bash
python scripts/12_aggregate.py --roots regen/runs --out regen/results/tp2
```

```bash
python scripts/19_regen_report.py --regen regen/results/tp2 --ref results/tp2
```

`evaluate` carrega cada `model.pt`/`head.pt` e refaz as predições de validação e teste (~530 mil cortes por
execução, 18 min numa T4 medidos; ~12 h para as 42 execuções em sequência). `19_regen_report.py` confere
(1) o escore de exame regenerado contra o `exam_test.csv` gravado no treino e (2) a AUC por execução contra
`results/tp2/runs.csv`, e falha acima de 0,005 de AUC ou 0,01 de escore. Como os pesos foram salvos em meia
precisão, a diferença é muito pequena, mas não zero. Medido no Kaggle com pesos reais: diferença máxima do
escore de exame de 0,0003 a 0,0014 (correlação ≥ 0,999999) e, numa execução completa (1.424 + 712 exames,
`ft_dinov2_s_llrd_main_s0`), AUC no teste 0,81339 regenerada contra 0,81342 versionada. `--only` filtra execuções e `--max-exams` limita os
exames (teste rápido). A grade de aumentos, o baseline clássico, os subgrupos e a explicabilidade são
regenerados pelos passos 3 a 6 do mesmo notebook.

As **figuras** regeneradas mostram os mesmos painéis e as mesmas amostras, mas não são idênticas pixel a pixel
ao PNG versionado: a fonte e a suavização dependem da versão do matplotlib (no Kaggle, diferença média de
~8 em 255, inclusive no painel "Original", sem transformação).

**Limites da reprodutibilidade, declarados:** a submissão tardia só pode ser refeita dentro do Kaggle
(competição de código); o resultado do treino em GPU não é bit a bit determinístico, então um retreino
dá números próximos, dentro da variação entre sementes, e não idênticos; e a regeneração a partir dos pesos
foi testada com dados sintéticos (`tests/test_tp2.py`) e, no Kaggle, com pesos reais: 2 execuções com 100
exames por partição e 1 execução completa, mais o baseline clássico completo. **As 42 execuções completas
não foram regeneradas**, nem os passos de subgrupos e de explicabilidade do notebook.

