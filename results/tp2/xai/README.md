# TP2 · Explicabilidade (Seção 6)

Gerado por `notebooks/kaggle_tp2_06_xai.ipynb` no Kaggle, com GPU T4, a partir do commit `984bcf3`. A execução levou 14,8 min.
Ela chama `scripts/14_explain.py run`. As figuras são refeitas sem GPU com:
`python scripts/14_explain.py figures --out results/tp2/xai`, que usa `maps.npz`.

## Modelos comparados

| papel | execução | AUC por corte (4000 cortes de teste) |
|---|---|---|
| melhor CNN | ResNet-50, fine-tuning completo, cosine + aug. forte, semente 0 | 0,914 |
| melhor ViT | DINOv2-S, fine-tuning com LLRD + aug. forte, semente 0 | 0,915 |
| congelado | DINOv2-S congelado + sonda linear, semente 0 | 0,852 |

## Métodos

Usamos dois métodos de natureza diferente.

- **Interno (gradiente):**
  - Grad-CAM na `layer4` da CNN.
  - Relevância de Chefer et al. (gradiente × atenção, propagada pelos blocos) nos ViTs.
- **Perturbação (caixa-preta):** oclusão.
  - Janela de 32 px com passo de 16.
  - A região ocluída é preenchida com a imagem borrada.
  - O mapa mede a queda do logit de TEP.

O Grad-CAM também foi calculado nos ViTs, no `norm1` do último bloco, mas não serve como método interno deles. No ViT ajustado, 12 dos 36 mapas saíram identicamente nulos e 86% dos pixels ficaram em zero. Isso acontece porque o sinal que chega aos tokens de patch no último bloco é quase todo negativo, e o ReLU o elimina. Por isso o método interno dos ViTs é Chefer. Os mapas de Grad-CAM dos ViTs continuam em `maps.npz` como registro desse achado.

## Critério de seleção (fixado antes dos mapas)

O sorteio usa a semente 2026, `SELECT_SEED` em `src/pe_tp2/explain.py`. O arquivo `selection.csv` é gravado antes de qualquer mapa ser calculado.

- **Comuns:**
  - 12 exames de teste com TEP, usando o corte positivo mediano em z;
  - 6 exames sem TEP, usando o corte central.
- **Erros de cada modelo:**
  - 3 falsos negativos: os exames positivos com o menor escore de exame (média dos 5 maiores cortes), usando o corte positivo mediano;
  - 3 falsos positivos: os cortes de maior p em exames negativos, um por exame.

Todos os modelos são explicados em todos os 36 exemplos. A tabela completa está em `examples.csv`.

## Resultados

### Onde os modelos olham

Figuras: `fig_xai_comum.png` e `fig_xai_erros.png`.

- **ViT ajustado (Chefer):**
  - Os mapas são compactos e caem em ramos das artérias pulmonares, tanto hilares quanto segmentares.
  - É o comportamento mais coerente com a tarefa.
- **CNN ajustada (Grad-CAM):**
  - Os mapas são mais difusos.
  - Em geral cobrem o mediastino e os hilos pulmonares.
  - Em vários exemplos também cobrem a coluna (#2, #12) ou o parênquima periférico de um pulmão.
- **Modelo congelado (Chefer):**
  - Os mapas se espalham pelo corpo todo: parede torácica, coluna e bordas.
  - A sonda linear sobre atributos genéricos não aprendeu a localizar a artéria.
  - Isso combina com o AUC menor.
- **Concordância (Spearman médio entre mapas, `agreement.csv`):**
  - Entre os métodos internos:
    - CNN × ViT: 0,50;
    - ViT ajustado × congelado: 0,75. Os dois partem do mesmo backbone DINOv2, que domina a estrutura de atenção.
  - Entre as oclusões:
    - CNN × ViT: 0,26;
    - ajustados × congelado: 0,11 a 0,13.
  - Dentro de cada modelo, método interno × oclusão: 0,37 na CNN, 0,25 no ViT e 0,20 no congelado.
  - Os dois métodos concordam só parcialmente. Por isso não tiramos conclusões de um mapa isolado.

### Teste de randomização (Adebayo et al.)

Figura: `fig_xai_randomizacao.png`. Os pesos são trocados por ruído gaussiano em cascata, do topo da rede para a entrada. Medimos a semelhança com o mapa original por Spearman de |mapa| e por SSIM, em 18 exemplos.

- **Chefer (ViT): passa no teste.**
  - Spearman de 0,81 com a cabeça randomizada e 0,57 com os blocos 10-12.
  - Cai para 0 ou menos (−0,21 a 0,09) a partir dos blocos 7-9.
  - O SSIM vai a 0,05.
  - O valor alto depois de randomizar só a cabeça é esperado: a relevância propagada depende sobretudo das atenções, e não da direção do classificador.
- **Grad-CAM (CNN): o mapa original não sobrevive à randomização, mas o comportamento é errático.**
  - Ao randomizar até a `layer4` (16 de 18 exemplos) e até a `layer2` (18 de 18), o mapa sai nulo. Na figura, isso aparece como similaridade 0.
  - Nas demais etapas, o Spearman fica entre −0,39 e 0,01.
  - Não sobra estrutura do mapa original.
- **Oclusão: falha parcial.**
  - O sinal se inverte ao randomizar a cabeça (Spearman com sinal de −0,54 na CNN e −0,52 no ViT).
  - Com sinal, a correlação fica em torno de 0 em todas as etapas.
  - A magnitude, porém, mantém Spearman |mapa| de 0,4 a 0,5 e SSIM de 0,5 a 0,6 mesmo com a rede inteira aleatória.
  - Ou seja, a forma da oclusão vem em boa parte da própria imagem (onde há estrutura que muda o logit de qualquer rede), e não do que o modelo aprendeu. Só o sinal é específico do modelo.

### Atalhos (DeGrave et al., Zech et al.)

Dados em `shortcut.csv` e `masking.csv`.

- **Fração da atribuição fora do corpo.** O corpo ocupa 56% da área do corte; fora dele estão a mesa, o ar e as anotações.

  | modelo | método | atribuição fora do corpo |
  |---|---|---|
  | CNN | Grad-CAM | 0,09 |
  | CNN | oclusão | 0,10 |
  | ViT | Chefer | 0,10 |
  | ViT | oclusão | 0,11 |
  | congelado | Chefer | 0,20 |
  | congelado | oclusão | 0,23 |
  | congelado | Grad-CAM | 0,39 |

  - Os modelos ajustados concentram cerca de 4× mais atribuição dentro do corpo do que o acaso.
  - O congelado com Grad-CAM se aproxima da proporção de área. Em 42% dos exemplos ele passa dela, com faixas nas bordas laterais. Esse é o padrão de atalho.
- **Borda de 10% da imagem:**
  - ajustados: 0,08 a 0,11, contra 0,35 da área;
  - congelado com Grad-CAM: 0,36.
- **Teste de mascaramento.** Zeramos tudo fora do corpo em 4000 cortes de teste (2000 com TEP).

  | modelo | AUC original | AUC mascarado | média de \|Δp\| | rótulos que trocam em 0,5 |
  |---|---|---|---|---|
  | CNN | 0,9142 | 0,9143 | 0,027 | 3,4% |
  | ViT | 0,9154 | 0,9149 | 0,030 | 3,3% |
  | congelado | 0,8522 | 0,8572 | 0,046 | 4,1% |

  - Nenhum modelo depende do que está fora do corpo.
  - No congelado, o AUC até sobe um pouco (+0,005). A atribuição fora do corpo que o Grad-CAM mostra é ruído que atrapalha, e não um atalho que ajuda.
  - O teste não descarta atalhos dentro do corpo, como fios de contraste ou cateteres. Fica registrado como limitação.

### Análise de erros ligada aos mapas

Figura: `fig_xai_erros.png`, com 2 FN e 2 FP de cada modelo ajustado.

- **Falsos negativos:**
  - Todos os 7 exames distintos são TEP unilateral e não central. Seis são `rightsided_pe` ou `leftsided_pe` puros, e um (#30) é crônico.
  - São êmbolos periféricos ou segmentares, pequenos no corte.
  - Nos FN, o Chefer do ViT ainda cai em ramos arteriais (#19, #24, #25), mas com p de 0,04 a 0,12. O modelo olha para o lugar certo e não encontra a falha de enchimento.
  - O Grad-CAM da CNN nos FN #18 e #19 vai para a parede torácica lateral, fora dos vasos.
  - Na oclusão, a fração fora do corpo sobe nos FN (CNN 0,16; ViT 0,16 contra 0,08 a 0,11 nos acertos). Nos erros por omissão, a evidência a favor de TEP fica mais espalhada.
  - O congelado discorda dos ajustados nesses FN (p de 0,26 a 0,75), mas com mapas difusos. Não é uma detecção localizada.
- **Falsos positivos:**
  - Os FP de alta confiança (p ≥ 0,94) caem em cortes com artérias segmentares bem contrastadas e bifurcações (#21, #22, #27).
  - Os dois ajustados marcam as mesmas estruturas: o Chefer do ViT e a oclusão da CNN apontam ramos arteriais simétricos nos dois hilos.
  - Só um FP tem `flow_artifact` (#29). Nenhum tem `true_filling_defect_not_pe`.
  - A interpretação é que o modelo associa "artéria segmentar visível" a TEP. Faltam a ele a resolução e o contexto 3D para separar um vaso normal de uma falha de enchimento.
  - Os FN e FP vêm da mesma limitação: a decisão é feita sobre um corte de 2,5D (3 cortes vizinhos) a 256 px, onde êmbolos segmentares ocupam poucos pixels.

## Arquivos

| arquivo | conteúdo |
|---|---|
| `selection.csv` | exemplos sorteados (gravado antes dos mapas) |
| `examples.csv` | seleção + rótulos de exame + p de cada modelo |
| `maps.npz` | imagens e mapas normalizados (máx \|valor\| = 1), float16 |
| `shortcut.csv` | frações de atribuição fora do corpo / na borda por exemplo, modelo e método |
| `agreement.csv` | Spearman entre métodos e entre modelos por exemplo |
| `randomization.csv`, `randomization_maps.npz` | cascata de Adebayo (18 exemplos × 6 etapas) |
| `masking.csv` | AUC antes/depois de mascarar fora do corpo |
| `xai_report.json` | pastas dos pesos, dispositivo, tempo |
