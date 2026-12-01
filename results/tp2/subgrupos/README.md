# TP2 · Análise por subgrupo

Este diretório tem a análise por subgrupo no **nosso teste**: 1.424 exames, dos quais 442 têm TEP. Cada exame corresponde a um paciente.

## Como regenerar

```
python scripts/16_subgroups.py --labels kaggle_outputs/rotulos/exam_labels.csv --out results/tp2/subgrupos
```

O arquivo `exam_labels.csv` sai do notebook `notebooks/kaggle_tp2_07_rotulos.ipynb`, que no Kaggle se chama `tp2-rotulos`. A execução roda sem GPU e leva 3,5 min. O notebook junta os rótulos de exame do `train.csv` com o cabeçalho DICOM de um arquivo por exame. Esse arquivo é dado da competição e por isso não está no repositório. Aqui ficam apenas as métricas agregadas.

## Protocolo

**Modelos.** São três, cada um o melhor da sua família pela AUC média de validação, mesmo critério de `12_aggregate.py`:

| papel | modelo |
|---|---|
| melhor ViT | DINOv2 com LLRD e aumento forte |
| melhor CNN | ResNet-50 com cosseno e aumento forte |
| melhor congelado | DeiT-S com sonda linear |

O escore de cada exame é a média das 3 sementes.

**Limiar.** Usamos o ponto de Youden calculado na validação, nunca no teste.

**Subgrupos "positivos".** São recortes dos exames com TEP. Para cada um calculamos:
- a AUC dos positivos do subgrupo contra todos os negativos;
- a sensibilidade no limiar, com IC exato de Clopper-Pearson.

**Estratos.** São recortes de todos os exames. Para cada um calculamos a AUC dentro do estrato e a sensibilidade e a especificidade no limiar.

**Comparações planejadas.** A diferença de AUC é estimada por bootstrap por exame (2000 reamostras, a mesma reamostragem para os dois lados), e os p-valores são corrigidos por Holm dentro de cada modelo.

**Subgrupos que não entraram:**
- *Fabricante:* o campo `Manufacturer` veio vazio em 100% dos DICOMs, apagado na anonimização da competição.
- *`qa_motion` e `qa_contrast`:* só aparecem em exames indeterminados (63 e 122), que foram excluídos do treino e do teste pela mesma regra do TP1.

## Resultados

As tabelas completas estão em `subgroups.md`, e a figura em `fig_subgroups.png`.

**1. Central × não central é o maior efeito, nos três modelos.** No melhor ViT:

| subgrupo | AUC | sensibilidade |
|---|---|---|
| TEP central | 0,965 | 0,95 |
| TEP não central | 0,798 | 0,62 |

A diferença é de +0,167 [IC 95% +0,129; +0,202], com p de Holm < 0,001. A CNN (+0,171) e o congelado (+0,164) mostram o mesmo padrão. Isso bate com a análise de erros da explicabilidade: os 7 falsos negativos examinados eram todos TEP unilateral e não central.

**2. Carga do êmbolo.**
- TEP bilateral: AUC de 0,916.
- TEP só à esquerda: 0,692.
- TEP só à direita: 0,737.
- A diferença entre esquerda e direita não é significativa (p de Holm = 0,96). O efeito é da extensão do êmbolo, e não do lado.
- VD/VE ≥ 1, marcador de TEP com repercussão hemodinâmica, tem AUC maior que VD/VE < 1: +0,098 [+0,054; +0,143], com p < 0,001.
- Em resumo, o modelo acerta mais os casos graves e erra os êmbolos pequenos e periféricos.

**3. Crônico × agudo.**
- No ViT, os casos crônicos (crônico ou agudo + crônico) têm AUC de 0,757, contra 0,846 nos agudos: −0,089 [−0,154; −0,026], com p de Holm = 0,025.
- A CNN mostra o mesmo efeito, mas fica no limite da significância (p de Holm = 0,050).
- O TEP crônico aparece como espessamento mural e redes intraluminais, e não como a falha de enchimento central típica do caso agudo. Esse padrão é mais raro no treino.

**4. Aquisição (exploratório, IC largo).** Nenhuma diferença é significativa:

| estrato | AUC do ViT | comparação | p de Holm |
|---|---|---|---|
| artefato de fluxo (n = 50, 8 com TEP) | 0,762 | contra 0,831 sem artefato | 0,96 |
| espessura > 1,25 mm (n = 47) | 0,775 | contra 0,832 com espessura ≤ 1,25 mm | 0,96 |
| kVp < 120 | 0,799 | contra 0,838 com kVp ≥ 120 | 0,76 |

Os estratos raros têm n pequeno demais para tirar conclusões.

**5. O ranking dos modelos se mantém em todos os subgrupos.**
- O ViT fica à frente ou empata com a CNN em todos os subgrupos.
- O congelado fica bem abaixo em todos eles: AUC de 0,52 a 0,72.
- Os ganhos do ajuste fino não vêm de um único subgrupo fácil.

## Arquivos

| arquivo | conteúdo |
|---|---|
| `subgroups.csv` | uma linha por modelo × subgrupo (n, AUC e IC, sensibilidade, especificidade, limiar) |
| `subgroup_comparisons.csv` | comparações planejadas (diferença de AUC, IC, p bootstrap, p Holm) |
| `subgroups.md` | as mesmas tabelas, legíveis |
| `fig_subgroups.png` | forest plot da AUC por subgrupo nos três modelos |
