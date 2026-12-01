# Baseline clássico do TP1 no treino completo (mesmo teste dos modelos do TP2)

`all + regressão logística` (a melhor configuração do TP1, `results/final_config.json`) retreinado
em todo o `train` da partição fixa e avaliado nos mesmos **1.424 exames de teste** dos modelos do
TP2, mais o baseline trivial nesse teste. Código: `scripts/17_tp1_full.py`; notebook:
`notebooks/kaggle_tp2_08_tp1_full.ipynb` (kernel `tp1-full`, CPU, commit `7b76b8d`).

## Resultado (teste, 1.424 exames; IC 95% por bootstrap de exames, 2.000 reamostragens)

| Modelo | AUC-ROC | AUC-PR | Sens. | Espec. |
|---|---|---|---|---|
| **all + logreg, todos os cortes** | **0,626** [0,595; 0,658] | 0,437 [0,394; 0,487] | 0,593 | 0,614 |
| all + logreg, 1 corte a cada 2 (como no TP1) | 0,628 [0,598; 0,660] | 0,443 [0,401; 0,494] | 0,525 | 0,680 |
| baseline trivial (prevalência do treino, 0,310) | 0,500 | 0,310 [0,286; 0,335] | 0,000 | 1,000 |
| *TP1, amostra: 2.400 exames de treino, 600 de teste* | *0,625 [0,577; 0,672]* | *0,414 [0,352; 0,492]* | *0,425* | *0,746* |

Sensibilidade e especificidade no limiar de Youden da **validação** (712 exames), como nos modelos
do TP2 (limiar 0,497 com todos os cortes; 0,523 com 1 a cada 2). O limiar do protocolo do TP1
(Youden nas predições fora-da-dobra do treino) também está em `metrics.json`
(`threshold_tp1_protocol`, `test_at_tp1_threshold`). AUC na validação: 0,645 [0,600; 0,686].

**Leitura.** Usar o treino completo (4.986 exames, 2,1 vezes a amostra do TP1) e todos os cortes
**não melhorou** o baseline: a AUC no teste é 0,626 contra 0,625 do TP1. O intervalo ficou mais
estreito (0,595–0,658, contra 0,577–0,672), porque o teste tem 2,4 vezes mais exames. A comparação
com a linha do TP1 não é exatamente igual: o TP1 testou em 600 exames (que estão dentro destes
1.424), treinou em menos exames e escolheu o limiar de outro modo. Ela serve só como ordem de grandeza.

## Os dados e o protocolo

- **Exames:** 4.986 de treino, 712 de validação e 1.424 de teste, os não indeterminados da partição
  `splits/split_full_train.csv`; nenhum exame da partição ficou sem características
  (`n_exams_missing = 0`) e nenhum corte deu erro (`n_slice_errors = 0`).
- **Cortes lidos:** 1.753.914 (mediana de 234 por exame com todos os cortes; 117 com 1 a cada 2,
  igual aos ~123 por exame do TP1).
- **Características:** 438 por corte (família `all`, sem as colunas `noroi_`); 4 estatísticas por
  exame (média, desvio, máximo, p90) = 1.752 por exame, com `pe_baseline.aggregate.pool_features`.
- **Modelo:** imputação (mediana), padronização, PCA a 95% ou não, regressão logística com
  `class_weight`; `C` e o PCA escolhidos por RandomizedSearchCV (8 candidatas, AUC, 3 dobras agrupadas
  por exame) **só no treino**. Foi escolhido `C = 0,000826` com PCA a 95%, **o mesmo valor do TP1**: a
  busca usa a mesma semente (42) e portanto sorteia as mesmas 8 candidatas, e a melhor foi a mesma.
  Não é uma confirmação independente do valor.
- **O teste só entra nas métricas e no IC**, uma única vez. Um teste automatizado confere que inverter
  os rótulos do teste não muda nenhum escore de validação ou de teste.
- **Duas decisões que diferem do TP1** (o protocolo de CV aninhada do TP1 não foi alterado):
  o TP1 usava 1 corte a cada 2 (`sample.slice_stride: 2`), e aqui há todos (a variante com 1 a cada 2
  está na tabela); e o limiar principal vem da validação, não das predições fora-da-dobra.
- **Uma única execução:** o baseline não tem 3 sementes como as redes (o ajuste é determinístico
  dada a semente 42), então o IC cobre só a amostragem dos exames de teste, não a variação do treino.

## Usar todos os cortes mantém a agregação válida?

Sim, com uma ressalva sobre o máximo. `pooling_check.csv` compara, nos 4.986 exames de treino, cada
característica agregada com todos os cortes e só com os de índice par (o mesmo subconjunto do TP1).
`deslocamento` é a diferença das médias em desvios padrão entre exames; `corr` é a correlação entre
as duas versões:

| Estatística | Deslocamento (mediana) | Deslocamento (p95 do valor absoluto) | Corr. (mediana) | Corr. (mínima) |
|---|---|---|---|---|
| média | 0,000 | 0,007 | 0,998 | 0,986 |
| desvio | 0,000 | 0,007 | 0,995 | 0,951 |
| máximo | **0,158** | 0,205 | 0,947 | 0,835 |
| p90 | 0,019 | 0,030 | 0,990 | 0,976 |

Média, desvio e p90 praticamente não mudam. O **máximo sobe cerca de 0,16 desvio padrão**, como
esperado: é o máximo de cerca do dobro de cortes. Isso não se refletiu no resultado: a AUC no teste
com todos os cortes (0,626) e com 1 a cada 2 (0,628) diferem 0,003, dentro do IC. Não rodei um teste
pareado entre as duas.

## Arquivos

- `exam_val.csv`, `exam_test.csv`: `StudyInstanceUID, score, pe` (modelo principal, todos os cortes).
- `metrics.json`: métricas de validação e teste, ICs, limiares, hiperparâmetros.
- `stride2/` e `trivial/`: o mesmo para a variante com 1 corte a cada 2 e para o baseline trivial.
- `pooling_check.csv`, `run_info.json` (contagens, versões, commit).

## Execução

Kernel `tp1-full` (CPU, 4 núcleos, Internet ligada para clonar o repositório), 10 datasets
`tp2-features-s0` a `s9` como entrada: **5,4 min no script** (3,1 min lendo os 200 parquets, cerca de 1 min
por modelo), 5,7 min no notebook inteiro. Para regenerar fora do Kaggle:

```bash
python scripts/17_tp1_full.py --inputs <pasta com os tp2-features-*> --out tp1_full
```
