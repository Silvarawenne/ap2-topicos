# Submissões tardias no Kaggle (teste oficial)

Caso de avaliação da Seção 2 do enunciado: o teste oficial da RSNA-STR PE não tem rótulos
públicos, então ele é avaliado por submissão tardia. As métricas na nossa partição por paciente
(results/tp2/tables.md) ficam como complementares.

Métrica: weighted log loss da competição (menor é melhor). A competição é de código: o Kaggle
reexecuta o notebook, sem internet, sobre o teste oculto (~650 exames públicos + ~1.517 privados).

| Submissão | Notebook | Private Score | Public Score |
|---|---|---|---|
| Baseline trivial (prevalências do treino) | `tp2-trivial`, Version 1 (`notebooks/kaggle_tp2_05_trivial.ipynb`) | 0.560 | 0.555 |
| **DINOv2 ViT-S/14, ajuste fino LLRD, aumento strong, 3 sementes** | `tp2-submissao`, Version 1 (`notebooks/kaggle_tp2_04_submissao.ipynb`) | **0.282** | 0.292 |

Redução da log loss privada em relação ao trivial: 0.278 (−50%).

Comprovantes: `kaggle_late_submission.png` (modelo) e `kaggle_late_submission_trivial.png`
(as duas submissões na lista "My Submissions", status "Succeeded (after deadline)").

## Detalhes

* Código das duas: commit `cfde6054ac5565644dd4a4b61676267ecbc95a12`, copiado pelo notebook
  `tp2-sub-pacote` (que também grava `priors.json`, as prevalências do treino, e as wheels offline).
* Modelo: `scripts/13_kaggle_infer.py`; pesos no dataset Kaggle `tp2-pesos-dinov2-llrd-strong`.
  Volumes refeitos dos DICOMs → 2.5D → 3 sementes (média) → correção de prior nos cortes e Platt
  (validação) nos exames → 10 rótulos → regras de consistência.
* Trivial: `pe_tp2.submission.build(..., constant=True)`, as mesmas regras de consistência.
* Verificação do modelo na execução de commit (650 exames públicos, 2×T4): concordância com as
  predições da extração com pearson 0,999999 e diferença máxima 0,0012 em cada semente;
  0 violações de consistência; 0 exames sem predição; 0 cortes ilegíveis; 152.703 linhas; 19 min.
* O baseline clássico do TP1 não foi submetido (exigiria refazer suas features a partir dos DICOMs
  dentro do notebook); ele é comparado só na partição por paciente.
* **Conjunto de sementes é um fator à parte.** A submissão usa a média das 3 sementes, então a
  pontuação oficial inclui o efeito do conjunto. Na nossa partição esse efeito é pequeno: a AUC do
  conjunto é 0,829 contra 0,823 de uma semente em média (+0,006, IC 95% [+0,004; +0,008]; ver
  `seed_ensemble.csv` e a última tabela de `tables.md`). Não há submissão de uma semente só, então
  o efeito do conjunto não foi medido no teste oficial.
