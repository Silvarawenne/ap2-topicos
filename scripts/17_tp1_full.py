"""TP2 — baseline clássico do TP1 (all + regressão logística) retreinado no treino COMPLETO e
avaliado no mesmo teste dos modelos do TP2, mais o baseline trivial nesse mesmo teste.

  python scripts/17_tp1_full.py --inputs /kaggle/input --out /kaggle/working/tp1_full

Entradas: os datasets `tp2-features-s0 … s9` (saída da extração completa, `--full`): só os
`slices_*.parquet` são lidos (os `volumes_*.npz` não). A busca é rasa e restrita a esses
datasets (nada de varrer a pasta da competição, com ~1,8 milhão de DICOMs).

Protocolo (o mesmo do TP1, `pe_baseline.evaluate.fit_tuned`; ver README da pasta de resultados):
  1. cada exame vira um vetor: estatísticas (média, desvio, máximo, p90) de cada descritor sobre
     os cortes, `pe_baseline.aggregate.pool_features` (família `all`, sem as colunas `noroi_`);
  2. partição fixa por paciente `splits/split_full_train.csv`, sem os exames indeterminados;
  3. imputação (mediana) -> padronização -> PCA(95%) ou não -> regressão logística com
     class_weight, C e PCA escolhidos por RandomizedSearchCV (AUC, 3 dobras agrupadas por exame)
     SOMENTE no treino;
  4. limiar de Youden na VALIDAÇÃO (como nos modelos do TP2); o limiar do protocolo do TP1
     (Youden nas predições fora-da-dobra do treino) também é gravado;
  5. o teste só entra em métricas e IC (bootstrap por exame = por paciente).

Diferença em relação ao TP1: lá se usava 1 corte a cada 2 de cada exame (`sample.slice_stride: 2`);
na extração completa há todos. Como o máximo e o p90 por exame dependem do número de cortes, a
mesma passada de leitura também agrega só os cortes de `vol_idx` par (= o mesmo subconjunto do
TP1) e treina o mesmo modelo nele; `pooling_check.csv` mede o deslocamento das características.

Saída (em --out): exam_val.csv, exam_test.csv (StudyInstanceUID, score, pe), metrics.json,
stride2/ (mesma coisa com 1 corte a cada 2), trivial/ (DummyClassifier(strategy="prior")),
pooling_check.csv e run_info.json.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import sklearn  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from pe_baseline.aggregate import POOL_STATS, family_columns, pool_features  # noqa: E402
from pe_baseline.config import load_config, repo_path  # noqa: E402
from pe_baseline.data import STUDY  # noqa: E402
from pe_baseline.evaluate import fit_tuned, scores_of  # noqa: E402
from pe_tp2.stats import bootstrap_ci, metrics_at, youden  # noqa: E402

FAMILY_PREFIXES = ("int_", "tex_", "grad_", "wav_")      # família `all` (sem `noroi_`)


def log(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def find_dataset_dirs(roots, dataset_glob="tp2-features-*", max_depth=2) -> list[Path]:
    """Pastas dos datasets: o Kaggle monta em /kaggle/input/<nome> ou um ou dois níveis abaixo
    (ex.: /kaggle/input/datasets/<dono>/<nome>). Só olha nomes de pasta até `max_depth` níveis
    (nunca desce nas pastas de exames da competição, com ~1,8 milhão de DICOMs)."""
    dirs, seen = [], set()
    for root in roots:
        for depth in range(max_depth + 1):
            for d in sorted(Path(root).glob("*/" * depth + dataset_glob)):
                if d.is_dir() and d.resolve() not in seen:
                    seen.add(d.resolve())
                    dirs.append(d)
    return dirs


def find_slice_files(roots, dataset_glob="tp2-features-*", max_depth=4) -> list[Path]:
    """slices_*.parquet dentro desses datasets, com profundidade limitada (sem os.walk)."""
    files, seen = [], set()
    for ds in find_dataset_dirs(roots, dataset_glob):
        for depth in range(max_depth + 1):
            for f in sorted(ds.glob("*/" * depth + "slices_*.parquet")):
                if f.name not in seen:                 # o mesmo bloco anexado duas vezes
                    seen.add(f.name)
                    files.append(f)
    return files


def pool_all_files(files, wanted: set, log=log):
    """Lê cada parquet só com as colunas necessárias e agrega por exame, nas duas variantes.

    Todos os cortes de um exame ficam no mesmo arquivo (a extração agrupa por exame), então
    agregar arquivo a arquivo é exato e a memória não cresce com o número de cortes.
    """
    names = pq.ParquetFile(files[0]).schema_arrow.names
    cols = [c for c in names if c.startswith(FAMILY_PREFIXES)]
    need = [STUDY, "status", "vol_idx", *cols]
    miss = [c for c in need if c not in names]
    if miss:
        raise SystemExit(f"{files[0].name}: faltam colunas {miss[:5]}")
    pooled_all, pooled_s2, seen = [], [], set()
    n_slices = n_err = 0
    t0 = time.time()
    for i, f in enumerate(files):
        df = pq.read_table(f, columns=need).to_pandas()
        df = df[df[STUDY].isin(wanted)]
        n_slices += len(df)
        n_err += int((df["status"] != "ok").sum())
        dup = seen & set(df[STUDY])
        if dup:
            raise SystemExit(f"{f.name}: {len(dup)} exames já lidos em outro arquivo "
                             f"(extração duplicada ou blocos de exames divididos)")
        seen |= set(df[STUDY])
        if len(df):
            pooled_all.append(pool_features(df))
            pooled_s2.append(pool_features(df[df["vol_idx"] % 2 == 0]))   # = 1 corte a cada 2 (TP1)
        if (i + 1) % 20 == 0 or i + 1 == len(files):
            log(f"  {i + 1}/{len(files)} arquivos, {len(seen)} exames, {time.time() - t0:.0f}s")
    return (pd.concat(pooled_all, ignore_index=True), pd.concat(pooled_s2, ignore_index=True),
            {"n_files": len(files), "n_slices_read": n_slices, "n_slice_errors": n_err,
             "n_columns_read": len(cols)})


def pooling_check(pa: pd.DataFrame, ps: pd.DataFrame, exam_ids) -> pd.DataFrame:
    """Quanto muda cada estatística por exame ao passar de 1 corte a cada 2 para todos os cortes.

    shift = (média_todos − média_stride2) / desvio_stride2 de cada característica (em desvios
    padrão entre exames); corr = correlação de Pearson entre as duas versões da característica."""
    a = pa.set_index(STUDY).loc[exam_ids]
    s = ps.set_index(STUDY).loc[exam_ids]
    rows = []
    for stat in POOL_STATS:
        cs = [c for c in a.columns if c.endswith(f"__{stat}") and c.startswith(FAMILY_PREFIXES)]
        sd = s[cs].std(ddof=0).replace(0, np.nan)
        shift = ((a[cs].mean() - s[cs].mean()) / sd).dropna()
        with np.errstate(invalid="ignore", divide="ignore"):       # características constantes -> NaN
            corr = pd.Series({c: a[c].corr(s[c]) for c in cs}).dropna()
        rows.append({"stat": stat, "n_features": len(cs),
                     "shift_median_sd": shift.median(), "shift_p95_abs_sd": shift.abs().quantile(0.95),
                     "corr_median": corr.median(), "corr_min": corr.min()})
    return pd.DataFrame(rows)


def _ci(y, s, fn, n_boot, seed):
    v, lo, hi = bootstrap_ci(y, s, n_boot=n_boot, seed=seed, fn=fn)
    return v, [lo, hi]


def evaluate(y, s, thr, n_boot, seed) -> dict:
    m = metrics_at(y, s, thr)
    m["auc_roc"], m["auc_roc_ci"] = _ci(y, s, roc_auc_score, n_boot, seed)
    m["auc_pr"], m["auc_pr_ci"] = _ci(y, s, average_precision_score, n_boot, seed)
    return m


def _json(o):
    if isinstance(o, dict):
        return {k: _json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None     # limiar infinito (só negativo) vira null
    return o


def save_run(out: Path, ex_val, ex_test, metrics: dict):
    out.mkdir(parents=True, exist_ok=True)
    ex_val.to_csv(out / "exam_val.csv", index=False)
    ex_test.to_csv(out / "exam_test.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(_json(metrics), indent=2, ensure_ascii=False))


def run_model(tag, X, exams, cfg, seed, n_boot, out: Path):
    """Treina em `train`, escolhe o limiar na `val`, mede no `test` (uma única vez)."""
    sp = exams["split"].values
    tr, va, te = sp == "train", sp == "val", sp == "test"
    y = exams["pe"].values
    t0 = time.time()
    est, thr_tp1, params = fit_tuned("logreg", X[tr], y[tr], exams[STUDY].values[tr], seed, cfg["cv"],
                                     "class_weight", search_jobs=cfg["cv"]["n_jobs"])
    s_val, s_test = scores_of(est, X[va]), scores_of(est, X[te])
    thr = youden(y[va], s_val)
    m = {"model": f"all+logreg ({tag})", "threshold_val_youden": thr, "threshold_tp1_protocol": thr_tp1,
         "best_params": {k: str(v) for k, v in params.items()},
         "n_exams": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
         "n_features": int(X.shape[1]), "fit_seconds": time.time() - t0,
         "val": evaluate(y[va], s_val, thr, n_boot, seed),
         "test": evaluate(y[te], s_test, thr, n_boot, seed),
         "test_at_tp1_threshold": metrics_at(y[te], s_test, thr_tp1)}
    save_run(out, exams.loc[va, [STUDY]].assign(score=s_val, pe=y[va]),
             exams.loc[te, [STUDY]].assign(score=s_test, pe=y[te]), m)
    log(f"{tag}: AUC val={m['val']['auc_roc']:.3f} | teste={m['test']['auc_roc']:.3f} "
        f"[{m['test']['auc_roc_ci'][0]:.3f}, {m['test']['auc_roc_ci'][1]:.3f}] | {m['fit_seconds']:.0f}s")
    return m


def run_trivial(exams, n_boot, seed, out: Path):
    sp = exams["split"].values
    tr, va, te = sp == "train", sp == "val", sp == "test"
    y = exams["pe"].values
    dummy = DummyClassifier(strategy="prior").fit(np.zeros((tr.sum(), 1)), y[tr])
    s_val = dummy.predict_proba(np.zeros((va.sum(), 1)))[:, 1]
    s_test = dummy.predict_proba(np.zeros((te.sum(), 1)))[:, 1]
    thr = youden(y[va], s_val)                  # constante: o limiar cai em +inf (sempre negativo)
    m = {"model": 'baseline trivial (DummyClassifier(strategy="prior"))', "prevalence_train": float(y[tr].mean()),
         "threshold_val_youden": thr, "n_exams": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
         "val": evaluate(y[va], s_val, thr, n_boot, seed), "test": evaluate(y[te], s_test, thr, n_boot, seed)}
    save_run(out, exams.loc[va, [STUDY]].assign(score=s_val, pe=y[va]),
             exams.loc[te, [STUDY]].assign(score=s_test, pe=y[te]), m)
    log(f"trivial: AUC teste={m['test']['auc_roc']:.3f} (prevalência do treino {m['prevalence_train']:.3f})")
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--inputs", default=None, help="raiz com os datasets (padrão: PE_TP2_INPUTS ou tp2.inputs)")
    ap.add_argument("--dataset-glob", default="tp2-features-*", help="quais pastas de --inputs ler")
    ap.add_argument("--expect-datasets", type=int, default=None,
                    help="falha se o número de datasets encontrados for outro (no Kaggle: 10)")
    ap.add_argument("--out", default="tp1_full")
    ap.add_argument("--n-bootstrap", type=int, default=None)
    a = ap.parse_args(argv)

    T0 = time.time()
    cfg = load_config(a.config)
    seed = cfg["seed"]
    n_boot = a.n_bootstrap or cfg["cv"]["n_bootstrap"]
    roots = str(a.inputs or os.environ.get("PE_TP2_INPUTS") or cfg["tp2"]["inputs"]).split(os.pathsep)
    out = Path(a.out)

    split = pd.read_csv(repo_path(cfg["split"]["file"]))[[STUDY, "split", "label3", "pe"]]
    split = split[split["label3"] != "indeterminate"]           # sem verdade binária (regra do TP1)
    log("partição: " + ", ".join(f"{k}={v}" for k, v in split["split"].value_counts().sort_index().items()))

    n_ds = len(find_dataset_dirs(roots, a.dataset_glob))
    log(f"{n_ds} datasets '{a.dataset_glob}' em {roots}")
    if a.expect_datasets is not None and n_ds != a.expect_datasets:
        tree = {r: sorted(q.name for q in Path(r).iterdir())[:30] for r in roots if Path(r).is_dir()}
        raise SystemExit(f"esperava {a.expect_datasets} datasets, achei {n_ds}: "
                         f"{[str(d) for d in find_dataset_dirs(roots, a.dataset_glob)]} | conteúdo de {tree}")
    files = find_slice_files(roots, a.dataset_glob)
    if not files:
        raise SystemExit(f"nenhum slices_*.parquet em {roots} (padrão {a.dataset_glob})")
    log(f"{len(files)} arquivos de características em {len({f.parent for f in files})} pastas")
    pooled_all, pooled_s2, info = pool_all_files(files, set(split[STUDY]))

    exams = split.merge(pooled_all[[STUDY]], on=STUDY, how="left", indicator=True)
    missing = exams[exams["_merge"] == "left_only"]
    if len(missing):
        out.mkdir(parents=True, exist_ok=True)
        missing[[STUDY, "split", "pe"]].to_csv(out / "missing_exams.csv", index=False)
        log(f"ATENÇÃO: {len(missing)} exames da partição sem características: {missing['split'].value_counts().to_dict()}")
    exams = split[split[STUDY].isin(pooled_all[STUDY])].reset_index(drop=True)

    def design(pooled):
        p = pooled.set_index(STUDY).loc[exams[STUDY]]
        cols = family_columns([c for c in p.columns if c != "n_slices_used"], "all")
        return p[cols].values.astype(np.float32), p["n_slices_used"].values

    X_all, n_used = design(pooled_all)
    X_s2, n_used_s2 = design(pooled_s2)
    log(f"exames: {exams['split'].value_counts().sort_index().to_dict()} | características por exame: "
        f"{X_all.shape[1]} | cortes por exame (mediana): {np.median(n_used):.0f} (todos), {np.median(n_used_s2):.0f} (1 a cada 2)")

    chk = pooling_check(pooled_all, pooled_s2, exams.loc[exams["split"] == "train", STUDY])
    out.mkdir(parents=True, exist_ok=True)
    chk.to_csv(out / "pooling_check.csv", index=False)
    log("deslocamento por estatística (desvios padrão):\n" + chk.round(3).to_string(index=False))

    m_all = run_model("todos os cortes", X_all, exams, cfg, seed, n_boot, out)
    m_s2 = run_model("1 corte a cada 2", X_s2, exams, cfg, seed, n_boot, out / "stride2")
    m_tr = run_trivial(exams, n_boot, seed, out / "trivial")

    json.dump(_json({
        "seconds_total": time.time() - T0, "seed": seed, "n_bootstrap": n_boot,
        "n_exams": exams["split"].value_counts().to_dict(),
        "n_exams_missing": int(len(missing)),
        "slices_per_exam_median": {"todos": float(np.median(n_used)), "stride2": float(np.median(n_used_s2))},
        "cv": cfg["cv"], **info,
        "auc_test": {"todos": m_all["test"]["auc_roc"], "stride2": m_s2["test"]["auc_roc"],
                     "trivial": m_tr["test"]["auc_roc"]},
        "python": platform.python_version(), "sklearn": sklearn.__version__, "pandas": pd.__version__,
        "commit": os.environ.get("REPO_COMMIT", ""),
    }), open(out / "run_info.json", "w"), indent=2)
    log(f"pronto em {(time.time() - T0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
