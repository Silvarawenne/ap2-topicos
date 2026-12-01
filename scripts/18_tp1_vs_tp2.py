"""Comparação pareada do baseline clássico do TP1 (retreinado no treino completo) com uma
configuração do TP2, nos mesmos exames de teste (o enunciado pede que todos os modelos sejam
comparados com os baselines do TP1).

  python scripts/18_tp1_vs_tp2.py --runs 'kaggle_outputs/**/ft_dinov2_s_llrd_main_s*' \
      --classical results/tp2/tp1_full/exam_test.csv --out results/tp2/tp1_full/vs_tp2.csv

O escore do TP2 é o do conjunto de sementes (média dos escores de exame, top-5 de cortes), como
em `results/tp2/tables.md`. Teste de DeLong e bootstrap pareado de exames (2.000 reamostragens).
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from pe_tp2.stats import delong, paired_bootstrap  # noqa: E402


def compare(tp2: pd.DataFrame, classical: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """tp2 e classical: DataFrames com índice StudyInstanceUID, colunas `score` e `pe`."""
    common = tp2.index.intersection(classical.index)
    if len(common) != len(tp2) or len(common) != len(classical):
        raise SystemExit(f"os exames não coincidem: TP2={len(tp2)}, clássico={len(classical)}, comuns={len(common)}")
    y = tp2.loc[common, "pe"].values
    if (y != classical.loc[common, "pe"].values).any():
        raise SystemExit("rótulos diferentes entre as duas tabelas")
    a, b = tp2.loc[common, "score"].values, classical.loc[common, "score"].values
    d = delong(y, a, b)
    pb = paired_bootstrap(y, a, b, n_boot=n_boot, seed=seed)
    return {"n_exams": len(common), "auc_tp2": d["auc1"], "auc_classical": d["auc2"], "diff": d["diff"],
            "diff_ci_lo": pb["ci_lo"], "diff_ci_hi": pb["ci_hi"], "delong_z": d["z"], "delong_p": d["p"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", required=True, help="glob das pastas das sementes (cada uma com exam_test.csv)")
    ap.add_argument("--classical", default=str(ROOT / "results/tp2/tp1_full/exam_test.csv"))
    ap.add_argument("--out", default=str(ROOT / "results/tp2/tp1_full/vs_tp2.csv"))
    ap.add_argument("--score-col", default="top5", help="coluna de escore de exame nas execuções do TP2")
    a = ap.parse_args(argv)
    dirs = sorted(d for d in glob.glob(a.runs, recursive=True) if (Path(d) / "exam_test.csv").exists())
    if len(dirs) < 1:
        raise SystemExit(f"nenhuma execução com exam_test.csv em {a.runs}")
    runs = [pd.read_csv(Path(d) / "exam_test.csv").set_index("StudyInstanceUID") for d in dirs]
    tp2 = pd.DataFrame({"score": pd.concat([r[a.score_col] for r in runs], axis=1).mean(axis=1),
                        "pe": runs[0]["pe"]})
    res = compare(tp2, pd.read_csv(a.classical).set_index("StudyInstanceUID"))
    res = {"tp2_runs": ";".join(Path(d).name for d in dirs), **res}
    pd.DataFrame([res]).to_csv(a.out, index=False)
    print(f"{len(dirs)} sementes | AUC TP2 {res['auc_tp2']:.4f} x clássico {res['auc_classical']:.4f} | "
          f"Δ={res['diff']:+.4f} [{res['diff_ci_lo']:+.4f}; {res['diff_ci_hi']:+.4f}] | DeLong z={res['delong_z']:.2f}, "
          f"p={res['delong_p']:.2e} -> {a.out}")


if __name__ == "__main__":
    main()
