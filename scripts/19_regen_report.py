"""Confere a regeneração a partir dos pesos contra o que foi gravado no treino e o que está em results/tp2/.

  python scripts/19_regen_report.py --regen regen/results/tp2 --ref results/tp2 --runs-dir regen/runs

Duas conferências, ambas válidas também quando só um subconjunto dos pesos foi regenerado:
 1. por execução (`--runs-dir`): `regeneration_check.json` de cada pasta, que compara o escore de exame
    regenerado com o `exam_test.csv` gravado no treino (diferença máxima e correlação);
 2. por tabela (`--regen` x `--ref`): AUC de cada execução (runs.csv, chave config+semente) e, só para as
    configurações com o mesmo número de sementes nos dois lados, AUC média (summary.csv) e do conjunto de
    sementes (ensemble.csv). Não se aplica se os exames foram limitados (`--skip-auc`).

Os pesos foram salvos em meia precisão, então espera-se uma diferença muito pequena, mas não zero.
Sai com código 1 se algo passar da tolerância ou se nada tiver sido comparado.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def check_runs(runs_dir: Path, tol_score: float) -> tuple[list[str], int, bool]:
    rows = []
    for f in sorted(Path(runs_dir).glob("*/regeneration_check.json")):
        c = json.loads(f.read_text())
        rows.append({"run": f.parent.name, **c})
    lines = ["## Predições regeneradas × gravadas no treino (escore de exame, teste)"]
    if not rows:
        return lines + ["- nenhum `regeneration_check.json`: não comparado.", ""], 0, True
    d = pd.DataFrame(rows)
    bad = d[d["max_abs_diff"] > tol_score]
    r_min = d["pearson"].min()
    lines += [f"- {len(d)} execuções; diferença máxima do escore {d['max_abs_diff'].max():.5f} "
              f"(tolerância {tol_score}); correlação mínima {r_min:.7f}.",
              f"- fora da tolerância: {', '.join(f'`{r}` ({v:.4f})' for r, v in zip(bad['run'], bad['max_abs_diff'])) or 'nenhuma'}", ""]
    return lines, len(d), bad.empty


def compare_tables(regen: Path, ref: Path, tol: float) -> tuple[list[str], int, bool]:
    lines, compared, ok = [], 0, True

    def load(name, key):
        a, b = Path(regen) / name, Path(ref) / name
        if not a.exists() or not b.exists():
            lines.append(f"- `{name}` ausente em {'regen' if not a.exists() else 'ref'}: não comparado.")
            return None
        return pd.read_csv(a), pd.read_csv(b)

    lines.append("## AUC regenerada × versionada (results/tp2)")
    both = load("runs.csv", None)
    if both is not None:
        ra, rb = (x.set_index(["config", "seed"]) for x in both)
        common = ra.index.intersection(rb.index)
        for col, nome in (("test_auc", "AUC no teste"), ("val_auc", "AUC na validação")):
            d = (ra.loc[common, col] - rb.loc[common, col]).abs().sort_values(ascending=False)
            bad = d[d > tol]
            ok &= bad.empty
            compared += len(common)
            lines.append(f"- por execução, {nome}: {len(common)} execuções; diferença máxima "
                         f"{d.max() if len(d) else float('nan'):.5f} (tolerância {tol}); fora: "
                         f"{', '.join(f'`{c}` s{s} ({v:.4f})' for (c, s), v in bad.items()) or 'nenhuma'}")
    sa, sb = load("summary.csv", None) or (None, None)
    ea, eb = load("ensemble.csv", None) or (None, None)
    if sa is not None:
        sa, sb = sa.set_index("config"), sb.set_index("config")
        full = [c for c in sa.index.intersection(sb.index) if sa.loc[c, "n_seeds"] == sb.loc[c, "n_seeds"]]
        lines.append(f"- configurações com o mesmo nº de sementes nos dois lados: {len(full)}")
        for tab_a, tab_b, col, nome in ((sa, sb, "test_auc_mean", "AUC média"),) + (
                ((ea.set_index("config"), eb.set_index("config"), "ens_test_auc", "AUC do conjunto de sementes"),)
                if ea is not None else ()):
            idx = [c for c in full if c in tab_a.index and c in tab_b.index]
            if not idx:
                continue
            d = (tab_a.loc[idx, col] - tab_b.loc[idx, col]).abs().sort_values(ascending=False)
            bad = d[d > tol]
            ok &= bad.empty
            compared += len(idx)
            lines.append(f"- {nome}: {len(idx)} configurações; diferença máxima {d.max():.5f}; fora: "
                         f"{', '.join(f'`{c}` ({v:.4f})' for c, v in bad.items()) or 'nenhuma'}")
    lines.append("")
    return lines, compared, bool(ok)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--regen", required=True, help="results/tp2 regenerado (saída de 12_aggregate.py)")
    ap.add_argument("--ref", default=str(ROOT / "results/tp2"))
    ap.add_argument("--runs-dir", default=None, help="pasta com as execuções regeneradas (regeneration_check.json)")
    ap.add_argument("--tol", type=float, default=0.005, help="tolerância da AUC")
    ap.add_argument("--tol-score", type=float, default=0.01, help="tolerância do escore de exame")
    ap.add_argument("--skip-auc", action="store_true", help="exames limitados: não compara AUC com o versionado")
    ap.add_argument("--out", default=None, help="grava o relatório (markdown)")
    a = ap.parse_args(argv)
    lines, n, ok = ["# Regeneração a partir dos pesos", ""], 0, True
    if a.runs_dir:
        l, k, o = check_runs(Path(a.runs_dir), a.tol_score)
        lines, n, ok = lines + l, n + k, ok and o
    if a.skip_auc:
        lines += ["## AUC regenerada × versionada", "- não comparada: os exames foram limitados (`--skip-auc`).", ""]
    else:
        l, k, o = compare_tables(Path(a.regen), Path(a.ref), a.tol)
        lines, n, ok = lines + l, n + k, ok and o
    if not n:
        lines.append("**Nada foi comparado**: a regeneração não está verificada.")
    md = "\n".join(lines)
    sys.stdout.reconfigure(encoding="utf-8")
    print(md)
    if a.out:
        Path(a.out).write_text(md, encoding="utf-8")
    sys.exit(0 if ok and n else 1)


if __name__ == "__main__":
    main()
