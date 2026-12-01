"""Compara as tabelas regeneradas a partir dos pesos com as versionadas em results/tp2/.

  python scripts/19_regen_report.py --regen /kaggle/working/regen/results/tp2 --ref results/tp2

Para cada configuração presente nos dois lados: diferença da AUC média no teste (summary.csv) e
da AUC do conjunto de sementes (ensemble.csv). Os pesos foram salvos em meia precisão, então
espera-se uma diferença muito pequena, mas não exatamente zero; acima de `--tol` (AUC) o script
sai com código 1 e lista as configurações. Configurações que só existem de um lado (por exemplo,
quando se regenerou só um subconjunto dos pesos) são listadas, não tratadas como erro.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

CHECKS = (("summary.csv", "test_auc_mean", "AUC média no teste (3 sementes)"),
          ("ensemble.csv", "ens_test_auc", "AUC do conjunto de sementes"))


def compare_tables(regen: Path, ref: Path, tol: float) -> tuple[str, bool]:
    lines, ok, compared = ["# Regeneração a partir dos pesos × resultados versionados", ""], True, 0
    for fname, col, title in CHECKS:
        a, b = Path(regen) / fname, Path(ref) / fname
        if not a.exists() or not b.exists():
            lines += [f"## {title}", f"- `{fname}` ausente em {'regen' if not a.exists() else 'ref'}: não comparado.", ""]
            continue
        ra, rb = pd.read_csv(a).set_index("config")[col], pd.read_csv(b).set_index("config")[col]
        common = ra.index.intersection(rb.index)
        only_ref = sorted(set(rb.index) - set(ra.index))
        d = (ra.loc[common] - rb.loc[common]).abs().sort_values(ascending=False)
        bad = d[d > tol]
        ok &= bad.empty and len(common) > 0
        compared += len(common)
        lines += [f"## {title}", f"- {len(common)} configurações comparadas; diferença máxima {d.max():.5f}"
                  f" (tolerância {tol}); média {d.mean():.5f}." if len(common) else "- nenhuma configuração em comum.",
                  f"- fora da tolerância: {', '.join(f'`{k}` ({v:.4f})' for k, v in bad.items()) or 'nenhuma'}"]
        if only_ref:
            lines.append(f"- só nos resultados versionados (não regeneradas): {len(only_ref)}")
        lines.append("")
    if not compared:
        lines.append("**Nada foi comparado**: sem arquivos em comum, a regeneração não está verificada.")
    return "\n".join(lines), bool(ok and compared)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--regen", required=True)
    ap.add_argument("--ref", default=str(ROOT / "results/tp2"))
    ap.add_argument("--tol", type=float, default=0.005)
    ap.add_argument("--out", default=None, help="grava o relatório (markdown)")
    a = ap.parse_args(argv)
    md, ok = compare_tables(Path(a.regen), Path(a.ref), a.tol)
    sys.stdout.reconfigure(encoding="utf-8")
    print(md)
    if a.out:
        Path(a.out).write_text(md, encoding="utf-8")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
