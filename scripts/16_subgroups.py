"""Análise por subgrupo do TP2 (sem GPU), a partir das saídas baixadas das sessões.

  python scripts/16_subgroups.py --roots kaggle_outputs --labels kaggle_outputs/rotulos/exam_labels.csv \
      --out results/tp2/subgrupos

`exam_labels.csv` vem do notebook notebooks/kaggle_tp2_07_rotulos.ipynb (rótulos de exame do
train.csv + cabeçalho DICOM) e NÃO vai para o repositório. Saídas: subgroups.csv,
subgroup_comparisons.csv, subgroups.md e fig_subgroups.png.

Modelos (escolhidos pela AUC média de VALIDAÇÃO, como em 12_aggregate.py): melhor ViT ajustado,
melhor CNN ajustada e melhor modelo congelado; escore = média das 3 sementes.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pe_baseline.config import load_config, repo_path  # noqa: E402
from pe_tp2 import aggregate as A  # noqa: E402
from pe_tp2 import subgroups as SG  # noqa: E402


def pick(summ):
    return {k: v for k, v in {
        "melhor ViT": A.best_by_val(summ, r"^ft_(deit_s|dinov2_s)_"),
        "melhor CNN": A.best_by_val(summ, r"^ft_(resnet50|radimagenet_resnet50)_"),
        "melhor congelado": A.best_by_val(summ, r"^frozen_"),
    }.items() if v}


def figure(tab, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = tab[tab["auc"].notna()]
    names = list(dict.fromkeys(t["subgroup"]))
    roles = list(dict.fromkeys(t["role"]))
    style = {"melhor ViT": ("C0", "o"), "melhor CNN": ("C1", "s"), "melhor congelado": ("C7", "^")}
    fig, ax = plt.subplots(figsize=(6.0, 0.24 * len(names) + 1.0))
    off = np.linspace(-0.22, 0.22, len(roles))
    for o, role in zip(off, roles):
        d = t[t["role"] == role].set_index("subgroup").reindex(names)
        yy = np.arange(len(names)) + o
        c, mk = style.get(role, ("C2", "D"))
        ax.errorbar(d["auc"], yy, xerr=[d["auc"] - d["auc_ci_lo"], d["auc_ci_hi"] - d["auc"]], fmt=mk, ms=3.5,
                    color=c, ecolor=c, elinewidth=1, capsize=0, label=f"{role}: {d['label'].dropna().iloc[0]}")
    first = t.drop_duplicates("subgroup").set_index("subgroup")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([f"{n} (n={first.loc[n, 'n']}, TEP={first.loc[n, 'n_pos']})" for n in names], fontsize=6)
    ax.invert_yaxis()
    ax.axvline(0.5, color="gray", lw=0.5, ls=":")
    for i, n in enumerate(names[1:], 1):
        if first.loc[n, "kind"] != first.loc[names[i - 1], "kind"]:
            ax.axhline(i - 0.5, color="gray", lw=0.5)
    ax.set_xlabel("AUC por exame (IC 95% bootstrap); positivos do subgrupo × todos os negativos, "
                  "ou dentro do estrato", fontsize=6)
    ax.tick_params(axis="x", labelsize=6)
    ax.grid(axis="x", color="0.9", lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.6 / fig.get_figheight()),
              ncol=1, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fmt(v, lo, hi):
    return "—" if pd.isna(v) else f"{v:.3f} [{lo:.3f}, {hi:.3f}]"


def fp(p):
    return "< 0,001" if p < 0.001 else f"{p:.3f}"


def markdown(tab, comp):
    out = []
    for role, d in tab.groupby("role", sort=False):
        out.append(f"### {role}: {d['label'].iloc[0]} (limiar de Youden na validação = {d['threshold'].iloc[0]:.3f})\n")
        out.append("| subgrupo | tipo | n | TEP | AUC [IC 95%] | sensibilidade [IC] | especificidade [IC] |")
        out.append("|---|---|---|---|---|---|---|")
        for _, r in d.iterrows():
            out.append(f"| {r['subgroup']} | {r['kind']} | {r['n']} | {r['n_pos']} | "
                       f"{fmt(r.get('auc'), r.get('auc_ci_lo'), r.get('auc_ci_hi'))} | "
                       f"{fmt(r.get('sens'), r.get('sens_ci_lo'), r.get('sens_ci_hi'))} | "
                       f"{fmt(r.get('spec'), r.get('spec_ci_lo'), r.get('spec_ci_hi'))} |")
        c = comp[comp["role"] == role]
        if len(c):
            out.append("\n| comparação (AUC) | A | B | A − B [IC 95%] | p (bootstrap) | p (Holm) |")
            out.append("|---|---|---|---|---|---|")
            for _, r in c.iterrows():
                out.append(f"| {r['A']} × {r['B']} | {r['auc_A']:.3f} | {r['auc_B']:.3f} | "
                           f"{r['diff']:+.3f} [{r['diff_ci_lo']:+.3f}, {r['diff_ci_hi']:+.3f}] | "
                           f"{fp(r['p_bootstrap'])} | {fp(r['p_holm'])} |")
        out.append("")
    return "\n".join(out)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", default=["kaggle_outputs"])
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default="results/tp2/subgrupos")
    ap.add_argument("--config", default=None)
    ap.add_argument("--n-boot", type=int, default=None)
    args = ap.parse_args()
    t = load_config(args.config)["tp2"]
    n_boot = args.n_boot or t["n_bootstrap"]
    out = repo_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = A.collect([repo_path(r) for r in args.roots])
    summ = A.summary(runs)
    configs = pick(summ)
    runs = runs[runs["config"].isin(configs.values())]
    st, sv = A.exam_scores(runs, "test", t["topk"]), A.exam_scores(runs, "val", t["topk"])
    labels = pd.read_csv(args.labels)
    tab, comp = SG.run(st, sv, labels, configs, n_boot)
    tab.to_csv(out / "subgroups.csv", index=False)
    comp.to_csv(out / "subgroup_comparisons.csv", index=False)
    md = markdown(tab, comp)
    (out / "subgroups.md").write_text(md, encoding="utf-8")
    figure(tab, out / "fig_subgroups.png")
    print(md)


if __name__ == "__main__":
    main()
