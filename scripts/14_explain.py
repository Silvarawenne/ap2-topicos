"""Explicabilidade do TP2 (Seção 6): mapas, randomização, atalhos e análise de erros.

  python scripts/14_explain.py run --runs cnn=<dir> vit=<dir> congelado=<dir> --out xai
  python scripts/14_explain.py figures --out results/tp2/xai        # só refaz as figuras

`run` precisa dos volumes da extração completa (no Kaggle: os datasets tp2-features-*) e, para o
modelo congelado, dos pesos pré-treinados do timm (internet). Passos, nesta ordem:
  1. seleção dos exemplos (critério fixo em pe_tp2.explain.select_examples) -> selection.csv,
     gravado ANTES de calcular qualquer mapa;
  2. Grad-CAM e oclusão de cada modelo em cada exemplo -> maps.npz, examples.csv (p de cada modelo);
  3. atalhos: fração da atribuição fora do corpo e na moldura -> shortcut.csv;
     concordância entre modelos e entre métodos -> agreement.csv;
  4. randomização em cascata (modelos ajustados, exemplos comuns) -> randomization.csv;
  5. mascaramento fora do corpo numa amostra fixa de cortes -> masking.csv;
  6. figuras (fig_xai_*.png).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pe_baseline.config import data_path, load_config, repo_path  # noqa: E402

NICE = {"cnn": "Melhor CNN", "vit": "Melhor ViT", "congelado": "Congelado"}
METHOD_NICE = {"gradcam": "Grad-CAM", "chefer": "Chefer", "occlusion": "Oclusão"}


def log(*a):
    print(*a, flush=True)


def load_x(sel: pd.DataFrame, offset: int) -> np.ndarray:
    from pe_tp2.data import VolumeCache, stack25d
    cache, xs = VolumeCache(2), []
    for _, r in sel.iterrows():
        vol = cache.get(r["vol_path"], r["StudyInstanceUID"])
        xs.append(stack25d(vol, int(r["vol_idx"]), offset))
    return np.stack(xs)


def to_t(x_u8, dev):
    import torch
    return torch.from_numpy(x_u8).to(dev).float().div_(255)


def predict_p(m, x, batch=64):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out.append(torch.sigmoid(m(x[i:i + batch]).float()).cpu().numpy())
    return np.concatenate(out) if out else np.empty(0)


def maps_for(m, x, method, batch=8):
    """Mapas normalizados por exemplo (máximo |valor| = 1): a escala absoluta não entra em nenhuma
    métrica (frações de massa, Spearman e SSIM são invariantes) e evita subfluxo no float16."""
    from pe_tp2.explain import METHODS
    a = np.concatenate([METHODS[method](m, x[i:i + batch]) for i in range(0, len(x), batch)]).astype(np.float32)
    mx = np.abs(a).reshape(len(a), -1).max(1)
    return a / np.where(mx > 0, mx, 1)[:, None, None]


def masking_sample(idx_test, n_exams, max_slices, seed):
    """Amostra fixa: n_exams exames com TEP e n_exams sem; todos os cortes positivos + negativos
    sorteados até max_slices (metade/metade quando possível)."""
    from pe_tp2.index import STUDY
    rng = np.random.default_rng(seed)
    t = idx_test[idx_test["ok"]]
    ex = t.groupby(STUDY)["pe"].first()
    pe_ids, neg_ids = np.sort(ex[ex == 1].index.to_numpy()), np.sort(ex[ex == 0].index.to_numpy())
    chosen = np.concatenate([rng.choice(pe_ids, min(n_exams, len(pe_ids)), replace=False),
                             rng.choice(neg_ids, min(n_exams, len(neg_ids)), replace=False)])
    s = t[t[STUDY].isin(chosen)]
    pos = s[s["pe_present_on_image"] == 1]
    pos = pos.sample(min(len(pos), max_slices // 2), random_state=seed)
    neg = s[s["pe_present_on_image"] == 0]
    neg = neg.sample(min(len(neg), max_slices - len(pos)), random_state=seed)
    return pd.concat([pos, neg]).sort_values(["vol_path", STUDY, "vol_idx"])


def cmd_run(a):
    import torch
    from pe_tp2 import explain as X
    from pe_tp2.index import SOP, STUDY, find_slice_dirs, load_index
    from sklearn.metrics import roc_auc_score

    t0 = time.time()
    cfg = load_config(a.config)
    t = cfg["tp2"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = dict(r.split("=", 1) for r in a.runs)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inputs = os.environ.get("PE_TP2_INPUTS", t["inputs"])
    idx = load_index(find_slice_dirs(str(inputs).split(os.pathsep)), repo_path(cfg["split"]["file"]),
                     t["exclude_indeterminate"])
    idx_test = idx[idx["split"] == "test"]
    log(f"teste: {idx_test[STUDY].nunique()} exames, {len(idx_test)} cortes | {dev}")

    # 1. seleção (antes de qualquer mapa)
    preds = {k: pd.read_parquet(Path(d) / "slices_test.parquet") for k, d in runs.items()}
    sel = X.select_examples(idx_test, preds, t["topk"], a.n_pos, a.n_neg, a.n_err)
    sel.to_csv(out / "selection.csv", index=False)
    log(f"seleção: {len(sel)} exemplos -> {out / 'selection.csv'}")
    train_csv = data_path(cfg, cfg["data"]["train_csv"])
    if train_csv.exists():                                   # rótulos de exame para a análise de erros
        lab = pd.read_csv(train_csv).groupby(STUDY).first().reset_index()
        cols = ["central_pe", "leftsided_pe", "rightsided_pe", "chronic_pe", "acute_and_chronic_pe",
                "rv_lv_ratio_gte_1", "qa_motion", "qa_contrast", "flow_artifact", "true_filling_defect_not_pe"]
        sel = sel.merge(lab[[STUDY, *[c for c in cols if c in lab]]], on=STUDY, how="left")

    # 2. mapas
    x_u8 = load_x(sel, t["offset"])
    x = to_t(x_u8, dev)
    models = {k: X.load_run(d, dev, pretrained=not a.no_pretrained) for k, d in runs.items()}
    maps = {"images": x_u8[:, 1]}
    for k, m in models.items():
        sel[f"p_{k}"] = predict_p(m, x)
        for meth in X.methods_for(m):
            t1 = time.time()
            maps[f"{k}__{meth}"] = maps_for(m, x, meth).astype(np.float16)
            log(f"{k} {meth}: {time.time() - t1:.0f}s")
    np.savez_compressed(out / "maps.npz", **maps)
    sel.to_csv(out / "examples.csv", index=False)

    # 3. atalhos e concordância
    bodies = np.stack([X.body_mask(im) for im in x_u8[:, 1]])
    rows, agree = [], []
    intern = {k: X.internal(m.family) for k, m in models.items()}   # Grad-CAM (CNN) ou Chefer (ViT)
    for i in range(len(sel)):
        for k, m in models.items():
            for meth in X.methods_for(m):
                a32 = maps[f"{k}__{meth}"][i].astype(np.float32)
                rows.append({"example": i, "group": sel["group"].iloc[i], "model": k, "method": meth,
                             "zero_map": bool(np.abs(a32).max() == 0),
                             **X.mass_fractions(a32, bodies[i])})
            a_, b_ = f"{k}__{intern[k]}", f"{k}__occlusion"
            agree.append({"example": i, "kind": "entre métodos", "a": a_, "b": b_,
                          "spearman": X.spearman(maps[a_][i], maps[b_][i])})
        ks = list(models)
        for u in range(len(ks)):
            for v in range(u + 1, len(ks)):
                for a_, b_ in ((f"{ks[u]}__{intern[ks[u]]}", f"{ks[v]}__{intern[ks[v]]}"),
                               (f"{ks[u]}__occlusion", f"{ks[v]}__occlusion")):
                    agree.append({"example": i, "kind": "entre modelos", "a": a_, "b": b_,
                                  "spearman": X.spearman(maps[a_][i], maps[b_][i])})
    pd.DataFrame(rows).to_csv(out / "shortcut.csv", index=False)
    pd.DataFrame(agree).to_csv(out / "agreement.csv", index=False)

    # 4. randomização em cascata (Adebayo): modelos ajustados, exemplos comuns
    common = np.flatnonzero(sel["group"].str.startswith("comum").to_numpy())[:a.n_random]
    rnd, rmaps = [], {}
    for k, m in models.items():
        if k not in a.random_models:
            continue
        xc = x[common]
        for meth in (X.internal(m.family), "occlusion"):
            ref = maps[f"{k}__{meth}"][common].astype(np.float32)
            for si, (stage, depth) in enumerate(X.cascade_stages(m)):
                r = X.randomized(m, depth, seed=si)
                mp = maps_for(r, xc, meth)
                rmaps[f"{k}__{meth}__{si}"] = mp[:2].astype(np.float16)
                for j, i in enumerate(common):
                    rnd.append({"model": k, "method": meth, "step": si, "stage": stage, "example": int(i),
                                "spearman_abs": X.spearman(np.abs(ref[j]), np.abs(mp[j])),
                                "spearman": X.spearman(ref[j], mp[j]), "ssim": X.ssim(ref[j], mp[j])})
                del r
            log(f"randomização {k} {meth}: ok")
    pd.DataFrame(rnd).to_csv(out / "randomization.csv", index=False)
    np.savez_compressed(out / "randomization_maps.npz", examples=common[:2], **rmaps)

    # 5. mascaramento fora do corpo
    ms = masking_sample(idx_test, a.mask_exams, a.mask_slices, X.SELECT_SEED)
    xm_u8 = load_x(ms, t["offset"])
    y = ms["pe_present_on_image"].to_numpy()
    mrows = []
    for k, m in models.items():
        p0, p1 = [], []
        for i in range(0, len(xm_u8), 64):
            xb = to_t(xm_u8[i:i + 64], dev)
            p0.append(predict_p(m, xb))
            p1.append(predict_p(m, X.mask_outside_body(xb)))
        p0, p1 = np.concatenate(p0), np.concatenate(p1)
        ok2 = len(np.unique(y)) == 2
        mrows.append({"model": k, "n_slices": len(y), "n_pos": int(y.sum()),
                      "auc": roc_auc_score(y, p0) if ok2 else np.nan,
                      "auc_masked": roc_auc_score(y, p1) if ok2 else np.nan,
                      "mean_abs_dp": float(np.abs(p1 - p0).mean()),
                      "frac_label_flip_05": float(((p0 > 0.5) != (p1 > 0.5)).mean())})
    pd.DataFrame(mrows).to_csv(out / "masking.csv", index=False)

    rep = {"runs": runs, "n_examples": len(sel), "device": str(dev), "minutes": (time.time() - t0) / 60,
           "selection_seed": X.SELECT_SEED, "occlusion": [X.OCC_PATCH, X.OCC_STRIDE]}
    (out / "xai_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    figures(out)
    log(f"TEMPO: {(time.time() - t0) / 60:.1f} min")


# ----------------------------------------------------------------- figuras
def _overlay(ax, img, m, signed=False):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    m = m.astype(np.float32)
    if signed:
        v = np.abs(m).max() or 1
        ax.imshow(m, cmap="RdBu_r", vmin=-v, vmax=v, alpha=0.5)
    else:
        v = m.max() or 1
        ax.imshow(np.ma.masked_less(m / v, 0.15), cmap="jet", vmin=0, vmax=1, alpha=0.5)
    ax.set_xticks([])
    ax.set_yticks([])


def _grid(out, maps, ex, rows, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [k for k in maps.files if "__" in k]
    models = list(dict.fromkeys(k.split("__")[0] for k in keys))
    cols = [(None, None)] + [(m, meth) for m in models
                             for meth in ("chefer" if f"{m}__chefer" in keys else "gradcam", "occlusion")]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(1.6 * len(cols), 1.7 * len(rows)), squeeze=False)
    for r, i in enumerate(rows):
        e = ex.iloc[i]
        for c, (m, meth) in enumerate(cols):
            ax = axes[r, c]
            img = maps["images"][i]
            if m is None:
                ax.imshow(img, cmap="gray", vmin=0, vmax=255)
                ax.set_xticks([])
                ax.set_yticks([])
                lab = {"comum_tep": "TEP", "comum_sem_tep": "sem TEP", "falso_negativo": "FN",
                       "falso_positivo": "FP"}[e["group"]]
                src = f" ({NICE.get(e['source'], e['source'])})" if e["source"] else ""
                ax.set_ylabel(f"#{i} {lab}{src}", fontsize=6)
            else:
                _overlay(ax, img, maps[f"{m}__{meth}"][i], signed=meth == "occlusion")
                ax.text(0.03, 0.97, f"p={e[f'p_{m}']:.2f}", transform=ax.transAxes, fontsize=6, va="top",
                        color="white", bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.6))
            if r == 0:
                ax.set_title("corte" if m is None else f"{NICE.get(m, m)}\n{METHOD_NICE[meth]}", fontsize=6)
    fig.suptitle(title, fontsize=8)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def figures(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out)
    ex = pd.read_csv(out / "examples.csv", keep_default_na=False)
    maps = np.load(out / "maps.npz")
    g = ex["group"].to_numpy()
    rows = list(np.flatnonzero(g == "comum_tep")[:4]) + list(np.flatnonzero(g == "comum_sem_tep")[:2])
    _grid(out, maps, ex, rows, out / "fig_xai_comum.png",
          "Exemplos comuns (sorteio fixo): Grad-CAM/Chefer (calor) e oclusão (vermelho = queda do logit)")
    err = [i for src in ("vit", "cnn") for grp in ("falso_negativo", "falso_positivo")
           for i in np.flatnonzero((g == grp) & (ex["source"].to_numpy() == src))[:2]]
    if err:
        _grid(out, maps, ex, err, out / "fig_xai_erros.png", "Erros de cada modelo (maior confiança no erro)")
    # figura do artigo (regra fixa, sem escolher por aparência): 2 primeiros exemplos comuns com TEP,
    # 1o falso negativo e 1o falso positivo do melhor ViT
    src = ex["source"].to_numpy()
    art = list(np.flatnonzero(g == "comum_tep")[:2])
    art += [i for grp in ("falso_negativo", "falso_positivo") for i in np.flatnonzero((g == grp) & (src == "vit"))[:1]]
    if len(art) == 4:
        _grid(out, maps, ex, art, out / "fig_xai_artigo.png", "")
    f = out / "randomization.csv"
    if f.exists() and f.stat().st_size > 5:
        r = pd.read_csv(f)
        models = list(dict.fromkeys(r["model"]))
        fig, axes = plt.subplots(1, len(models), figsize=(3.5 * len(models), 3.3), sharey=True, squeeze=False)
        for ax, m in zip(axes[0], models):
            dm = r[r["model"] == m]
            for meth, color in (("gradcam", "C0"), ("chefer", "C2"), ("occlusion", "C3")):
                if not (dm["method"] == meth).any():
                    continue
                for metric, ls in (("spearman_abs", "-"), ("ssim", "--")):
                    # mapa randomizado constante (Grad-CAM todo zero) não tem ordenação: similaridade 0
                    d = dm[dm["method"] == meth].assign(**{metric: lambda x: x[metric].fillna(0.0)})
                    s = d.groupby("step")[metric].agg(["mean", "std"])
                    ax.errorbar(s.index, s["mean"], yerr=s["std"], marker="o", ms=3, capsize=2, color=color,
                                ls=ls, label=f"{METHOD_NICE[meth]} · {'Spearman |mapa|' if ls == '-' else 'SSIM'}")
            st = dm.drop_duplicates("step").set_index("step")["stage"]
            ax.set_xticks(st.index)
            ax.set_xticklabels(st.values, rotation=35, ha="right", fontsize=6)
            ax.set_title(NICE.get(m, m), fontsize=8)
            ax.axhline(0, color="gray", lw=0.5)
            ax.set_xlabel("randomizado até (cascata, do topo)", fontsize=7)
        axes[0, 0].set_ylabel("similaridade com o mapa original", fontsize=7)
        for ax in axes[0]:
            ax.legend(fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=2, frameon=False)
        fig.tight_layout()
        fig.savefig(out / "fig_xai_randomizacao.png", dpi=200)
        plt.close(fig)
    print("figuras em", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "figures"])
    ap.add_argument("--runs", nargs="+", default=[], help="nome=pasta (cnn=..., vit=..., congelado=...)")
    ap.add_argument("--out", default="xai")
    ap.add_argument("--config", default=None)
    ap.add_argument("--n-pos", type=int, default=12)
    ap.add_argument("--n-neg", type=int, default=6)
    ap.add_argument("--n-err", type=int, default=3)
    ap.add_argument("--n-random", type=int, default=18, help="exemplos comuns no teste de randomização")
    ap.add_argument("--random-models", nargs="+", default=["cnn", "vit"])
    ap.add_argument("--mask-exams", type=int, default=100)
    ap.add_argument("--mask-slices", type=int, default=4000)
    ap.add_argument("--no-pretrained", action="store_true", help="só testes: congelado sem pesos do timm")
    a = ap.parse_args()
    if a.cmd == "run":
        if not a.runs:
            raise SystemExit("--runs nome=pasta ...")
        cmd_run(a)
    else:
        figures(a.out)


if __name__ == "__main__":
    main()
