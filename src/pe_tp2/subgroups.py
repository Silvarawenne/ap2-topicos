"""Análise por subgrupo no NOSSO teste (1.424 exames; exame = paciente).

Escore do exame = média das 3 sementes do escore top-k (o mesmo de aggregate.exam_scores).
Limiar = Youden no escore médio da VALIDAÇÃO (nunca no teste).

Dois tipos de subgrupo:
* "positivos": recortes dos exames COM TEP (central, lateralidade, crônico x agudo, VD/VE).
  Métricas: sensibilidade no limiar e AUC dos positivos do subgrupo contra TODOS os negativos.
* "estrato": recortes de todos os exames (qualidade, artefato, falha de enchimento não-TEP,
  fabricante, espessura de corte, kVp). O fabricante só entra se o cabeçalho DICOM o tiver: nos
  dados da competição ele foi apagado na anonimização. Métricas: AUC dentro do estrato, sensibilidade e
  especificidade no limiar.

Comparações planejadas (A x B): bootstrap por exame sobre o teste inteiro (mesma reamostragem
para A e B, que compartilham os negativos no caso "positivos"); p bilateral e Holm dentro da
família. Os subgrupos são exploratórios: vários têm n pequeno e o IC é o que deve ser lido.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import beta

from .aggregate import holm, label_of
from .stats import youden

STUDY = "StudyInstanceUID"
MIN_CLASS = 5            # AUC só com >= 5 exames de cada classe


def _auc(y, s):
    """AUC por postos (Mann-Whitney), rápida o bastante para o bootstrap."""
    y = np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(s).rank().to_numpy()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def clopper_pearson(k, n, alpha=0.05):
    if n == 0:
        return np.nan, np.nan
    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def define(lab: pd.DataFrame) -> list[tuple[str, str, pd.Series]]:
    """(nome, tipo, máscara booleana indexada por exame)."""
    pos = lab["pe"] == 1
    chronic = (lab["chronic_pe"] == 1) | (lab["acute_and_chronic_pe"] == 1)
    out = [
        ("central", "positivos", pos & (lab["central_pe"] == 1)),
        ("não central", "positivos", pos & (lab["central_pe"] == 0)),
        ("só esquerdo", "positivos", pos & (lab["leftsided_pe"] == 1) & (lab["rightsided_pe"] == 0)),
        ("só direito", "positivos", pos & (lab["rightsided_pe"] == 1) & (lab["leftsided_pe"] == 0)),
        ("bilateral", "positivos", pos & (lab["leftsided_pe"] == 1) & (lab["rightsided_pe"] == 1)),
        ("agudo", "positivos", pos & ~chronic),
        ("crônico ou agudo+crônico", "positivos", pos & chronic),
        ("VD/VE ≥ 1", "positivos", pos & (lab["rv_lv_ratio_gte_1"] == 1)),
        ("VD/VE < 1", "positivos", pos & (lab["rv_lv_ratio_lt_1"] == 1)),
    ]
    for c, nome in (("qa_motion", "movimento"), ("qa_contrast", "contraste ruim"),
                    ("flow_artifact", "artefato de fluxo"),
                    ("true_filling_defect_not_pe", "falha de enchimento não-TEP")):
        if (lab[c] == 1).any():         # qa_motion/qa_contrast só ocorrem em exames indeterminados
            out += [(f"{nome}: sim", "estrato", lab[c] == 1), (f"{nome}: não", "estrato", lab[c] == 0)]
    if "manufacturer" in lab:
        man = lab["manufacturer"].fillna("").str.upper()
        for v, n in man.value_counts().items():
            if n >= 30 and v:
                short = {"GE MEDICAL SYSTEMS": "GE", "SIEMENS": "Siemens", "TOSHIBA": "Toshiba",
                         "PHILIPS": "Philips", "CANON MEDICAL SYSTEMS": "Canon"}.get(v, v.title())
                out.append((f"fabricante: {short}", "estrato", man == v))
    if "slice_thickness" in lab:
        t = lab["slice_thickness"]
        out += [("espessura ≤ 1,25 mm", "estrato", t <= 1.25), ("espessura > 1,25 mm", "estrato", t > 1.25)]
    if "kvp" in lab:
        k = lab["kvp"]
        out += [("kVp < 120", "estrato", k < 120), ("kVp ≥ 120", "estrato", k >= 120)]
    return out


def comparisons(names: list[str]) -> list[tuple[str, str]]:
    want = [("central", "não central"), ("crônico ou agudo+crônico", "agudo"), ("VD/VE ≥ 1", "VD/VE < 1"),
            ("só esquerdo", "só direito"), ("movimento: sim", "movimento: não"),
            ("contraste ruim: sim", "contraste ruim: não"), ("artefato de fluxo: sim", "artefato de fluxo: não"),
            ("espessura ≤ 1,25 mm", "espessura > 1,25 mm"), ("kVp < 120", "kVp ≥ 120")]
    man = [n for n in names if n.startswith("fabricante: ")]
    want += [(a, b) for i, a in enumerate(man) for b in man[i + 1:]]
    return [(a, b) for a, b in want if a in names and b in names]


def _metric(kind, y, s, m, thr):
    """AUC do subgrupo (ver docstring do módulo)."""
    if kind == "positivos":
        sel = m | (y == 0)
        return _auc(y[sel], s[sel])
    return _auc(y[m], s[m])


def analyze(test: pd.DataFrame, thr: float, n_boot: int = 2000, seed: int = 0):
    """test: índice = exame; colunas pe, score e os rótulos. -> (tabela por subgrupo, comparações)."""
    y, s = test["pe"].to_numpy(), test["score"].to_numpy()
    pred = s >= thr
    groups = define(test)
    masks = {n: m.to_numpy() for n, _, m in groups}
    kinds = {n: k for n, k, _ in groups}
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]

    def boot(name):
        m, k = masks[name], kinds[name]
        return np.array([_metric(k, y[i], s[i], m[i], thr) for i in idx])

    rows, cache = [], {}
    for name, kind, _ in groups:
        m = masks[name]
        if not m.any():                 # p.ex. qa_motion/qa_contrast: só em exames indeterminados
            continue
        npos, nneg = int((m & (y == 1)).sum()), int((m & (y == 0)).sum())
        r = {"subgroup": name, "kind": kind, "n": int(m.sum()), "n_pos": npos, "n_neg": nneg}
        ok = npos >= MIN_CLASS and (nneg >= MIN_CLASS or kind == "positivos")
        if ok:
            b = cache[name] = boot(name)
            r["auc"] = _metric(kind, y, s, m, thr)
            r["auc_ci_lo"], r["auc_ci_hi"] = np.nanpercentile(b, [2.5, 97.5])
        if npos:
            k = int((pred & m & (y == 1)).sum())
            r["sens"] = k / npos
            r["sens_ci_lo"], r["sens_ci_hi"] = clopper_pearson(k, npos)
        if nneg:
            k = int((~pred & m & (y == 0)).sum())
            r["spec"] = k / nneg
            r["spec_ci_lo"], r["spec_ci_hi"] = clopper_pearson(k, nneg)
        rows.append(r)
    tab = pd.DataFrame(rows)

    crow = []
    for a, b in comparisons(list(masks)):
        if a not in cache or b not in cache:
            continue
        d = cache[a] - cache[b]
        d = d[~np.isnan(d)]
        obs = tab.set_index("subgroup").loc[a, "auc"] - tab.set_index("subgroup").loc[b, "auc"]
        crow.append({"A": a, "B": b, "auc_A": tab.set_index("subgroup").loc[a, "auc"],
                     "auc_B": tab.set_index("subgroup").loc[b, "auc"], "diff": obs,
                     "diff_ci_lo": np.percentile(d, 2.5), "diff_ci_hi": np.percentile(d, 97.5),
                     "p_bootstrap": min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))})
    comp = pd.DataFrame(crow)
    if len(comp):
        comp["p_holm"] = holm(comp["p_bootstrap"])
    return tab, comp


def threshold_from_val(val: pd.DataFrame) -> float:
    return youden(val["pe"], val["score"])


def run(scores_test: dict, scores_val: dict, labels: pd.DataFrame, configs: dict, n_boot: int, seed: int = 0):
    """configs: papel -> config. Devolve tabelas empilhadas com colunas role/config/label/threshold."""
    tabs, comps = [], []
    lab = labels.set_index(STUDY)
    for role, cfg in configs.items():
        thr = threshold_from_val(scores_val[cfg])
        t = scores_test[cfg][["pe", "score"]].join(lab.drop(columns=["pe"], errors="ignore"), how="left")
        miss = t["central_pe"].isna().sum()
        if miss:
            raise ValueError(f"{miss} exames de teste sem rótulo em exam_labels.csv")
        tab, comp = analyze(t, thr, n_boot, seed)
        for df in (tab, comp):
            df.insert(0, "threshold", thr)
            df.insert(0, "label", label_of(cfg))
            df.insert(0, "config", cfg)
            df.insert(0, "role", role)
        tabs.append(tab)
        comps.append(comp)
    return pd.concat(tabs, ignore_index=True), pd.concat(comps, ignore_index=True)
