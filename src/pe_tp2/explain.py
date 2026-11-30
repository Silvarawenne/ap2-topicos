"""Explicabilidade (Seção 6 do enunciado): mapas de dois métodos de natureza diferente, teste de
randomização de parâmetros, análise de atalhos e seleção de exemplos fixada ANTES de ver mapas.

Métodos
  * Grad-CAM (Selvaraju et al., ICCV 2017): gradiente x ativação numa camada interna. ResNet: saída
    de layer4 (8x8). ViT: tokens de patch na entrada da atenção do último bloco (blocks[-1].norm1,
    18x18 no DINOv2), reorganizados em grade; na SAÍDA do último bloco o logit só depende do token
    CLS e o gradiente nos patches seria zero.
  * Oclusão (Zeiler e Fergus, ECCV 2014): perturbação caixa-preta, sem gradiente. Janela de 32 px,
    passo 16, preenchida com a versão borrada da própria imagem (preencher com zero imitaria ar e
    tiraria a imagem da distribuição). Valor = queda do logit; mapa = média das janelas que cobrem
    cada pixel. Os 3 canais 2.5D são ocluídos no mesmo lugar.
  * Relevância para Transformers (Chefer et al., CVPR 2021), só nos ViTs: gradiente x atenção
    propagado por todos os blocos. Na 1a execução no Kaggle, o Grad-CAM do DINOv2 ajustado saiu
    identicamente zero em 26 dos 36 exemplos (os pesos médios do gradiente ficam negativos e o ReLU
    apaga tudo); ele continua calculado e relatado, mas o método interno do ViT nas comparações e
    figuras é o de Chefer (pe_tp2.explain.internal).
  Alvo de todos: o logit de "TEP no corte".

Teste de randomização (Adebayo et al., NeurIPS 2018), em cascata do topo para a entrada: a cada
etapa, os pesos (tensores com ndim > 1) de mais um estágio são trocados por gaussianas com o desvio
original. Um método fiel ao modelo deve mudar o mapa; similaridade medida por correlação de
Spearman (|mapa|) e SSIM.

Atalhos (DeGrave et al., Nat. Mach. Intell. 2021; Zech et al., PLoS Med. 2018): fração da
atribuição positiva fora do corpo e na moldura da imagem (onde ficam mesa, bordas e textos),
comparadas com a fração de área; e um teste de mascaramento: predição com tudo fora do corpo
zerado (mudança de AUC e |delta p|).

Seleção de exemplos (fixada no código antes de qualquer mapa; semente SELECT_SEED), na NOSSA
partição de teste:
  * comum (independe de modelo): N_POS exames com TEP sorteados, de cada um o corte positivo
    mediano em z; N_NEG exames sem TEP sorteados, de cada um o corte central do volume;
  * erros de cada modelo: os N_ERR exames com TEP de menor escore de exame (top-5) -> corte positivo
    mediano (falso negativo); os N_ERR cortes de maior probabilidade em exames sem TEP, um por
    exame (falso positivo). Todos os modelos são explicados em todos os exemplos.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .index import SOP, STUDY
from .models import Net, n_blocks, stage_of

SELECT_SEED, N_POS, N_NEG, N_ERR = 2026, 12, 6, 3
OCC_PATCH, OCC_STRIDE, BORDER = 32, 16, 0.10


# ----------------------------------------------------------------- modelos
def load_run(run_dir, device="cpu", pretrained: bool = True) -> Net:
    """Ajuste fino (model.pt) ou congelado (head.pt: backbone pré-treinado + sonda linear)."""
    from pathlib import Path
    d = Path(run_dir)
    if (d / "model.pt").exists():
        ck = torch.load(d / "model.pt", map_location="cpu", weights_only=True)
        m = Net(ck["model"], pretrained=False)
        m.load_state_dict(ck["state_dict"])
    else:
        ck = torch.load(d / "head.pt", map_location="cpu", weights_only=True)
        m = Net(ck["model"], pretrained=pretrained)
        with torch.no_grad():
            m.head.weight.copy_(ck["head_w"].float().view(1, -1))
            m.head.bias.copy_(ck["head_b"].float().view(1))
    m = m.float().to(device).eval()
    if m.family == "cnn":
        m.backbone = m.backbone.to(memory_format=torch.contiguous_format)
    return m


def _cam_layer(m: Net):
    return m.backbone.layer4 if m.family == "cnn" else m.backbone.blocks[-1].norm1


def _tokens_to_grid(t: torch.Tensor, m: Net) -> torch.Tensor:
    npre = getattr(m.backbone, "num_prefix_tokens", 1)
    t = t[:, npre:]
    side = int(round(t.shape[1] ** 0.5))
    return t.transpose(1, 2).reshape(t.shape[0], t.shape[2], side, side)


# ----------------------------------------------------------------- métodos
def gradcam(m: Net, x: torch.Tensor) -> np.ndarray:
    """x float [0,1] (B,3,H,W) -> mapas (B,H,W) >= 0."""
    store = {}

    def hook(_, __, out):
        out.retain_grad()
        store["a"] = out

    h = _cam_layer(m).register_forward_hook(hook)
    try:
        x = x.clone().requires_grad_(False)
        with torch.enable_grad():
            logit = m(x)
            m.zero_grad(set_to_none=True)
            logit.sum().backward()
        a, g = store["a"], store["a"].grad
        if m.family == "vit":
            a, g = _tokens_to_grid(a, m), _tokens_to_grid(g, m)
        cam = F.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    finally:
        h.remove()
    return cam[:, 0].detach().cpu().numpy()


def chefer(m: Net, x: torch.Tensor) -> np.ndarray:
    """Relevância para Transformers de Chefer et al. (CVPR 2021, regra gradiente x atenção):
    R = I; a cada bloco R <- R + mean_cabeças(relu(dA ⊙ A)) @ R; mapa = linha do CLS nos patches.
    Só ViT (na CNN devolve o Grad-CAM)."""
    if m.family != "vit":
        return gradcam(m, x)
    store, hooks, saved = [], [], []
    for b in m.backbone.blocks:
        saved.append(b.attn.fused_attn)
        b.attn.fused_attn = False                       # para expor a matriz de atenção

        def hook(_, __, out):
            out.retain_grad()
            store.append(out)
        hooks.append(b.attn.attn_drop.register_forward_hook(hook))
    try:
        with torch.enable_grad():
            logit = m(x)
            m.zero_grad(set_to_none=True)
            logit.sum().backward()
        n = store[0].shape[-1]
        R = torch.eye(n, device=x.device).expand(x.shape[0], n, n).clone()
        for A in store:
            cam = (A.grad * A).clamp(min=0).mean(1)
            R = R + torch.bmm(cam, R)
        npre = getattr(m.backbone, "num_prefix_tokens", 1)
        rel = R[:, 0, npre:]
        side = int(round(rel.shape[1] ** 0.5))
        rel = rel.reshape(-1, 1, side, side)
        rel = F.interpolate(rel, size=x.shape[-2:], mode="bilinear", align_corners=False)
    finally:
        for h in hooks:
            h.remove()
        for b, f in zip(m.backbone.blocks, saved):
            b.attn.fused_attn = f
    return rel[:, 0].detach().cpu().numpy()


@torch.no_grad()
def occlusion(m: Net, x: torch.Tensor, patch: int = OCC_PATCH, stride: int = OCC_STRIDE,
              batch: int = 128) -> np.ndarray:
    """Queda do logit ao trocar cada janela pela imagem borrada; (B,H,W), com sinal."""
    out = []
    H, W = x.shape[-2:]
    ys = list(range(0, H - patch + 1, stride))
    xs = list(range(0, W - patch + 1, stride))
    for xi in x:
        xi = xi[None]
        blur = F.avg_pool2d(F.pad(xi, (15, 15, 15, 15), mode="replicate"), 31, stride=1)
        base = m(xi).float()
        drops, boxes = [], []
        cand = []
        for y0 in ys:
            for x0 in xs:
                c = xi.clone()
                c[..., y0:y0 + patch, x0:x0 + patch] = blur[..., y0:y0 + patch, x0:x0 + patch]
                cand.append(c)
                boxes.append((y0, x0))
                if len(cand) == batch:
                    drops.append(base - m(torch.cat(cand)).float())
                    cand = []
        if cand:
            drops.append(base - m(torch.cat(cand)).float())
        d = torch.cat(drops).cpu().numpy()
        acc, cnt = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
        for v, (y0, x0) in zip(d, boxes):
            acc[y0:y0 + patch, x0:x0 + patch] += v
            cnt[y0:y0 + patch, x0:x0 + patch] += 1
        out.append(acc / np.maximum(cnt, 1))
    return np.stack(out)


METHODS = {"gradcam": gradcam, "chefer": chefer, "occlusion": occlusion}


def methods_for(m: Net) -> list[str]:
    """Grad-CAM em todos (no ViT ele costuma zerar: registrado como achado); Chefer só nos ViTs."""
    return ["gradcam", "chefer", "occlusion"] if m.family == "vit" else ["gradcam", "occlusion"]


def internal(m_family: str) -> str:
    """Método interno (gradiente) usado nas comparações e figuras: Grad-CAM na CNN, Chefer no ViT."""
    return "chefer" if m_family == "vit" else "gradcam"


# ----------------------------------------------------------------- randomização (Adebayo)
def cascade_stages(m: Net) -> list[tuple[str, int]]:
    """[(nome, profundidade mínima randomizada)] do topo para a entrada."""
    nb = n_blocks(m)
    if m.family == "cnn":
        return [("cabeça", nb + 1), ("layer4", 4), ("layer3", 3), ("layer2", 2), ("layer1", 1), ("entrada", 0)]
    return [("cabeça", nb + 1), (f"blocos {nb - 2}-{nb}", nb - 2), (f"blocos {nb - 5}-{nb - 3}", nb - 5),
            (f"blocos {nb - 8}-{nb - 6}", nb - 8), (f"blocos 1-{nb - 9}", 1), ("entrada", 0)]


def randomized(m: Net, min_depth: int, seed: int = 0) -> Net:
    r = copy.deepcopy(m)
    g = torch.Generator(device="cpu").manual_seed(seed)
    nb = n_blocks(r)
    with torch.no_grad():
        for name, p in r.named_parameters():
            if p.ndim > 1 and stage_of(r.name, name, nb) >= min_depth:
                sd = float(p.float().std()) or 0.02
                p.copy_((torch.randn(p.shape, generator=g) * sd).to(p.device, p.dtype))
    return r.eval()


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr
    a, b = a.ravel(), b.ravel()
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity
    return float(structural_similarity(_unit(a), _unit(b), data_range=1.0))


def _unit(a):
    a = np.asarray(a, np.float64)
    lo, hi = a.min(), a.max()
    return (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)


# ----------------------------------------------------------------- atalhos
def body_mask(img: np.ndarray, thr: int = 20) -> np.ndarray:
    """Corpo = maior componente acima do limiar (tecidos na janela CTPA), com buracos (pulmões)
    preenchidos. A mesa e o fundo ficam de fora."""
    from scipy import ndimage
    lab, n = ndimage.label(img > thr)
    if n == 0:
        return np.zeros_like(img, bool)
    sizes = ndimage.sum(np.ones_like(img), lab, range(1, n + 1))
    body = lab == (1 + int(np.argmax(sizes)))
    return ndimage.binary_fill_holes(body)


def border_mask(shape, frac: float = BORDER) -> np.ndarray:
    H, W = shape
    b = np.zeros(shape, bool)
    h, w = int(H * frac), int(W * frac)
    b[:h], b[-h:], b[:, :w], b[:, -w:] = True, True, True, True
    return b


def mass_fractions(attr: np.ndarray, body: np.ndarray) -> dict:
    pos = np.clip(attr, 0, None)
    tot = pos.sum()
    brd = border_mask(attr.shape)
    f = (lambda msk: float(pos[msk].sum() / tot)) if tot > 0 else (lambda msk: float("nan"))
    return {"frac_outside_body": f(~body), "area_outside_body": float((~body).mean()),
            "frac_border": f(brd), "area_border": float(brd.mean())}


def mask_outside_body(x: torch.Tensor) -> torch.Tensor:
    """Zera, em cada canal, tudo fora do corpo do corte central."""
    out = x.clone()
    for i in range(len(x)):
        body = body_mask((x[i, 1].cpu().numpy() * 255).astype(np.uint8))
        out[i] *= torch.from_numpy(body).to(x.device, x.dtype)[None]
    return out


# ----------------------------------------------------------------- seleção
def _median_positive(g: pd.DataFrame) -> pd.Series:
    pos = g[g["pe_present_on_image"] == 1].sort_values("vol_idx")
    return pos.iloc[(len(pos) - 1) // 2]


def select_examples(idx_test: pd.DataFrame, preds: dict[str, pd.DataFrame], k: int = 5,
                    n_pos: int = N_POS, n_neg: int = N_NEG, n_err: int = N_ERR) -> pd.DataFrame:
    """idx_test: índice (cortes válidos) da partição de teste; preds: modelo -> cortes (SOP, p).
    Devolve uma linha por exemplo: grupo, modelo de origem (erros), exame, corte, vol_idx."""
    rng = np.random.default_rng(SELECT_SEED)
    t = idx_test[idx_test["ok"]].copy()
    ex = t.groupby(STUDY)["pe"].first()
    rows = []
    pe_ids, neg_ids = np.sort(ex[ex == 1].index.to_numpy()), np.sort(ex[ex == 0].index.to_numpy())
    pos_ex = rng.choice(pe_ids, min(n_pos, len(pe_ids)), replace=False)
    neg_ex = rng.choice(neg_ids, min(n_neg, len(neg_ids)), replace=False)
    for s in pos_ex:
        r = _median_positive(t[t[STUDY] == s])
        rows.append({"group": "comum_tep", "source": "", **r[[STUDY, SOP, "vol_idx"]].to_dict()})
    for s in neg_ex:
        g = t[t[STUDY] == s].sort_values("vol_idx")
        r = g.iloc[(len(g) - 1) // 2]
        rows.append({"group": "comum_sem_tep", "source": "", **r[[STUDY, SOP, "vol_idx"]].to_dict()})
    for name, p in preds.items():
        d = t.merge(p[[SOP, "p"]], on=SOP, how="inner")
        top = (d.sort_values("p", ascending=False).groupby(STUDY).head(k).groupby(STUDY)["p"].mean())
        fn = top[ex.reindex(top.index) == 1].sort_values().index[:n_err]
        for s in fn:
            r = _median_positive(d[d[STUDY] == s])
            rows.append({"group": "falso_negativo", "source": name, **r[[STUDY, SOP, "vol_idx"]].to_dict()})
        neg = d[d["pe"] == 0].sort_values("p", ascending=False).drop_duplicates(STUDY).head(n_err)
        for _, r in neg.iterrows():
            rows.append({"group": "falso_positivo", "source": name, **r[[STUDY, SOP, "vol_idx"]].to_dict()})
    out = pd.DataFrame(rows)
    out = out.merge(t[[SOP, "pe", "pe_present_on_image", "vol_path"]], on=SOP, how="left")
    out.insert(0, "example", range(len(out)))
    return out
