"""Figura da grade de aumentos de dados (TP2): cada transformação isolada, no valor MÁXIMO da
política `strong`, e amostras aleatórias das políticas `main` e `strong`.

Roda em CPU, sem GPU e sem baixar dados: usa os cortes reais de TC que já estão no repositório
(`results/tp2/xai/maps.npz`, chave `images`, 36 cortes 256x256 uint8).

    python scripts/15_aug_grid.py                       # -> results/tp2/fig_aug_grid.png
    python scripts/15_aug_grid.py --rows 0 2 13 --out outra.png

Não altera `src/pe_tp2/augment.py`: as transformações isoladas usam a própria `GpuAugment`, só
com o parâmetro de interesse ligado e com o sorteio trocado por um valor fixo (a subclasse
abaixo só sobrescreve `_u`, que sorteia os intervalos, e `_hit`, que sorteia a probabilidade).
Os cortes viram 3 canais iguais (a entrada real é 2.5D, com 3 cortes vizinhos) e mostra-se o
canal do meio.
"""
from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pe_tp2.augment import POLICIES, GpuAugment, build  # noqa: E402

SEED = 2026
S = POLICIES["strong"]   # os valores máximos vêm daqui, não são repetidos à mão


class _Fixed(GpuAugment):
    """GpuAugment com o sorteio fixado na ponta do intervalo ('hi' ou 'lo') e sempre aplicada.

    Só troca COMO o valor é sorteado; a transformação em si é a de `GpuAugment.forward`.
    """

    def __init__(self, edge="hi", **kw):
        super().__init__(**kw)
        self.edge = edge

    def _u(self, n, lo, hi, x):
        return torch.full((n,), float(hi if self.edge == "hi" else lo), device=x.device)

    def _hit(self, n, p, x):
        return torch.ones(n, dtype=torch.bool, device=x.device)


@contextmanager
def _rand_max():
    """A translação sorteia com torch.rand (não com _u): fixa-se no canto máximo."""
    orig = torch.rand
    torch.rand = lambda *a, **k: torch.ones(*a, **k)
    try:
        yield
    finally:
        torch.rand = orig


# (título, módulo que aplica só aquela transformação, usa o sorteio máximo da translação?)
def isolated():
    d = S["degrees"]
    return [
        (f"Rotação\n+{d}°", _Fixed("hi", degrees=d), False),
        (f"Translação\n{S['translate']:.0%}", _Fixed("hi", translate=S["translate"]), True),
        (f"Escala\n{S['scale'][0]:g}".replace(".", ","), _Fixed("lo", scale=S["scale"]), False),
        (f"Escala\n{S['scale'][1]:g}".replace(".", ","), _Fixed("hi", scale=S["scale"]), False),
        (f"Elástica\n{S['elastic_px']:g} px", _Fixed("hi", elastic_p=1.0, elastic_px=S["elastic_px"]), False),
        (f"Brilho/contr.\n−{S['jitter']:.0%}", _Fixed("lo", jitter_p=1.0, jitter=S["jitter"]), False),
        (f"Brilho/contr.\n+{S['jitter']:.0%}", _Fixed("hi", jitter_p=1.0, jitter=S["jitter"]), False),
        (f"Desfoque\nσ = {S['blur_sigma'][1]:g}", _Fixed("hi", blur_p=1.0, blur_sigma=S["blur_sigma"]), False),
        (f"Ruído\nσ = {S['noise_sigma']:g}".replace(".", ","), _Fixed("hi", noise_p=1.0, noise_sigma=S["noise_sigma"]), False),
    ]


def to_input(img_u8: np.ndarray) -> torch.Tensor:
    """(H, W) uint8 -> (1, 3, H, W) float [0, 1] (3 canais iguais, como uma pilha 2.5D)."""
    x = torch.from_numpy(np.ascontiguousarray(img_u8)).float().div(255)
    return x[None, None].repeat(1, 3, 1, 1)


def middle(x: torch.Tensor) -> np.ndarray:
    return x[0, 1].cpu().numpy()


def make_figure(images: np.ndarray, rows: list[int], out: Path, n_samples: int = 2, dpi: int = 200):
    torch.manual_seed(SEED)
    base = torch.cat([to_input(images[i]) for i in rows])            # (R, 3, H, W)
    cols = [("Original", base)]
    for title, mod, fix_rand in isolated():
        if fix_rand:
            with _rand_max():
                cols.append((title, mod(base)))
        else:
            cols.append((title, mod(base)))
    for name, pol in (("principal", "main"), ("strong", "strong")):
        aug = build(pol)
        for k in range(n_samples):
            cols.append((f"Pol. {name}\n#{k + 1}", aug(base)))

    nr, nc = len(rows), len(cols)
    cell = 7.16 / nc                                                  # largura de página IEEE (2 colunas)
    fig, axes = plt.subplots(nr, nc, figsize=(cell * nc, cell * nr + 0.38), squeeze=False)
    for j, (title, batch) in enumerate(cols):
        for i in range(nr):
            ax = axes[i, j]
            ax.imshow(middle(batch[i:i + 1]), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.4)
            if i == 0:
                ax.set_title(title, fontsize=5.0, pad=2, linespacing=1.15)
    # separa visualmente: original | transformações isoladas | main | strong
    fig.subplots_adjust(left=0.003, right=0.997, bottom=0.003, top=1 - 0.38 / (cell * nr + 0.38),
                        wspace=0.04, hspace=0.04)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return cols


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--maps", default=str(ROOT / "results/tp2/xai/maps.npz"))
    ap.add_argument("--out", default=str(ROOT / "results/tp2/fig_aug_grid.png"))
    ap.add_argument("--rows", type=int, nargs="+", default=[0, 2, 13], help="índices em `images`")
    ap.add_argument("--samples", type=int, default=2, help="amostras por política (main e strong)")
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args(argv)
    images = np.load(a.maps)["images"]
    make_figure(images, a.rows, Path(a.out), a.samples, a.dpi)
    print(f"figura: {a.out}")


if __name__ == "__main__":
    main()
