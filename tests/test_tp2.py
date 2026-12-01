"""Testes do TP2 com dados sintéticos (sem internet: pesos aleatórios só aqui).  pytest -q"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from pe_baseline.config import load_config  # noqa: E402
from pe_baseline.data import exam_table  # noqa: E402
from pe_baseline.extract import run_extraction  # noqa: E402
from synthetic import generate  # noqa: E402


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Sintético -> extração completa com volumes -> partição -> config temporário."""
    root = tmp_path_factory.mktemp("tp2")
    data = generate(root / "data", n_exams=24, n_slices=6, size=96, seed=3, indet=2)
    train = pd.read_csv(data / "train.csv").assign(source="train")
    cfg = load_config()
    cfg["data"]["root"] = str(data)
    studies = sorted(train["StudyInstanceUID"].unique())
    # 3 exames fazem o papel do "teste oficial" (sem rótulo)
    off = studies[-3:]
    table = train.copy()
    table.loc[table["StudyInstanceUID"].isin(off), "source"] = "test"
    cfg["full"]["test_dir"] = "train"
    run_extraction(cfg, table, studies, root / "inputs" / "shard0" / "slices", chunk_size=8,
                   n_jobs=1, verbose=False, stride=1, save_volumes=True)
    exams = exam_table(train[~train["StudyInstanceUID"].isin(off)])
    # partição determinística (os UIDs sintéticos são aleatórios): rodízio dentro de cada classe,
    # garantindo positivos e negativos em train/val/test
    split = exams[["StudyInstanceUID", "label3", "pe", "n_slices"]].copy()
    split["split"] = split.groupby("label3").cumcount().map(lambda i: ["train", "val", "train", "test"][i % 4])
    split.to_csv(root / "split.csv", index=False)
    cfg["split"]["file"] = str(root / "split.csv")
    cfg["tp2"].update(inputs=str(root / "inputs"), out_dir=str(root / "runs"), epochs=2,
                      batch_size=4, eval_batch_size=8, num_workers=0, neg_ratio=1, n_bootstrap=50)
    cfg["tp2"]["probe"].update(epochs=2, batch_size=16, weight_decays=[1e-3])
    (root / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    return root, cfg


def test_index_and_counts(world):
    from pe_tp2.index import counts, find_slice_dirs, load_index
    root, cfg = world
    dirs = find_slice_dirs([root / "inputs"])
    assert len(dirs) == 1
    idx = load_index(dirs, root / "split.csv")
    assert set(idx["split"]) == {"train", "val", "test", "official_test"}
    assert (idx.loc[idx["split"] == "official_test", "pe"] == -1).all()
    assert "indeterminate" not in set(idx["label3"])
    # nenhum exame em duas partições
    assert idx.groupby("StudyInstanceUID")["split"].nunique().max() == 1
    c = counts(idx)
    assert c.loc["official_test", "exams"] == 3


def test_epoch_sampling_keeps_all_positives(world):
    from pe_tp2.data import TrainSlices
    from pe_tp2.index import find_slice_dirs, load_index
    root, _ = world
    idx = load_index(find_slice_dirs([root / "inputs"]), root / "split.csv")
    tr = idx[idx["split"] == "train"]
    ds = TrainSlices(tr, neg_ratio=1, seed=0, buffer=4)
    ys = [float(y) for _, y in ds]
    assert sum(ys) == ds.n_pos                                  # todos os positivos
    ds.set_epoch(1)
    p0, p1 = ds.plan(), (ds.set_epoch(0), ds.plan())[1]
    assert [len(a[2]) for a in p0] != [] and p1 is not None
    x, _ = next(iter(ds))
    assert x.shape == (3, 256, 256) and x.dtype == torch.uint8


def test_augment_policies_shape():
    from pe_tp2 import augment
    assert augment.build("none") is None
    x = augment.to_float(torch.randint(0, 256, (6, 3, 64, 64), dtype=torch.uint8))
    assert 0 <= x.min() and x.max() <= 1
    torch.manual_seed(0)
    for pol in ("main", "strong"):
        y = augment.build(pol)(x)
        assert y.shape == x.shape and y.dtype == torch.float32 and 0 <= y.min() and y.max() <= 1
        assert not torch.equal(y, x)
    # sem sorteio (amplitudes zero) o afim é a identidade
    ident = augment.GpuAugment()(x)
    assert torch.allclose(ident, x, atol=1e-5)


def test_param_groups_llrd():
    from pe_tp2.models import Net, param_groups
    m = Net("deit_s", pretrained=False)
    g = param_groups(m, 1e-3, 0.05, llrd=0.5)
    lrs = sorted({round(x["lr"], 12) for x in g})
    assert max(lrs) == pytest.approx(1e-3) and min(lrs) < 1e-6   # entrada << cabeça
    n = sum(p.numel() for x in g for p in x["params"])
    assert n == sum(p.numel() for p in m.parameters())


def test_delong_matches_auc():
    from sklearn.metrics import roc_auc_score
    from pe_tp2.stats import delong, paired_bootstrap
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s1 = y + rng.normal(0, 1, 300)
    s2 = y + rng.normal(0, 3, 300)
    r = delong(y, s1, s2)
    assert r["auc1"] == pytest.approx(roc_auc_score(y, s1))
    assert r["p"] < 0.05 and paired_bootstrap(y, s1, s2, 300)["diff"] > 0
    assert delong(y, s1, s1)["p"] == pytest.approx(1.0)


@pytest.mark.parametrize("cmd", [
    ["finetune", "--model", "resnet50", "--strategy", "lpft", "--seeds", "0", "--max-steps", "2"],
    ["finetune", "--model", "dinov2_s", "--strategy", "llrd", "--aug", "strong", "--seeds", "1", "--max-steps", "2"],
    ["frozen", "--model", "resnet50", "--seeds", "0"],
])
def test_script_end_to_end(world, cmd):
    root, _ = world
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "10_tp2.py"), *cmd, "--config",
                        str(root / "cfg.yaml"), "--no-pretrained"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    runs = sorted((root / "runs").iterdir())
    last = max(runs, key=lambda p: p.stat().st_mtime)
    m = __import__("json").loads((last / "metrics.json").read_text())
    assert "test" in m and 0 <= m["test"]["auc_roc"] <= 1
    ex = pd.read_csv(last / "exam_official_test.csv")
    assert len(ex) == 3 and (ex["pe"] == -1).all()
    assert (last / "slices_official_test.parquet").exists()


def test_bench_runs(world):
    root, _ = world
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "10_tp2.py"), "bench", "--models", "resnet50",
                        "--steps", "1", "--loader-slices", "4", "--config", str(root / "cfg.yaml"),
                        "--no-pretrained"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    b = pd.read_csv(root / "runs" / "bench" / "bench.csv")
    for c in ("train_img_s", "aug_strong_img_s", "loader_train_img_s", "loader_eval_img_s",
              "raw_read_MBps", "min_per_epoch_full"):
        assert c in b.columns, c


def test_queue_runs_mixed_jobs(world):
    root, _ = world
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "10_tp2.py"), "queue", "--jobs",
                        "frozen:deit_s", "ft:resnet50:const:none:2", "--max-steps", "1",
                        "--config", str(root / "cfg.yaml"), "--no-pretrained"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "falhas: nenhuma" in r.stdout
    assert (root / "runs" / "ft_resnet50_const_none_s2" / "metrics.json").exists()
    assert (root / "runs" / "logs" / "frozen_deit_s.log").exists()
    bad = subprocess.run([sys.executable, str(ROOT / "scripts" / "10_tp2.py"), "queue", "--jobs", "ft:x",
                          "--config", str(root / "cfg.yaml")], capture_output=True, text=True)
    assert bad.returncode != 0 and "tarefa inválida" in bad.stderr


def test_radimagenet_sequential_state_dict(tmp_path, monkeypatch):
    """Formato do código oficial: nn.Sequential(children[:9]) dentro de 'backbone.' -> conv1/layer1..."""
    import torchvision
    from pe_tp2.models import Net
    ref = torchvision.models.resnet50()
    seq = torch.nn.Sequential(*list(ref.children())[:9])
    sd = {f"backbone.{k}": v for k, v in seq.state_dict().items()}
    path = tmp_path / "rin.pt"
    torch.save(sd, path)
    monkeypatch.setenv("RADIMAGENET_WEIGHTS", str(path))
    m = Net("radimagenet_resnet50", pretrained=True)
    assert m.load_info["loaded"] == m.load_info["total"]
    assert torch.equal(m.backbone.layer4[2].conv3.weight, ref.layer4[2].conv3.weight)
    assert torch.allclose(m.mean, torch.full_like(m.mean, 0.5))


def test_queue_time_limit_skips_jobs(world):
    root, _ = world
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "10_tp2.py"), "queue", "--jobs",
                        "ft:resnet50:const:none:3", "ft:resnet50:const:none:4", "--max-steps", "1",
                        "--time-limit-h", "0.00001", "--config", str(root / "cfg.yaml"), "--no-pretrained"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "INTERROMPIDA" in r.stdout and "PARA REFAZER" in r.stdout


def test_explain_end_to_end(world):
    """Seleção -> Grad-CAM/oclusão -> atalhos -> randomização -> mascaramento -> figuras."""
    root, _ = world
    script = str(ROOT / "scripts" / "10_tp2.py")
    jobs = ["ft:resnet50:const:none:5", "ft:dinov2_s:const:none:5", "frozen:resnet50"]
    r = subprocess.run([sys.executable, script, "queue", "--jobs", *jobs, "--max-steps", "1",
                        "--config", str(root / "cfg.yaml"), "--no-pretrained"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    runs = root / "runs"
    out = root / "xai"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "14_explain.py"), "run", "--runs",
                        f"cnn={runs / 'ft_resnet50_const_none_s5'}", f"vit={runs / 'ft_dinov2_s_const_none_s5'}",
                        f"congelado={runs / 'frozen_resnet50_s0'}", "--out", str(out), "--config",
                        str(root / "cfg.yaml"), "--no-pretrained", "--n-pos", "2", "--n-neg", "1", "--n-err", "1",
                        "--mask-exams", "2", "--mask-slices", "12"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    ex = pd.read_csv(out / "examples.csv")
    assert {"comum_tep", "comum_sem_tep", "falso_negativo", "falso_positivo"} <= set(ex["group"])
    maps = np.load(out / "maps.npz")
    for k in ("cnn", "vit", "congelado"):
        for meth in ("gradcam", "occlusion", *(("chefer",) if k == "vit" else ())):
            a = maps[f"{k}__{meth}"]
            assert a.shape == (len(ex), *maps["images"].shape[1:]) and np.isfinite(a.astype(np.float32)).all()
    assert "cnn__chefer" not in maps.files
    c = maps["vit__chefer"].astype(np.float32)
    assert (c.max(axis=(1, 2)) == 1).all()                                  # relevância nos patches
    rnd = pd.read_csv(out / "randomization.csv")
    assert set(rnd["model"]) == {"cnn", "vit"} and rnd["step"].nunique() == 6
    assert len(pd.read_csv(out / "masking.csv")) == 3
    for f in ("fig_xai_comum.png", "fig_xai_erros.png", "fig_xai_randomizacao.png", "selection.csv"):
        assert (out / f).exists(), f


def test_subgroups_analyze():
    from pe_tp2 import subgroups as SG
    rng = np.random.default_rng(0)
    n = 400
    pe = (rng.random(n) < 0.35).astype(int)
    cen = pe * (rng.random(n) < 0.5)
    t = pd.DataFrame({"pe": pe, "score": pe * 0.3 + rng.random(n) + cen * 0.5, "central_pe": cen,
                      "leftsided_pe": pe, "rightsided_pe": 0, "chronic_pe": 0, "acute_and_chronic_pe": 0,
                      "rv_lv_ratio_gte_1": cen, "rv_lv_ratio_lt_1": pe * (1 - cen), "qa_motion": 0,
                      "qa_contrast": (rng.random(n) < 0.2).astype(int), "flow_artifact": 0,
                      "true_filling_defect_not_pe": (1 - pe) * (rng.random(n) < 0.05),
                      "manufacturer": rng.choice(["SIEMENS", "GE MEDICAL SYSTEMS"], n), "slice_thickness": 1.0})
    tab, comp = SG.analyze(t, thr=0.8, n_boot=100)
    r = tab.set_index("subgroup")
    assert r.loc["central", "auc"] > r.loc["não central", "auc"]
    assert r.loc["central", "n"] == cen.sum() and r.loc["central", "n_neg"] == 0
    assert np.isnan(r.loc["falha de enchimento não-TEP: sim", "auc"])     # só negativos
    assert 0 <= r.loc["contraste ruim: sim", "spec_ci_lo"] <= r.loc["contraste ruim: sim", "spec"]
    c = comp.set_index("A").loc["central"]
    assert c["diff_ci_lo"] > 0 and c["p_holm"] <= 1
    assert "fabricante: GE" in r.index


def test_aug_grid_script(tmp_path):
    """A figura da grade de aumentos é gerada em CPU a partir dos cortes reais do repositório."""
    out = tmp_path / "fig_aug_grid.png"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "15_aug_grid.py"), "--out", str(out),
                        "--dpi", "50"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert out.exists() and out.stat().st_size > 5000


def _run_tp1_full(world, tmp_path, split_file=None, extra=()):
    root, cfg = world
    cfg2 = {**cfg, "cv": {**cfg["cv"], "inner_folds": 2, "n_iter": 2, "n_jobs": 1, "n_bootstrap": 50}}
    if split_file is not None:
        cfg2["split"] = {**cfg["split"], "file": str(split_file)}
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg2))
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "17_tp1_full.py"), "--config",
                        str(tmp_path / "cfg.yaml"), "--inputs", str(root / "inputs"),
                        "--dataset-glob", "shard*", "--out", str(out), *extra],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return root, out


def test_tp1_full_end_to_end(world, tmp_path):
    import json
    root, out = _run_tp1_full(world, tmp_path)
    split = pd.read_csv(root / "split.csv")
    split = split[split["label3"] != "indeterminate"]
    for d in (out, out / "stride2", out / "trivial"):
        te = pd.read_csv(d / "exam_test.csv")
        va = pd.read_csv(d / "exam_val.csv")
        assert list(te.columns) == ["StudyInstanceUID", "score", "pe"]
        # as partições são exatamente as da partição fixa (sem indeterminados nem teste oficial)
        assert set(te["StudyInstanceUID"]) == set(split.loc[split["split"] == "test", "StudyInstanceUID"])
        assert set(va["StudyInstanceUID"]) == set(split.loc[split["split"] == "val", "StudyInstanceUID"])
        assert te["score"].notna().all() and set(te["pe"]) <= {0, 1}
        m = json.loads((d / "metrics.json").read_text())
        assert 0 <= m["test"]["auc_roc"] <= 1
        lo, hi = m["test"]["auc_roc_ci"]
        assert lo <= hi
        assert m["n_exams"]["test"] == len(te)
    # baseline trivial: probabilidade constante = prevalência do treino, AUC 0,5, nunca prediz positivo
    tr = pd.read_csv(out / "trivial" / "exam_test.csv")
    assert tr["score"].nunique() == 1
    mt = json.loads((out / "trivial" / "metrics.json").read_text())
    assert mt["test"]["auc_roc"] == 0.5 and mt["test"]["sensitivity"] == 0.0
    assert abs(tr["score"].iloc[0] - mt["prevalence_train"]) < 1e-9
    # o modelo principal grava os dois limiares e os hiperparâmetros escolhidos no treino
    m = json.loads((out / "metrics.json").read_text())
    assert "threshold_val_youden" in m and "threshold_tp1_protocol" in m and "clf__C" in m["best_params"]
    chk = pd.read_csv(out / "pooling_check.csv")
    assert list(chk["stat"]) == ["mean", "std", "max", "p90"]
    info = json.loads((out / "run_info.json").read_text())
    assert info["n_exams_missing"] == 0 and info["n_slice_errors"] == 0


def test_tp1_full_test_labels_do_not_change_the_model(world, tmp_path):
    """Os escores de val e teste não dependem dos rótulos do teste (nada do teste entra no ajuste)."""
    root, _ = world
    sp = pd.read_csv(root / "split.csv")
    t = sp["split"] == "test"
    sp.loc[t, "pe"] = 1 - sp.loc[t, "pe"]                   # inverte SÓ os rótulos do teste
    sp.to_csv(tmp_path / "split_flip.csv", index=False)
    out1 = _run_tp1_full(world, tmp_path / "a")[1]
    out2 = _run_tp1_full(world, tmp_path / "b", split_file=tmp_path / "split_flip.csv")[1]
    a, b = pd.read_csv(out1 / "exam_test.csv"), pd.read_csv(out2 / "exam_test.csv")
    assert np.allclose(a["score"].values, b["score"].values)
    assert (a["pe"].values != b["pe"].values).all()          # só os rótulos mudaram
    assert np.allclose(pd.read_csv(out1 / "exam_val.csv")["score"], pd.read_csv(out2 / "exam_val.csv")["score"])


def test_find_slice_files_is_shallow_and_scoped(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("tp1_full", ROOT / "scripts" / "17_tp1_full.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    (tmp_path / "tp2-features-s0" / "features_full" / "slices").mkdir(parents=True)
    (tmp_path / "tp2-features-s0" / "features_full" / "slices" / "slices_s00of10_c0000.parquet").write_bytes(b"x")
    (tmp_path / "tp2-features-s1" / "slices").mkdir(parents=True)
    (tmp_path / "tp2-features-s1" / "slices" / "slices_s01of10_c0000.parquet").write_bytes(b"x")
    deep = tmp_path / "tp2-features-s2" / "a" / "b" / "c" / "d" / "e"
    deep.mkdir(parents=True)
    (deep / "slices_s02of10_c0000.parquet").write_bytes(b"x")             # fundo demais: ignorado
    nested = tmp_path / "datasets" / "dono" / "tp2-features-s3" / "features_full" / "slices"   # montagem aninhada
    nested.mkdir(parents=True)
    (nested / "slices_s03of10_c0000.parquet").write_bytes(b"x")
    too_deep = tmp_path / "a" / "b" / "c" / "tp2-features-s4" / "slices"                    # 3 níveis: ignorado
    too_deep.mkdir(parents=True)
    (too_deep / "slices_s04of10_c0000.parquet").write_bytes(b"x")
    comp = tmp_path / "rsna-str-pulmonary-embolism-detection" / "train" / "est" / "ser"
    comp.mkdir(parents=True)
    (comp / "slices_decoy.parquet").write_bytes(b"x")                      # fora do padrão: ignorado
    names = sorted(f.name for f in mod.find_slice_files([tmp_path]))
    assert names == ["slices_s00of10_c0000.parquet", "slices_s01of10_c0000.parquet",
                     "slices_s03of10_c0000.parquet"]
    assert len(mod.find_dataset_dirs([tmp_path])) == 4        # s0, s1, s2 (vazio de parquet útil) e s3


def test_pooling_check_detects_max_shift():
    import importlib.util
    spec = importlib.util.spec_from_file_location("tp1_full", ROOT / "scripts" / "17_tp1_full.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rng = np.random.default_rng(0)
    ids = [f"e{i}" for i in range(50)]
    base = rng.normal(size=50)
    cols = {f"int_x__{s}": base for s in ("mean", "std", "max", "p90")}
    a, s = pd.DataFrame({"StudyInstanceUID": ids, **cols}), pd.DataFrame({"StudyInstanceUID": ids, **cols})
    a["int_x__max"] = base + base.std()                  # só o máximo sobe, em 1 desvio padrão
    chk = mod.pooling_check(a, s, ids).set_index("stat")
    assert abs(chk.loc["max", "shift_median_sd"] - 1.0) < 1e-6
    assert abs(chk.loc["mean", "shift_median_sd"]) < 1e-9


def test_seed_ensemble_effect_and_per_seed_compare():
    from pe_tp2 import aggregate as A
    rng = np.random.default_rng(0)
    n = 300
    y = (rng.random(n) < 0.4).astype(int)

    def cfg(strength):
        s = {f"s{k}": y * strength + rng.normal(0, 1, n) for k in range(3)}
        df = pd.DataFrame({"pe": y, **s})
        df["score"] = df[[f"s{k}" for k in range(3)]].mean(axis=1)
        return df
    scores = {"ft_a": cfg(1.0), "ft_b": cfg(0.3)}
    eff = A.seed_ensemble_effect(scores, n_boot=50)
    assert eff.loc["ft_a", "gain"] > 0 and eff.loc["ft_a", "gain_ci_lo"] > 0   # ruído independente
    comp = A.compare(scores, [("a x b", "ft_a", "ft_b")], n_boot=50)
    r = comp.iloc[0]
    assert r["n_seed_pairs"] == 3 and r["n_seeds_same_sign_p05"] == 3 and r["diff_seed_min"] > 0


def test_tp1_vs_tp2_compare():
    import importlib.util
    spec = importlib.util.spec_from_file_location("vs", ROOT / "scripts" / "18_tp1_vs_tp2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rng = np.random.default_rng(1)
    n = 400
    y = (rng.random(n) < 0.35).astype(int)
    idx = pd.Index([f"e{i}" for i in range(n)], name="StudyInstanceUID")
    strong = pd.DataFrame({"score": y * 1.5 + rng.normal(size=n), "pe": y}, index=idx)
    weak = pd.DataFrame({"score": y * 0.3 + rng.normal(size=n), "pe": y}, index=idx)
    r = mod.compare(strong, weak, n_boot=100)
    assert r["diff"] > 0.1 and r["diff_ci_lo"] > 0 and r["delong_p"] < 1e-6 and r["n_exams"] == n
    with pytest.raises(SystemExit):                      # exames diferentes: nunca compara em silêncio
        mod.compare(strong, weak.iloc[:-5], n_boot=100)


def test_evaluate_regenerates_predictions_from_weights(world, tmp_path):
    """`evaluate` não treina: refaz val/test a partir de model.pt/head.pt e bate com o que o treino gravou."""
    import json
    root, _ = world
    py, sc = sys.executable, str(ROOT / "scripts" / "10_tp2.py")
    cfgp = str(root / "cfg.yaml")
    for cmd in (["finetune", "--model", "resnet50", "--strategy", "cosine", "--seeds", "7", "--max-steps", "2"],
                ["frozen", "--model", "resnet50", "--seeds", "7"]):
        r = subprocess.run([py, sc, *cmd, "--config", cfgp, "--no-pretrained"], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    out = tmp_path / "regen"
    r = subprocess.run([py, sc, "evaluate", "--weights", str(root / "runs"), "--only", "_s7", "--out", str(out),
                        "--config", cfgp, "--no-pretrained"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    name = "ft_resnet50_cosine_main_s7"
    assert (out / "frozen_resnet50_s7" / "exam_test.csv").exists()          # congelado: sonda + backbone
    for f in ("exam_val.csv", "exam_test.csv", "metrics.json", "regeneration_check.json"):
        assert (out / name / f).exists(), f
    a = pd.read_csv(root / "runs" / name / "exam_test.csv").set_index("StudyInstanceUID")
    b = pd.read_csv(out / name / "exam_test.csv").set_index("StudyInstanceUID")
    assert set(a.index) == set(b.index) and (a["pe"] == b.loc[a.index, "pe"]).all()
    chk = json.loads((out / name / "regeneration_check.json").read_text())
    assert chk["n_exams"] == len(a) and chk["max_abs_diff"] < 0.02            # pesos salvos em fp16
    m = json.loads((out / name / "metrics.json").read_text())
    assert "test" in m and (m["regime"], m["strategy"], m["aug"], m["seed"]) == ("finetune", "cosine", "main", 7)
    from pe_tp2 import aggregate as A                   # as saídas regeneradas entram no agregador das tabelas
    runs = A.collect([out])
    assert set(runs["config"]) == {"ft_resnet50_cosine_main", "frozen_resnet50"} and set(runs["seed"]) == {7}
    # filtro que não casa com nada falha com mensagem clara, em vez de não fazer nada
    bad = subprocess.run([py, sc, "evaluate", "--weights", str(root / "runs"), "--only", "inexistente",
                          "--out", str(out), "--config", cfgp, "--no-pretrained"], capture_output=True, text=True)
    assert bad.returncode != 0 and "nenhuma execução" in (bad.stderr + bad.stdout)


def test_regen_report_flags_differences(tmp_path):
    import importlib.util
    import json
    spec = importlib.util.spec_from_file_location("rep", ROOT / "scripts" / "19_regen_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ref, reg = tmp_path / "ref", tmp_path / "reg"
    ref.mkdir()
    reg.mkdir()
    runs = pd.DataFrame({"config": ["ft_a"] * 3 + ["ft_b"] * 3, "seed": [0, 1, 2] * 2,
                         "test_auc": [.80, .81, .82, .70, .71, .72], "val_auc": [.85] * 6})
    runs.to_csv(ref / "runs.csv", index=False)
    pd.DataFrame({"config": ["ft_a", "ft_b"], "n_seeds": [3, 3], "test_auc_mean": [.81, .71]}).to_csv(ref / "summary.csv", index=False)
    pd.DataFrame({"config": ["ft_a", "ft_b"], "ens_test_auc": [.82, .72]}).to_csv(ref / "ensemble.csv", index=False)
    # regenerou só ft_a semente 0 (subconjunto válido) com diferença minúscula
    runs.iloc[[0]].assign(test_auc=0.8004).to_csv(reg / "runs.csv", index=False)
    pd.DataFrame({"config": ["ft_a"], "n_seeds": [1], "test_auc_mean": [0.8004]}).to_csv(reg / "summary.csv", index=False)
    pd.DataFrame({"config": ["ft_a"], "ens_test_auc": [0.8004]}).to_csv(reg / "ensemble.csv", index=False)
    lines, n, ok = mod.compare_tables(reg, ref, tol=0.005)
    md = "\n".join(lines)
    assert ok and n == 2 and "1 execuções" in md                    # só a execução em comum; médias NÃO comparadas (1 x 3 sementes)
    assert "ft_a" not in md.split("mesmo nº de sementes nos dois lados:")[1].split("\n")[0]
    runs.iloc[[0]].assign(test_auc=0.85).to_csv(reg / "runs.csv", index=False)       # diferença de 0,05
    lines, n, ok = mod.compare_tables(reg, ref, tol=0.005)
    assert not ok and "`ft_a` s0" in "\n".join(lines)
    lines, n, ok = mod.compare_tables(tmp_path / "vazio", ref, tol=0.005)
    assert n == 0 and "não comparado" in "\n".join(lines)          # arquivos ausentes: não finge que conferiu
    # conferência por execução
    (reg / "x").mkdir()
    (reg / "x" / "regeneration_check.json").write_text(json.dumps({"n_exams": 5, "max_abs_diff": 0.02, "pearson": 0.99}))
    lines, n, ok = mod.check_runs(reg, tol_score=0.01)
    assert n == 1 and not ok and "`x`" in "\n".join(lines)
    assert mod.check_runs(tmp_path / "vazio", 0.01)[1] == 0
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "19_regen_report.py"), "--regen", str(tmp_path / "vazio"),
                        "--ref", str(ref)], capture_output=True, text=True)
    assert r.returncode == 1 and "Nada foi comparado" in r.stdout    # nada comparado -> falha, não "ok"
