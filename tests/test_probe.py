"""Probe: cache keyed by the encoder actually used, closed-form / kNN probes, trajectory bootstrap,
held-out-combination split, head-size fix, launcher. CPU only.

`ProbeFinetuner.__init__` needs a GPU and the dataset, so the instances here are built without it and
the one method that runs the encoder over a split (`embed_split`) is replaced by a stand-in.
"""
import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from physics_jepa.finetuner import JepaFinetuner
from physics_jepa.model import get_model_and_loss_cnn
from preventing_collapse import probe as PR
from preventing_collapse import probe_eval as PE
from preventing_collapse.tracking import RunTracker

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def tiny_cfg(tmp_path, **ft):
    base = dict(task="regression", head_type="linear", use_attentive_pooling=False, batch_size=4, noise_std=0.0,
                embeddings_dir="./embeddings", lr=1e-3, num_epochs=1)
    base.update(ft)
    return OmegaConf.create({
        "dataset": {"name": "active_matter", "num_frames": 4, "resolution": 32, "offset": 1, "num_chans": 3},
        "model": {"name": "cnn", "objective": "jepa", "dims": [4, 6, 8, 8, 8], "num_res_blocks": [1, 1, 1, 1, 1]},
        "ft": base, "seed": 42, "cache_path": str(tmp_path / "cache"), "out_path": str(tmp_path / "out"), "dry_run": True,
    })


def make_probe(cfg, checkpoint=None, shuffle_labels=False):
    """A ProbeFinetuner without Trainer.__init__ (no GPU, no dataset)."""
    p = object.__new__(PR.ProbeFinetuner)
    p.cfg, p.train_cfg = cfg, cfg.ft
    p.trained_model_path, p.shuffle_labels = checkpoint, shuffle_labels
    p.seed, p.rank, p.world_size = cfg.seed, "cpu", 1
    p.label_stats = {"means": [-3.0, 9.0], "stds": [1.41, 5.16]}
    p.tracker = RunTracker(None)
    p.label_name = "physical_params"
    p.noise_conditions, p.poolings, p.n_boot, p.heldout_seed = [float(cfg.ft.noise_std)], ["mean", "grid2"], 200, 0
    p.encoder_sha256, p.probe_info, p._splits, p._head, p.results = None, {}, {}, None, None
    p._data, p._caches = {}, {}
    p.final, p.report_split, p.heldout_splits = False, "valid-half", ("train", "valid", "test")   # development mode, as __init__
    return p


N_SPLIT = {"train": 24, "valid": 8, "test": 12}


@pytest.fixture
def fake_embedding(monkeypatch, tmp_path):
    """Replace the encoder pass over a split; count how often it runs."""
    calls = {"splits": 0}
    monkeypatch.setenv("THE_WELL_DATA_DIR", str(tmp_path / "well"))
    for split in ("train", "valid", "test"):
        d = tmp_path / "well" / "active_matter" / "data" / split
        d.mkdir(parents=True, exist_ok=True)
        (d / "a.hdf5").write_bytes(b"x" * 10)

    def embed_split(self, split, noise_std, encoder, max_batches=None):
        calls["splits"] += 1
        n = N_SPLIT[split]
        g = np.random.default_rng(int(self.encoder_sha256[:8], 16) + len(split) + int(1000 * noise_std))   # depends on the weights
        params = np.stack([-1.0 - (np.arange(n) // 4) % 5, 1.0 + 2 * ((np.arange(n) // 4) % 3)], axis=1).astype(np.float32)
        return {"maps": g.normal(size=(n, 8, 2, 2)).astype(np.float32), "labels": (params - [-3.0, 9.0]) / [1.41, 5.16],
                "params": params, "traj": np.array([f"{split}/a.hdf5#{i // 4}" for i in range(n)]), "t0": np.arange(n) % 4}

    monkeypatch.setattr(PR.ProbeFinetuner, "embed_split", embed_split)
    monkeypatch.setattr(PR, "pretrain_provenance", lambda path: {"checkpoint": str(path)})
    return calls


def save_encoder(cfg, path, seed):
    torch.manual_seed(seed)
    encoder, _, _ = get_model_and_loss_cnn(cfg.model.dims, cfg.model.num_res_blocks, cfg.dataset.num_frames, in_chans=cfg.dataset.num_chans)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(encoder.state_dict(), path)
    return path


# ---------------------------------------------------------------- cache

def test_cache_is_reused_only_for_the_same_weights_and_settings(tmp_path, fake_embedding):
    cfg = tiny_cfg(tmp_path)
    ckpt_a = save_encoder(cfg, tmp_path / "ckpts" / "run_2026-01-01_00-00-00" / "ConvEncoder_3.pth", seed=1)

    first = make_probe(tiny_cfg(tmp_path), str(ckpt_a))
    out1 = first.get_embeddings()
    info = first.probe_info["embedding_cache"]["clean"]
    assert fake_embedding["splits"] == 3 and info["hit"] is False
    dir_a = tmp_path / "cache" / "embeddings" / Path(info["dir"]).name
    assert (dir_a / PR.COMPLETE_MARKER).is_file() and json.loads((dir_a / "key.json").read_text())["encoder_sha256"] == first.encoder_sha256
    assert out1[0].shape == (24, 8)                              # ft.pooling=mean: what the upstream head is trained on
    data = first._data["clean"]
    assert data["train"]["maps"].shape == (24, 8, 2, 2) and data["train"]["traj"][5] == "train/a.hdf5#1"   # maps + metadata are stored

    second = make_probe(tiny_cfg(tmp_path), str(ckpt_a))
    out2 = second.get_embeddings()
    assert fake_embedding["splits"] == 3 and second.probe_info["embedding_cache"]["clean"]["hit"] is True
    assert all(np.array_equal(a, b) for a, b in zip(out1, out2))
    assert np.array_equal(second._data["clean"]["test"]["traj"], data["test"]["traj"])

    # the SAME path now holds other weights (e.g. a re-run that wrote the same file name): no silent reuse
    save_encoder(cfg, ckpt_a, seed=2)
    third = make_probe(tiny_cfg(tmp_path), str(ckpt_a))
    out3 = third.get_embeddings()
    assert fake_embedding["splits"] == 6 and third.probe_info["embedding_cache"]["clean"]["hit"] is False
    assert third.probe_info["embedding_cache"]["clean"]["dir"] != info["dir"]
    assert not np.array_equal(out1[0], out3[0])

    # another input-noise condition gets its own cache; the pooling does not (maps are stored)
    fourth = make_probe(tiny_cfg(tmp_path, noise_std=0.5), str(ckpt_a))
    fourth.get_embeddings()
    assert fake_embedding["splits"] == 9 and "noise0.5" in fourth.probe_info["embedding_cache"]
    fifth = make_probe(tiny_cfg(tmp_path, pooling="flatten"), str(ckpt_a))
    out5 = fifth.get_embeddings()
    assert fake_embedding["splits"] == 9 and out5[0].shape == (24, 8, 2, 2)


def test_incomplete_cache_is_discarded(tmp_path, fake_embedding):
    cfg = tiny_cfg(tmp_path)
    ckpt = save_encoder(cfg, tmp_path / "ckpts" / "run_2026-01-01_00-00-00" / "ConvEncoder_3.pth", seed=1)
    p = make_probe(tiny_cfg(tmp_path), str(ckpt))
    p.get_embeddings()
    cache_dir = tmp_path / "cache" / "embeddings" / Path(p.probe_info["embedding_cache"]["clean"]["dir"]).name
    (cache_dir / PR.COMPLETE_MARKER).unlink()                    # as after a run that died while embedding
    with h5py.File(cache_dir / "train.h5", "w") as h:            # ... leaving a truncated / wrong file behind
        h["maps"] = np.full((3, 8, 2, 2), 123.0, np.float32)
    q = make_probe(tiny_cfg(tmp_path), str(ckpt))
    train_x, *_ = q.get_embeddings()
    assert fake_embedding["splits"] == 6 and train_x.shape == (24, 8) and not np.any(train_x == 123.0)
    assert (cache_dir / PR.COMPLETE_MARKER).is_file()


def test_random_init_encoder_depends_only_on_the_seed(tmp_path, fake_embedding):
    a = make_probe(tiny_cfg(tmp_path))
    torch.manual_seed(999)
    torch.rand(17)                       # whatever was drawn before must not matter
    a.get_embeddings()
    b = make_probe(tiny_cfg(tmp_path))
    b.get_embeddings()
    assert a.encoder_sha256 == b.encoder_sha256 and b.probe_info["embedding_cache"]["clean"]["hit"] is True
    cfg_other = tiny_cfg(tmp_path)
    cfg_other.seed = 43
    c = make_probe(cfg_other)
    c.get_embeddings()
    assert c.encoder_sha256 != a.encoder_sha256 and fake_embedding["splits"] == 6
    assert "randominit-seed42" in a.probe_info["embedding_cache"]["clean"]["dir"]


def test_generator_state_after_embeddings_does_not_depend_on_cache_hit(tmp_path, fake_embedding):
    a = make_probe(tiny_cfg(tmp_path))
    a.get_embeddings()
    draw_miss = torch.rand(3)
    b = make_probe(tiny_cfg(tmp_path))
    b.get_embeddings()
    assert b.probe_info["embedding_cache"]["clean"]["hit"] and torch.equal(draw_miss, torch.rand(3))


def test_shuffled_label_control_permutes_training_labels_only(tmp_path, fake_embedding):
    plain = make_probe(tiny_cfg(tmp_path))
    _, train_y, _, val_y = plain.get_embeddings()
    control = make_probe(tiny_cfg(tmp_path), shuffle_labels=True)
    _, train_y_c, _, val_y_c = control.get_embeddings()
    assert not np.array_equal(train_y, train_y_c)
    assert sorted(map(tuple, train_y.tolist())) == sorted(map(tuple, train_y_c.tolist()))   # rows permuted together
    assert np.array_equal(val_y, val_y_c) and control.probe_info["shuffle_labels"] is True


def test_state_dict_hash_and_cache_key():
    torch.manual_seed(0)
    sd = {"b": torch.randn(3), "a": torch.randn(2, 2)}
    assert PR.state_dict_sha256(sd) == PR.state_dict_sha256({"a": sd["a"].clone(), "b": sd["b"].clone()})
    changed = {"a": sd["a"].clone(), "b": sd["b"].clone()}
    changed["a"][0, 0] += 1e-6
    assert PR.state_dict_sha256(changed) != PR.state_dict_sha256(sd)
    cfg = tiny_cfg(Path("/nonexistent"))
    k = PR.cache_key(PR.embedding_key_info(cfg, "enc", "data", 0.0))
    assert k == PR.cache_key(PR.embedding_key_info(cfg, "enc", "data", 0.0))
    assert k != PR.cache_key(PR.embedding_key_info(cfg, "enc2", "data", 0.0))
    assert k != PR.cache_key(PR.embedding_key_info(cfg, "enc", "data2", 0.0))
    assert k != PR.cache_key(PR.embedding_key_info(cfg, "enc", "data", 1.0))
    cfg.dataset.resolution = 64
    assert k != PR.cache_key(PR.embedding_key_info(cfg, "enc", "data", 0.0))


def test_paths_in_results_are_repository_relative(tmp_path):
    inside = PR.REPO_ROOT / "checkpoints" / "run_x" / "ConvEncoder_1.pth"
    assert PR.repo_relative(inside) == "checkpoints/run_x/ConvEncoder_1.pth"
    assert PR.repo_relative(str(tmp_path / "elsewhere")) == str(tmp_path / "elsewhere")   # outside the repository: unchanged
    assert PR.repo_relative(None) is None


def test_resume_checkpoint_is_converted_to_an_encoder_file(tmp_path):
    cfg = tiny_cfg(tmp_path)
    enc = save_encoder(cfg, tmp_path / "run" / "ConvEncoder_1.pth", seed=3)
    state = torch.load(enc)
    torch.save({"components": {"ConvEncoder": state, "ConvPredictor": {}}, "epoch": 0, "step_in_epoch": None}, tmp_path / "run" / "last.pt")
    out = PR.encoder_file_from(tmp_path / "run" / "last.pt")
    assert out.name == "ConvEncoder_from-last-epoch0.pth" and out.parent == tmp_path / "run"
    assert PR.state_dict_sha256(torch.load(out)) == PR.state_dict_sha256(state)
    assert PR.encoder_file_from(enc) == enc                      # an encoder file is used as it is
    PR.check_checkpoint(cfg, out)


# ---------------------------------------------------------------- probe_eval: features, standardisation

def test_poolings():
    g = torch.Generator().manual_seed(0)
    maps = torch.randn(5, 3, 14, 14, generator=g)
    assert torch.allclose(PE.pool_features(maps, "mean"), maps.mean((2, 3)), atol=1e-6)
    ms = PE.pool_features(maps, "meanstd")
    assert ms.shape == (5, 6) and torch.allclose(ms[:, 3:], maps.flatten(2).std(-1), atol=1e-6)
    g2 = PE.pool_features(maps, "grid2")
    assert g2.shape == (5, 12) and torch.allclose(g2.view(5, 3, 2, 2)[:, :, 0, 1], maps[:, :, :7, 7:].mean((2, 3)), atol=1e-6)
    assert PE.pool_features(maps, "grid7").shape == (5, 3 * 49) and PE.pool_features(maps, "flatten").shape == (5, 3 * 196)
    assert torch.allclose(PE.pool_features(g2.view(5, 3, 2, 2), "mean"), PE.pool_features(maps, "mean"), atol=1e-6)
    with pytest.raises(ValueError):
        PE.pool_features(maps.mean((2, 3)), "grid2")             # needs maps


def test_standardisation_uses_the_fit_set_only():
    g = torch.Generator().manual_seed(0)
    fit = 5.0 + 0.1 * torch.randn(200, 4, generator=g)
    other = 9.0 + 3.0 * torch.randn(50, 4, generator=g)          # a very different distribution
    std = PE.Standardizer(fit)
    z_fit, z_other = std(fit), std(other)
    assert torch.allclose(z_fit.mean(0), torch.zeros(4, dtype=torch.float64), atol=1e-10)
    assert torch.allclose(z_fit.std(0), torch.ones(4, dtype=torch.float64), atol=1e-10)
    assert torch.allclose(z_other, (other.double() - fit.double().mean(0)) / fit.double().std(0))
    assert z_other.mean().abs() > 10                             # not re-centred on its own statistics
    # the statistics do not change when other data is passed through
    assert torch.equal(std.mean, PE.Standardizer(fit).mean)
    const = torch.cat([fit, torch.full((200, 1), 2.0)], dim=1)   # a constant feature must not divide by zero
    assert torch.isfinite(PE.Standardizer(const)(const)).all()


def test_evaluate_probes_standardises_with_train_statistics(monkeypatch):
    """The fit never sees valid / test statistics: every Standardizer is built from the fit rows only."""
    seen = []
    real = PE.Standardizer

    class Spy(real):
        def __init__(self, fit_features):
            seen.append(len(fit_features))
            super().__init__(fit_features)

    monkeypatch.setattr(PE, "Standardizer", Spy)
    data = synthetic_data()
    res = PR.evaluate_probes(data, ["mean"], HEAD_CFG, n_boot=50, log=lambda m: None)
    n_fit_heldout = res["heldout_combinations"]["n_windows"]["fit"]
    assert set(seen) == {len(data["train"]["labels"]), n_fit_heldout}


# ---------------------------------------------------------------- probe_eval: ridge, kNN, sgd head

def linear_problem(n=300, d=6, noise=0.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g)
    w, b = torch.randn(d, 2, generator=g), torch.randn(2, generator=g)
    return x, x @ w + b + noise * torch.randn(n, 2, generator=g)


def test_ridge_recovers_a_linear_map_and_selects_the_penalty_on_valid():
    x, y = linear_problem()
    pred, info = PE.ridge_probe(x[:200], y[:200], x[200:250], y[200:250], x[250:], device="cpu")
    assert torch.allclose(pred, y[250:].double(), atol=1e-5) and info["solver"] == "primal"
    assert info["selected_lambda"] == [min(PE.RIDGE_LAMBDAS)] * 2    # noiseless: the weakest penalty wins
    xn, yn = linear_problem(n=140, d=60, noise=3.0, seed=1)           # few noisy samples: a real penalty must win
    _, info = PE.ridge_probe(xn[:70], yn[:70], xn[70:], yn[70:], xn[:1], device="cpu")
    assert all(lam > 1e-4 for lam in info["selected_lambda"])


def test_ridge_dual_form_equals_primal():
    x, y = linear_problem(n=40, d=6, noise=0.5)
    wide = torch.cat([x, torch.randn(40, 80, generator=torch.Generator().manual_seed(5))], dim=1)   # D > N -> dual
    path_dual = PE.RidgePath(wide[:30], y[:30], device="cpu")
    assert path_dual.dual
    xd, yd = wide[:30].double(), y[:30].double()
    xc, yc = xd - xd.mean(0), yd - yd.mean(0)
    for lam in (1e-3, 1.0):
        w = torch.linalg.solve(xc.T @ xc / 30 + lam * torch.eye(86, dtype=torch.float64), xc.T @ yc / 30)
        expected = (wide[30:].double() - xd.mean(0)) @ w + yd.mean(0)
        assert torch.allclose(path_dual.predict(wide[30:], lam), expected, atol=1e-8)


def test_knn_regression():
    x = torch.tensor([[0.0], [0.1], [0.2], [10.0], [10.1], [10.2]])
    y = torch.tensor([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [5.0, -1.0], [5.0, -1.0], [8.0, -1.0]])
    preds = PE.knn_predictions(x, y, torch.tensor([[0.05], [10.05]]), ks=(1, 3, 100), device="cpu")
    assert set(preds) == {1, 3}                                    # k larger than the fit set is dropped
    assert torch.allclose(preds[3], torch.tensor([[0.0, 1.0], [6.0, -1.0]], dtype=torch.float64))
    assert preds[1][1, 0].item() == 5.0
    pred, info = PE.knn_probe(x, y, x, y, x, ks=(1, 3), device="cpu")
    assert info["selected_k"] == [1, 1] and torch.allclose(pred, y.double())


def test_sgd_head_is_upstreams_schedule_and_fits_standardised_features():
    x, y = linear_problem(n=256, d=4)
    head = PE.sgd_linear_head(x, y, lr=3e-2, weight_decay=0.0, num_epochs=60, batch_size=32, accum_steps=2, seed=0, device="cpu")
    assert PE.r2_per_target(head(x).detach(), y).min() > 0.95
    again = PE.sgd_linear_head(x, y, lr=3e-2, weight_decay=0.0, num_epochs=60, batch_size=32, accum_steps=2, seed=0, device="cpu")
    assert torch.equal(head.weight, again.weight)                 # seeded
    state = torch.get_rng_state()
    PE.sgd_linear_head(x, y, lr=1e-2, weight_decay=0.0, num_epochs=1, batch_size=32, accum_steps=2, seed=0, device="cpu")
    assert torch.equal(state, torch.get_rng_state())              # does not disturb the global generator


# ---------------------------------------------------------------- probe_eval: trajectory bootstrap

def test_trajectory_sums_reproduce_r2():
    g = torch.Generator().manual_seed(0)
    y = torch.randn(60, 2, generator=g)
    pred = y + 0.3 * torch.randn(60, 2, generator=g)
    traj = np.array([f"t{i // 6}" for i in range(60)])
    sums = PE.trajectory_sums(pred, y, traj)
    assert sums["ids"] == sorted({f"t{i}" for i in range(10)}) and sum(sums["n"]) == 60
    boot = PE.bootstrap_r2(sums, n_boot=300, seed=0)
    direct = PE.r2_per_target(pred, y)
    assert boot["r2"][:2] == pytest.approx(direct.tolist(), abs=1e-12) and boot["r2"][2] == pytest.approx(direct.mean().item())
    assert all(lo <= r <= hi for lo, r, hi in zip(boot["ci_low"], boot["r2"], boot["ci_high"]))


def test_bootstrap_resamples_trajectories_not_windows():
    """Windows of a trajectory share their error: the interval must reflect the number of trajectories."""
    g = torch.Generator().manual_seed(0)
    n_traj, per = 12, 50
    labels = torch.randn(n_traj, 1, generator=g).repeat_interleave(per, 0)
    traj_error = 0.5 * torch.randn(n_traj, 1, generator=g).repeat_interleave(per, 0)     # one error per trajectory
    pred = labels + traj_error
    by_traj = PE.bootstrap_r2(PE.trajectory_sums(pred, labels, np.repeat(np.arange(n_traj), per)), n_boot=1000, seed=0)
    by_window = PE.bootstrap_r2(PE.trajectory_sums(pred, labels, np.arange(n_traj * per)), n_boot=1000, seed=0)
    width_traj = by_traj["ci_high"][0] - by_traj["ci_low"][0]
    width_window = by_window["ci_high"][0] - by_window["ci_low"][0]
    assert by_traj["r2"][0] == pytest.approx(by_window["r2"][0])
    assert width_traj > 3 * width_window                              # treating windows as independent is far too optimistic
    assert by_traj["n_trajectories"] == n_traj
    again = PE.bootstrap_r2(PE.trajectory_sums(pred, labels, np.repeat(np.arange(n_traj), per)), n_boot=1000, seed=0)
    assert again["ci_low"] == by_traj["ci_low"]                       # seeded


def test_resample_counts_draw_whole_trajectories():
    counts = PE._resample_counts(n_traj=7, n_boot=500, seed=1)
    assert counts.shape == (500, 7) and torch.all(counts.sum(1) == 7) and torch.all(counts == counts.round())
    assert (counts == 0).any() and (counts >= 2).any()


def test_paired_bootstrap_detects_a_consistent_difference_and_not_noise():
    g = torch.Generator().manual_seed(0)
    n_traj, per = 20, 30
    traj = np.repeat(np.arange(n_traj), per)
    y = torch.randn(n_traj, 2, generator=g).repeat_interleave(per, 0)
    shared = 0.4 * torch.randn(n_traj, 2, generator=g).repeat_interleave(per, 0)          # hard trajectories are hard for both
    a = PE.trajectory_sums(y + shared, y, traj)
    worse = PE.trajectory_sums(y + 1.5 * shared, y, traj)
    d = PE.paired_bootstrap_difference(a, worse, n_boot=1000, seed=0)
    assert d["difference"][2] > 0 and d["ci_low"][2] > 0 and d["fraction_a_better"][2] == 1.0
    same = PE.paired_bootstrap_difference(a, a, n_boot=200, seed=0)
    assert same["difference"] == [0.0, 0.0, 0.0] and same["ci_low"] == [0.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        PE.paired_bootstrap_difference(a, PE.trajectory_sums(y[:300], y[:300], traj[:300]))


# ---------------------------------------------------------------- probe_eval: held-out parameter combinations

def all_trajectories():
    """45 combinations x a few trajectories, named like the probe names them."""
    combos, k = {}, 0
    for alpha in (-1.0, -2.0, -3.0, -4.0, -5.0):
        for zeta in (1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0):
            for split, n in (("train", 3), ("valid", k % 2), ("test", (k + 1) % 2)):
                for obj in range(n):
                    combos[f"{split}/am_{alpha}_{zeta}.hdf5#{obj}"] = (alpha, zeta)
            k += 1
    return combos


def test_heldout_split_has_unseen_combinations_and_disjoint_trajectories():
    combos = all_trajectories()
    split = PE.heldout_combination_split(combos, seed=0)
    fit, valid, test = set(split["fit"]), set(split["valid"]), set(split["test"])
    assert not (fit & valid) and not (fit & test) and not (valid & test)          # no trajectory in two folds
    assert fit | valid | test == set(combos)                                      # every trajectory is used once
    held = {tuple(c) for c in split["heldout_combinations"]}
    assert len(held) == 9                                                         # 20 % of 45
    assert {combos[t] for t in test} == held                                      # test = exactly the held-out combinations
    assert not ({combos[t] for t in fit | valid} & held)                          # ... which the fit and the selection never see
    assert all(len([t for t in combos if combos[t] == c]) == len([t for t in test if combos[t] == c]) for c in held)
    assert len(valid) == round(0.15 * (len(combos) - len(test)))
    assert PE.heldout_combination_split(combos, seed=0) == split                  # fixed by the seed
    assert PE.heldout_combination_split(combos, seed=1)["heldout_combinations"] != split["heldout_combinations"]
    assert PE.heldout_combination_split(dict(reversed(list(combos.items()))), seed=0) == split   # not by the order of the input


# ---------------------------------------------------------------- evaluate_probes end to end (synthetic)

HEAD_CFG = dict(lr=3e-2, weight_decay=0.0, num_epochs=3, batch_size=32, accum_steps=2, min_lr=0.0, pooling="mean")


def synthetic_data(seed=0, informative=True):
    """Maps whose channel means encode (alpha, zeta) linearly plus trajectory noise, with the real label grid."""
    g = torch.Generator().manual_seed(seed)
    mix = torch.randn(2, 6, generator=g)
    data = {}
    for split, per_combo in (("train", 2), ("valid", 1), ("test", 1)):
        maps, labels, params, traj = [], [], [], []
        for alpha in (-1.0, -2.0, -3.0, -4.0, -5.0):
            for zeta in (1.0, 5.0, 9.0, 13.0, 17.0):
                for obj in range(per_combo):
                    lab = torch.tensor([(alpha + 3.0) / 1.41, (zeta - 9.0) / 5.16])
                    signal = (lab @ mix) if informative else torch.zeros(6)
                    base = 5.0 + signal + 0.2 * torch.randn(6, generator=g)
                    for _ in range(6):                                            # windows of one trajectory
                        maps.append(base[:, None, None] + 0.05 * torch.randn(6, 4, 4, generator=g))
                        labels.append(lab)
                        params.append(torch.tensor([alpha, zeta]))
                        traj.append(f"{split}/am_{alpha}_{zeta}.hdf5#{obj}")
        data[split] = {"maps": torch.stack(maps).numpy(), "labels": torch.stack(labels).numpy(),
                       "params": torch.stack(params).numpy(), "traj": np.array(traj)}
    return data


def test_evaluate_probes_on_informative_and_uninformative_features():
    res = PR.evaluate_probes(synthetic_data(), ["mean", "meanstd", "grid2"], HEAD_CFG, n_boot=200, log=lambda m: None)
    assert set(res["poolings"]) == {"mean", "meanstd", "grid2"} and res["primary_pooling"] == "mean"
    for pooling in res["poolings"]:
        for method in ("ridge", "knn"):
            t = res["poolings"][pooling][method]["test"]
            assert t["mean"]["r2"] > 0.7 and t["mean"]["ci95"][0] <= t["mean"]["r2"] <= t["mean"]["ci95"][1]
            assert t["n_trajectories"] == 25 and len(t["trajectory_sums"]["ids"]) == 25
    assert res["sgd_head"]["standardized"]["test"]["mean"]["r2"] > res["sgd_head"]["raw"]["test"]["mean"]["r2"]   # offset 5, 3 epochs
    held = res["heldout_combinations"]
    assert len(held["split"]["heldout_combinations"]) == 5 and held["poolings"]["mean"]["ridge"]["test"]["mean"]["r2"] > 0.5
    assert held["n_trajectories"]["test"] == 5 * 3                       # train + valid files only (2 + 1 per combination)
    assert not any(t.startswith("test/") for t in held["split"]["test_trajectories"] + held["split"]["valid_trajectories"])
    assert res["features"]["train"]["dim"] == 6 and res["features"]["train"]["abs_mean_over_std_median"] > 1

    null = PR.evaluate_probes(synthetic_data(informative=False), ["mean"], HEAD_CFG, n_boot=200, log=lambda m: None)
    for method in ("ridge", "knn"):
        t = null["poolings"]["mean"][method]["test"]["mean"]
        assert t["r2"] < 0.2 and t["ci95"][0] < 0.05

    control = PR.evaluate_probes(synthetic_data(), ["mean"], HEAD_CFG, shuffle_seed=0, n_boot=100, log=lambda m: None)
    assert control["poolings"]["mean"]["ridge"]["test"]["mean"]["r2"] < 0.2 and control["heldout_combinations"] is None

    rows = PR.results_rows({"conditions": {"clean": res}, "upstream_head": None})
    assert {r["evaluation"] for r in rows} == {"test", "held-out combinations"}
    assert any(r["method"] == "sgd head, standardized features" for r in rows) and "alpha_ci_low" in rows[0]
    assert "ridge" in PR.format_rows(rows)


def test_regression_metrics_known_values():
    stds = [1.41, 5.16]
    y = torch.tensor([[0.0, 1.0], [1.0, -1.0], [2.0, 3.0], [-3.0, 1.0]])
    perfect = PR.regression_metrics(y.clone(), y, stds)
    assert perfect["alpha/r2"] == pytest.approx(1.0) and perfect["zeta/mse"] == 0.0 and perfect["mse_norm"] == 0.0
    off = PR.regression_metrics(y + torch.tensor([0.5, -2.0]), y, stds)
    assert off["alpha/mse_norm"] == pytest.approx(0.25) and off["alpha/mse"] == pytest.approx(0.25 * 1.41 ** 2)
    assert off["zeta/rmse"] == pytest.approx(2.0 * 5.16) and off["zeta/r2"] < 0


# ---------------------------------------------------------------- upstream head fix ([local] edits in finetuner.py)

class _Meta:
    constant_scalar_names = ["zeta", "alpha"]


@pytest.mark.parametrize("pooling, expected_in", [(None, 8), ("mean", 8), ("flatten", 8 * 2 * 2)])
def test_linear_head_matches_what_the_encoder_delivers(tmp_path, pooling, expected_in):
    cfg = tiny_cfg(tmp_path, **({} if pooling is None else {"pooling": pooling}))
    p = make_probe(cfg)
    encoder = p.load_model()
    x = torch.randn(3, 3, 4, 32, 32)
    emb = JepaFinetuner._model_inference(p, x, encoder)      # upstream's (fixed) path, as physics_jepa.finetune uses it
    assert emb.shape == ((3, 8) if pooling != "flatten" else (3, 8, 2, 2))
    maps = p._model_inference(x, encoder)                    # the probe stores the map and pools afterwards
    assert maps.shape == (3, 8, 2, 2) and torch.allclose(torch.as_tensor(p._head_input(maps)), emb, atol=1e-6)
    if pooling != "flatten":   # mean over the spatial positions of the feature map
        assert torch.allclose(emb, encoder(x).flatten(2).mean(-1), atol=1e-6)
    p.embedding_shape = tuple(emb.shape[1:])       # set by BaseFinetuner.train from the stored embeddings
    head = p.create_head(_Meta())
    assert head.fc.in_features == expected_in
    assert head(emb).shape == (3, 2)               # upstream: shape error (in_dim=embed_dim, flattened C*H*W input)


def test_attentive_pooling_path_is_unchanged(tmp_path):
    cfg = tiny_cfg(tmp_path, use_attentive_pooling=True)
    p = make_probe(cfg)
    encoder = p.load_model()
    x = torch.randn(2, 3, 4, 32, 32)
    emb = JepaFinetuner._model_inference(p, x, encoder)
    assert emb.shape == (2, 4, 8)                  # (batch, tokens, embed_dim)
    assert torch.allclose(torch.as_tensor(p._head_input(p._model_inference(x, encoder))), emb, atol=1e-6)
    assert p.create_head(_Meta())(emb).shape == (2, 2)


def test_default_run_name_tells_runs_apart(tmp_path):
    cfg = tiny_cfg(tmp_path)
    ckpt = "checkpoints/active_matter-4frames-cnn-jepa-x_2026-11-26_00-47-11/ConvEncoder_3.pth"
    names = {PR.default_run_name(cfg, ckpt, False), PR.default_run_name(cfg, None, False),
             PR.default_run_name(cfg, ckpt, True), PR.default_run_name(cfg, ckpt.replace("_3", "_1"), False)}
    assert len(names) == 4
    assert PR.default_run_name(cfg, ckpt, False) == "probe-linear-mean-active_matter-4frames-cnn-jepa-x-ConvEncoder_3"


# ---------------------------------------------------------------- launcher

def _stub(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/usr/bin/env bash\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def test_launch_probe_goes_through_the_same_launcher(tmp_path):
    repo, record, bin_dir = tmp_path / "repo", tmp_path / "record", tmp_path / "bin"
    (repo / "scripts").mkdir(parents=True)
    record.mkdir()
    for name in ("launch_train.sh", "launch_probe.sh"):
        shutil.copy(SCRIPTS / name, repo / "scripts" / name)
    _stub(repo / "scripts" / "thermal_guard.sh", "exit 0\n")
    (repo / ".env").write_text("THE_WELL_DATA_DIR=/from/dotenv\n")
    _stub(repo / ".venv" / "bin" / "python", f'printf "%s\\n" "$@" > {record}/python_args\necho "preflight ok"\nexit 0\n')
    _stub(bin_dir / "tmux", f'if [[ $1 == has-session ]]; then exit 1; fi\nprintf "%s\\n" "$@" > {record}/tmux_args\n')
    _stub(bin_dir / "nvidia-smi", "exit 0\n")
    _stub(bin_dir / "pgrep", "exit 1\n")   # the launcher refuses to start while a real thermal guard is running
    env = {k: v for k, v in os.environ.items() if not k.startswith(("WANDB_", "JEPA_", "THE_WELL_"))}
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    r = subprocess.run(["bash", str(repo / "scripts" / "launch_probe.sh"), "--checkpoint", "ckpt/ConvEncoder_3.pth", "ft.num_epochs=5"],
                       env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    preflight = (record / "python_args").read_text().splitlines()
    assert preflight[:2] == ["-m", "preventing_collapse.probe"] and "--preflight" in preflight
    assert "--checkpoint" in preflight and "ckpt/ConvEncoder_3.pth" in preflight and "ft.num_epochs=5" in preflight
    tmux_args = (record / "tmux_args").read_text().splitlines()
    assert tmux_args[tmux_args.index("-s") + 1] == "jepa-probe"
    command = tmux_args[-1]
    assert "thermal_guard.sh" in command and "preventing_collapse.probe" in command and "logs/probe_" in command
    assert "--checkpoint ckpt/ConvEncoder_3.pth" in command and "--preflight" not in command


def test_a_running_thermal_guard_blocks_the_launch(tmp_path):
    """One heavy job at a time: with a guard process running, nothing is started (the pgrep stub reports one)."""
    repo, record, bin_dir = tmp_path / "repo", tmp_path / "record", tmp_path / "bin"
    (repo / "scripts").mkdir(parents=True)
    record.mkdir()
    for name in ("launch_train.sh", "launch_probe.sh"):
        shutil.copy(SCRIPTS / name, repo / "scripts" / name)
    _stub(repo / "scripts" / "thermal_guard.sh", "exit 0\n")
    (repo / ".env").write_text("THE_WELL_DATA_DIR=/from/dotenv\n")
    _stub(repo / ".venv" / "bin" / "python", f'printf "%s\\n" "$@" > {record}/python_args\necho "preflight ok"\nexit 0\n')
    _stub(bin_dir / "tmux", f'if [[ $1 == has-session ]]; then exit 1; fi\nprintf "%s\\n" "$@" > {record}/tmux_args\n')
    _stub(bin_dir / "nvidia-smi", "exit 0\n")
    _stub(bin_dir / "pgrep", f'printf "%s\\n" "$@" > {record}/pgrep_args\necho "4242 bash scripts/thermal_guard.sh --hot 90 -- python train.py"\nexit 0\n')
    env = {k: v for k, v in os.environ.items() if not k.startswith(("WANDB_", "JEPA_", "THE_WELL_"))}
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    for script in ("launch_train.sh", "launch_probe.sh"):
        r = subprocess.run(["bash", str(repo / "scripts" / script)], env=env, capture_output=True, text=True, timeout=60)
        assert r.returncode == 1 and "already running" in r.stderr and "4242" in r.stderr
        assert not (record / "tmux_args").exists() and not (record / "python_args").exists()   # not even the preflight ran
    assert "thermal_guard" in (record / "pgrep_args").read_text()


def test_guard_pattern_matches_a_running_guard_and_not_a_mention_of_it():
    """The real pgrep with the launcher's pattern: a process executing thermal_guard.sh is found, an editor on it is not."""
    import re
    text = (SCRIPTS / "launch_train.sh").read_text()
    pattern = re.search(r"guard_re='([^']+)'", text).group(1)
    pattern_py = pattern.replace("\\.", r"\.")
    assert re.search(pattern_py, "bash scripts/thermal_guard.sh --hot 90 -- python x.py")
    assert re.search(pattern_py, "/bin/bash /repo/scripts/thermal_guard.sh --pid 5")
    assert re.search(pattern_py, "sh thermal_guard.sh")
    assert not re.search(pattern_py, "vim scripts/thermal_guard.sh")
    assert not re.search(pattern_py, "python -m pytest tests/test_thermal_guard.py")
    assert not re.search(pattern_py, "bash -c tail -f logs/guard.log # thermal_guard.sh")


# ---------------------------------------------------------------- scripts/compare_probes.py

def test_compare_probes_reports_paired_differences_and_a_null_band(tmp_path):
    files = []
    for i, informative in enumerate((True, False, False)):
        res = PR.evaluate_probes(synthetic_data(seed=i, informative=informative), ["mean"], HEAD_CFG, n_boot=100, log=lambda m: None)
        f = tmp_path / f"run{i}" / "probe_results.json"
        f.parent.mkdir()
        probe = {"random_init": not informative, "pretrain": {"checkpoint": f"checkpoints/run{i}/ConvEncoder_1.pth"}}
        f.write_text(json.dumps({"probe": probe, "results": {"conditions": {"clean": res}}}, default=str))
        files.append(str(f))
    out = tmp_path / "cmp.json"
    r = subprocess.run([os.sys.executable, str(SCRIPTS / "compare_probes.py"), *files, "--null", "--n-boot", "300", "--json", str(out)],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "null band" in r.stdout and "candidate - null mean (paired)" in r.stdout
    rows = json.loads(out.read_text())
    ridge = next(x for x in rows if x["method"] == "ridge")
    assert ridge["candidate_minus_null_mean"]["ci_low"][2] > 0          # an informative encoder is clearly above the null
    assert len(ridge["differences"]) == 2 and len(ridge["null_band"]["mean"]) == 2


def test_list_options_do_not_swallow_config_overrides():
    """`--noise 0 1.0 key=value` (a list option) once took the override for a noise level and nothing was launched."""
    parser = PR.build_parser()
    args = parser.parse_intermixed_args(["cfg.yaml", "--seed", "43", "--noise", "0,1.0", "wandb.tags=[probe]", "--poolings", "mean,grid2", "ft.num_epochs=5"])
    assert args.noise == [0.0, 1.0] and args.poolings == ["mean", "grid2"] and args.seed == 43
    assert args.config == "cfg.yaml" and args.overrides == ["wandb.tags=[probe]", "ft.num_epochs=5"]
    assert parser.parse_intermixed_args(["cfg.yaml", "--noise", "0"]).noise == [0.0]
    for bad in (["--noise", "wandb.tags=[x]"], ["--noise", "-1"], ["--poolings", "max"]):
        with pytest.raises(SystemExit):
            parser.parse_intermixed_args(["cfg.yaml", *bad])


# ---------------------------------------------------------------- no-encoder baseline on raw input statistics

class _FakeWindows(torch.utils.data.Dataset):
    """Stands in for WellDatasetForJEPA: clips whose per-channel amplitude encodes (alpha, zeta)."""
    built = 0

    def __init__(self, split, noise_std):
        type(self).built += 1
        g = torch.Generator().manual_seed({"train": 1, "valid": 2, "test": 3}[split])
        self.items, self.index = [], []
        for alpha in (-1.0, -2.0, -3.0, -4.0, -5.0):
            for zeta in (1.0, 5.0, 9.0, 13.0, 17.0):
                for obj in range(2 if split == "train" else 1):
                    for t0 in range(3):
                        amp = torch.tensor([-alpha, zeta / 4.0, 1.0])[:, None, None, None] * (1 + 0.02 * torch.randn(3, 1, 1, 1, generator=g))
                        self.items.append((amp * torch.randn(3, 4, 8, 8, generator=g) + noise_std, torch.tensor([alpha, zeta])))
                        self.index.append((f"am_{alpha}_{zeta}.hdf5", obj, t0))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return {"context": self.items[i][0], "target": self.items[i][0], "physical_params": self.items[i][1]}


def test_raw_statistics_baseline_is_computed_once_per_condition_and_reads_amplitudes(tmp_path, monkeypatch):
    monkeypatch.setenv("THE_WELL_DATA_DIR", str(tmp_path / "well"))
    for split in ("train", "valid", "test"):
        d = tmp_path / "well" / "active_matter" / "data" / split
        d.mkdir(parents=True)
        (d / "a.hdf5").write_bytes(b"x")
    _FakeWindows.built = 0
    monkeypatch.setattr(PR, "get_dataset", lambda name, num_frames, split, resolution, offset, noise_std: _FakeWindows(split, noise_std))
    real_loader = torch.utils.data.DataLoader
    monkeypatch.setattr(torch.utils.data, "DataLoader", lambda ds, **kw: real_loader(ds, **{**kw, "num_workers": 0}))

    p = make_probe(tiny_cfg(tmp_path))
    res = p.evaluate_raw_statistics(0.0)
    assert _FakeWindows.built == 3 and res["cache"]["hit"] is False and res["dim"] == 3 * 2 * 3      # 3 channels: mean, std; x, log, square
    ridge = res["poolings"]["mean"]["ridge"]["test"]
    assert ridge["alpha"]["r2"] > 0.9 and ridge["zeta"]["r2"] > 0.9 and ridge["n_trajectories"] == 12   # development mode: the reporting half of the 25 valid trajectories
    assert len(res["input_channel_std_mean"]) == 3 and res["heldout_combinations"]["poolings"]["mean"]["ridge"]["test"]["mean"]["r2"] > 0.5

    other_encoder = make_probe(tiny_cfg(tmp_path))
    other_encoder.seed = 7                                   # clean inputs: independent of encoder and seed
    again = other_encoder.evaluate_raw_statistics(0.0)
    assert _FakeWindows.built == 3 and again["cache"]["hit"] is True
    assert again["poolings"]["mean"]["ridge"]["test"]["alpha"]["r2"] == pytest.approx(ridge["alpha"]["r2"], abs=1e-9)
    p.evaluate_raw_statistics(1.0)                           # another noise condition: its own cache
    assert _FakeWindows.built == 6

    rows = PR.results_rows({"conditions": {"clean": {"raw_statistics": res, "poolings": {}, "sgd_head": {}, "primary_pooling": "-"}}, "upstream_head": None})
    assert [r["method"] for r in rows if r["evaluation"] == "test"] == ["ridge, raw input statistics (no encoder)", "knn, raw input statistics (no encoder)"]
    assert any(r["evaluation"] == "held-out combinations" for r in rows)


def test_raw_statistic_features():
    stats = torch.tensor([[1.0, -2.0, 0.5, 3.0]])
    f = PR.raw_statistic_features(stats)
    assert f.shape == (1, 12) and torch.allclose(f[0, :4], stats[0].double())
    assert torch.allclose(f[0, 4:8], torch.log(stats[0].double().abs() + 1e-8)) and torch.allclose(f[0, 8:], stats[0].double() ** 2)


def test_development_view_keeps_test_files_out():
    data = synthetic_data()
    for split in ("valid", "test"):   # 2 trajectories per combination in valid, so both halves cover every combination
        data[split] = {k: np.concatenate([v, v]) for k, v in data[split].items()}
        data[split]["traj"] = np.array([f"{t}{'#b' if i >= len(data[split]['traj']) // 2 else ''}" for i, t in enumerate(data[split]["traj"])])
    view = PR.development_view(data, seed=0)
    assert view["train"] is data["train"]
    sel, rep = set(view["valid"]["traj"].tolist()), set(view["test"]["traj"].tolist())
    assert sel and rep and not sel & rep and sel | rep == set(data["valid"]["traj"].tolist())   # a split of valid
    assert not any(t.startswith("test/") for t in sel | rep)                                     # test files unused
    assert {tuple(p) for p in view["valid"]["params"].tolist()} == {tuple(p) for p in view["test"]["params"].tolist()}
    assert PR.development_view(data, seed=0)["test"]["traj"].tolist() == view["test"]["traj"].tolist()   # fixed by the seed

    res = PR.evaluate_probes(view, ["mean"], HEAD_CFG, n_boot=50, log=lambda m: None, heldout_splits=("train", "valid", "test"))
    assert res["poolings"]["mean"]["ridge"]["test"]["mean"]["r2"] > 0.7
    rows = PR.results_rows({"conditions": {"clean": res}, "upstream_head": None, "report_split": "valid-half"})
    assert {r["evaluation"] for r in rows} == {"valid-half", "held-out combinations"}


def test_probe_takes_the_encoder_shape_from_the_run_config(tmp_path):
    from omegaconf import OmegaConf
    from preventing_collapse.probe import adopt_encoder_shape
    make = lambda: OmegaConf.create({"model": {"dims": [16, 32, 64, 128, 128], "num_res_blocks": [3, 3, 3, 9, 3]},
                                     "dataset": {"num_frames": 4}})
    ckpt = tmp_path / "ConvEncoder_29.pth"
    assert adopt_encoder_shape(make(), ckpt) == []                      # no saved config: nothing changes
    (tmp_path / "config.yaml").write_text("model:\n  dims: [24, 48, 96, 192, 192]\n  num_res_blocks: [3, 3, 3, 9, 3]\n"
                                          "dataset:\n  num_frames: 16\n")
    cfg = make()
    lines = adopt_encoder_shape(cfg, ckpt)
    assert list(cfg.model.dims) == [24, 48, 96, 192, 192] and cfg.dataset.num_frames == 16 and len(lines) == 2
    cfg = make()
    adopt_encoder_shape(cfg, ckpt, overrides=["dataset.num_frames=4"])   # an explicit override wins
    assert cfg.dataset.num_frames == 4 and list(cfg.model.dims) == [24, 48, 96, 192, 192]
