"""SVReg loss: the value it computes, where its randomness comes from, and how the trainer reaches it."""
import pytest
import torch
from omegaconf import OmegaConf

import toy
from physics_jepa import train as current
from physics_jepa.utils.hydra import compose
from preventing_collapse import resume as R
from preventing_collapse import svreg as S
from preventing_collapse.svreg import SVRegLoss
from preventing_collapse.tracking import RunTracker

CONFIG = toy.REPO / "configs" / "train_activematter_svreg.yaml"
EPS = 1e-4


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def as_5d(rows):
    """(N, C) rows -> (N, C, 1, 1, 1): tokens and pooled rows are then the same thing."""
    return rows[:, :, None, None, None]


def reg(z, **kw):
    """Unweighted R of `z` alone (target branch)."""
    kw.setdefault("apply_to", "target")
    return SVRegLoss(**kw)(z, z)["svreg_loss"]


# ---------------------------------------------------------------- value of R

@pytest.mark.parametrize("directions", ["random", "axes"])
def test_no_penalty_for_isotropic_rows_above_the_floor(directions):
    z = as_5d(1.3 * torch.randn(20000, 16, generator=gen()))
    out = SVRegLoss(level="tokens", directions=directions, apply_to="target")(z, z)
    assert out["svreg_loss"].item() == 0.0
    assert out["svreg_std_tokens"].item() == pytest.approx(1.3, rel=0.02)


def test_unit_std_rows_are_penalized_only_by_estimation_noise():
    z = as_5d(torch.randn(20000, 16, generator=gen()))
    assert reg(z, level="tokens").item() < 1e-4  # (1 - std)^2 with std = 1 +- ~0.005


@pytest.mark.parametrize("level", ["tokens", "pooled", "both"])
@pytest.mark.parametrize("directions", ["random", "axes"])
@pytest.mark.parametrize("target_std", [1.0, 2.0])
def test_constant_rows_get_the_full_penalty(level, directions, target_std):
    z = torch.full((4, 8, 2, 3, 3), 0.7)
    out = SVRegLoss(level=level, directions=directions, target_std=target_std, apply_to="both")(z, z)
    full = (target_std - EPS ** 0.5) ** 2  # target^2 up to eps
    n_levels = 2 if level == "both" else 1
    assert out["svreg_loss"].item() == pytest.approx(n_levels * full, rel=1e-5)
    for name in (["tokens", "pooled"] if level == "both" else [level]):
        assert out[f"svreg_loss_{name}"].item() == pytest.approx(full, rel=1e-5)
        assert out[f"svreg_std_{name}"].item() < 1e-6  # the diagnostic has no eps (0 up to rounding of the mean)


def test_axes_is_the_elementwise_squared_hinge():
    rows = torch.tensor([[0.0, 0.0, 5.0], [1.0, 0.0, 5.0], [0.0, 4.0, 5.0], [1.0, 4.0, 5.0]])
    # unbiased variances: 1/3, 16/3, 0
    std = torch.sqrt(torch.tensor([1 / 3, 16 / 3, 0.0]) + EPS)
    expected = torch.relu(1.0 - std).square().mean()
    assert expected.item() == pytest.approx(((1 - (1 / 3 + EPS) ** 0.5) ** 2 + 0 + (1 - 0.01) ** 2) / 3)
    out = SVRegLoss(level="tokens", directions="axes", apply_to="target")(as_5d(rows), as_5d(rows))
    assert out["svreg_loss"].item() == pytest.approx(expected.item(), rel=1e-6)
    assert out["svreg_std_tokens"].item() == pytest.approx(((1 / 3) ** 0.5 + (16 / 3) ** 0.5) / 3, rel=1e-6)


def test_random_directions_match_a_direct_computation():
    rows = 0.5 * torch.randn(64, 8, generator=gen(1))
    loss = SVRegLoss(level="tokens", num_directions=32, seed=5, apply_to="target")
    u = torch.randn(8, 32, generator=gen(5))
    u = u / u.norm(dim=0)
    expected = torch.relu(1.0 - torch.sqrt((rows @ u).var(dim=0, unbiased=True) + EPS)).square().mean()
    assert loss(as_5d(rows), as_5d(rows))["svreg_loss"].item() == pytest.approx(expected.item(), rel=1e-5)


def test_duplicated_coordinates_are_seen_by_random_directions_but_not_by_axes():
    """Rank 1 with a large std on every coordinate: the element-wise floor is satisfied, the directional one is not."""
    a = 3.0 * torch.randn(5000, 1, generator=gen())
    z = as_5d(torch.cat([a, a], dim=1))  # two coordinates that are copies of each other
    assert reg(z, level="tokens", directions="axes").item() == 0.0
    # along u = (cos t, sin t) the std is 3 * |cos t + sin t|: below 1 for a set of directions of
    # measure ~0.15, with a mean squared deficit of ~0.05
    random = reg(z, level="tokens", directions="random", num_directions=4096).item()
    assert 0.03 < random < 0.08


def test_pooled_sees_identical_sample_means_that_tokens_do_not():
    """Tokens vary within every sample but every sample has the same mean: the failure we saw with VICReg."""
    tokens = 2.0 * torch.randn(8, 16, 2, 7, 7, generator=gen())
    z = tokens - tokens.mean(dim=(2, 3, 4), keepdim=True) + 0.3
    out = {level: SVRegLoss(level=level, apply_to="target")(z, z) for level in ("tokens", "pooled", "both")}
    assert out["tokens"]["svreg_loss"].item() == 0.0
    assert out["tokens"]["svreg_std_tokens"].item() > 1.5
    assert out["pooled"]["svreg_loss"].item() == pytest.approx((1 - EPS ** 0.5) ** 2, rel=1e-3)
    assert out["pooled"]["svreg_std_pooled"].item() < 1e-6
    both = SVRegLoss(level="both", apply_to="target", token_weight=3.0, pooled_weight=0.5)(z, z)
    assert both["svreg_loss"].item() == pytest.approx(0.5 * out["pooled"]["svreg_loss"].item(), rel=1e-5)
    assert both["svreg_loss_pooled"].item() == pytest.approx(out["pooled"]["svreg_loss"].item(), rel=1e-5)


def test_total_and_branch_selection():
    pred = as_5d(0.1 * torch.randn(32, 8, generator=gen(1)))
    target = as_5d(0.5 * torch.randn(32, 8, generator=gen(2)))
    kw = dict(level="tokens", directions="axes", sim_coeff=2.0, coeff=7.0)
    out = {a: SVRegLoss(apply_to=a, **kw)(pred, target) for a in ("pred", "target", "both")}
    assert out["pred"]["svreg_loss"].item() > out["target"]["svreg_loss"].item() > 0
    mean = (out["pred"]["svreg_loss"] + out["target"]["svreg_loss"]) / 2
    assert out["both"]["svreg_loss"].item() == pytest.approx(mean.item(), rel=1e-6)
    mse = torch.nn.functional.mse_loss(pred, target)
    for o in out.values():
        assert o["repr_loss"].item() == pytest.approx(mse.item(), rel=1e-6)
        assert o["loss"].item() == pytest.approx((2.0 * o["repr_loss"] + 7.0 * o["svreg_loss"]).item(), rel=1e-6)


# ---------------------------------------------------------------- gradient

@pytest.mark.parametrize("directions", ["random", "axes"])
def test_gradient_at_exact_collapse_is_finite(directions):
    """Exact collapse is a stationary point of any function of the variance (the centered rows are 0):
    eps makes the gradient 0 there instead of 0 * inf = nan. What pushes out of it is tested below."""
    z = torch.full((8, 6, 1, 2, 2), 0.3, requires_grad=True)
    SVRegLoss(level="both", directions=directions)(z, z.detach())["loss"].backward()
    assert torch.isfinite(z.grad).all()
    assert z.grad.abs().max().item() < 1e-10  # 0 up to rounding of the mean


@pytest.mark.parametrize("level", ["tokens", "pooled", "both"])
@pytest.mark.parametrize("directions", ["random", "axes"])
def test_gradient_near_collapse_points_toward_more_spread(level, directions):
    z = (0.3 + 1e-3 * torch.randn(8, 6, 1, 2, 2, generator=gen())).requires_grad_()
    loss = SVRegLoss(level=level, directions=directions, apply_to="target", sim_coeff=0.0)
    before = loss(z, z)
    before["loss"].backward()
    assert torch.isfinite(z.grad).all() and z.grad.abs().max().item() > 0
    with torch.no_grad():
        after = loss(z - 0.1 * z.grad, z - 0.1 * z.grad)
        reference = loss(z, z)  # same (validation) directions as `after`
    for name in (["tokens", "pooled"] if level == "both" else [level]):
        assert after[f"svreg_std_{name}"].item() > 1.05 * reference[f"svreg_std_{name}"].item()
    assert after["svreg_loss"].item() < reference["svreg_loss"].item()


def test_no_stop_gradient_on_either_branch():
    pred = (0.1 * torch.randn(8, 6, 1, 2, 2, generator=gen(1))).requires_grad_()
    target = (0.1 * torch.randn(8, 6, 1, 2, 2, generator=gen(2))).requires_grad_()
    SVRegLoss(sim_coeff=0.0)(pred, target)["loss"].backward()
    assert pred.grad.abs().max().item() > 0 and target.grad.abs().max().item() > 0


# ---------------------------------------------------------------- randomness

def test_directions_are_unit_vectors_from_the_module_generator():
    loss = SVRegLoss(num_directions=64, seed=3)
    u = loss.sample_directions(128, torch.device("cpu"))
    assert u.shape == (128, 64)
    assert torch.allclose(u.norm(dim=0), torch.ones(64), atol=1e-6)
    assert SVRegLoss(directions="axes").sample_directions(128, torch.device("cpu")) is None


def test_training_calls_redraw_and_validation_calls_do_not():
    z = as_5d(0.5 * torch.randn(64, 8, generator=gen()))
    value = lambda loss: loss(z, z)["svreg_loss"].item()

    a, b = SVRegLoss(level="tokens", seed=11), SVRegLoss(level="tokens", seed=11)
    train_a = [value(a) for _ in range(3)]
    assert len(set(train_a)) == 3                     # new directions on every training call
    assert train_a == [value(b) for _ in range(3)]    # same seed, same stream
    assert value(SVRegLoss(level="tokens", seed=12)) != train_a[0]

    # validation: identical directions on every call, and the training stream does not move
    with torch.no_grad():
        val = [value(a) for _ in range(3)]
        assert len(set(val)) == 1
        assert value(SVRegLoss(level="tokens", seed=99)) == val[0]  # independent of the training seed
    assert value(a) == value(b)


def test_pred_and_target_share_the_directions_of_a_call():
    z = as_5d(0.5 * torch.randn(64, 8, generator=gen()))
    loss = SVRegLoss(level="tokens", seed=4, apply_to="both")
    reference = SVRegLoss(level="tokens", seed=4, apply_to="target")
    assert loss(z, z.clone())["svreg_loss"].item() == pytest.approx(reference(z, z)["svreg_loss"].item(), rel=1e-6)


def test_global_rng_is_untouched():
    z = torch.randn(8, 6, 2, 3, 3)
    torch.manual_seed(123)
    state = torch.get_rng_state()
    loss = SVRegLoss(level="both")
    loss(z, z)
    with torch.no_grad():
        loss(z, z)
    assert torch.equal(torch.get_rng_state(), state)


# ---------------------------------------------------------------- interface

def test_rejects_bad_input_and_settings():
    z = torch.randn(1, 6, 2, 3, 3)
    SVRegLoss(level="tokens")(z, z)  # one sample is enough for tokens
    with pytest.raises(ValueError, match="at least 2 rows"):
        SVRegLoss(level="pooled")(z, z)
    with pytest.raises(ValueError, match="shape"):
        SVRegLoss()(torch.randn(4, 6), torch.randn(4, 6))
    for bad in (dict(level="token"), dict(directions="axis"), dict(apply_to="x"), dict(num_directions=0),
                dict(eps=0.0), dict(target_std=-1.0), dict(coeff=float("nan"))):
        with pytest.raises(ValueError, match="svreg"):
            SVRegLoss(**bad)


def test_statistics_are_fp32_under_autocast():
    z = (0.5 * torch.randn(8, 6, 2, 3, 3, generator=gen())).to(torch.bfloat16)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = SVRegLoss(level="both")(z, z)
    assert all(v.dtype == torch.float32 for v in out.values())


def test_one_optimizer_step_of_a_tiny_encoder():
    torch.manual_seed(0)
    encoder = torch.nn.Conv3d(2, 6, kernel_size=3, padding=1)
    predictor = torch.nn.Conv3d(6, 6, kernel_size=1)
    params = list(encoder.parameters()) + list(predictor.parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-2)
    loss_fn = SVRegLoss(level="both")
    ctx, tgt = torch.randn(8, 2, 2, 6, 6), torch.randn(8, 2, 2, 6, 6)
    before = [p.detach().clone() for p in params]
    out = loss_fn(predictor(encoder(ctx)), encoder(tgt))
    assert set(out) == {"loss", "repr_loss", "svreg_loss", "svreg_loss_tokens", "svreg_loss_pooled",
                        "svreg_std_tokens", "svreg_std_pooled"}
    # what the loop does with every entry: detach, stack, mean, item
    assert all(v.ndim == 0 and torch.isfinite(v) for v in out.values())
    assert not out["svreg_std_tokens"].requires_grad and not out["svreg_std_pooled"].requires_grad
    out["loss"].backward()
    optimizer.step()
    assert all(torch.isfinite(p).all() for p in params)
    assert all(not torch.equal(p, b) for p, b in zip(params, before))


def test_runs_through_the_real_training_and_validation_loop(tmp_path):
    """Upstream's loop logs every entry of the dict (detach / stack / mean) for train and val."""
    trainer = toy.make_toy_trainer_class(current.Trainer)(toy.toy_cfg(tmp_path, num_epochs=2, save_every=100))
    trainer.tracker = RunTracker(None)
    loss_fn = SVRegLoss(level="both", num_directions=16)
    reported = []
    trainer.on_epoch_end = lambda epoch: reported.append(epoch)
    toy.seed_all(0)
    components = [toy.Enc(toy.DIM, toy.EMB), toy.Pred(toy.EMB, toy.EMB)]
    optimizer = torch.optim.AdamW([p for c in components for p in c.parameters()], lr=1e-2)
    val = []
    original_val = trainer.val
    trainer.val = lambda *a: val.append(original_val(*a)) or val[-1]
    trainer.training_loop(components, lambda p, t: loss_fn(as_5d(p), as_5d(t)), optimizer, "toy")
    assert reported == [0, 1]
    for key in ("loss", "repr_loss", "svreg_loss", "svreg_loss_tokens", "svreg_loss_pooled",
                "svreg_std_tokens", "svreg_std_pooled"):
        assert all(isinstance(v[f"val/{key}"], float) for v in val)
    # validation used the fixed directions, so it did not consume the training stream:
    # 2 epochs x 8 training batches drawn so far
    fresh = SVRegLoss(level="both", num_directions=16)
    for _ in range(16):
        fresh.sample_directions(toy.EMB, torch.device("cpu"))
    assert torch.equal(loss_fn.sample_directions(toy.EMB, torch.device("cpu")),
                       fresh.sample_directions(toy.EMB, torch.device("cpu")))


# ---------------------------------------------------------------- config and selector

def test_config_inherits_the_reference_config_and_only_adds_svreg():
    cfg = OmegaConf.to_container(compose(str(CONFIG)))
    base = OmegaConf.to_container(compose(str(CONFIG.with_name("train_activematter_fall26.yaml"))))
    assert cfg["model"].pop("loss") == "svreg"
    assert cfg["train"].pop("svreg") == dict(
        coeff=10.0, level="pooled", token_weight=1.0, pooled_weight=1.0, num_directions=256,
        directions="random", target_std=1.0, eps=1e-4, apply_to="both", two_sided=False)
    assert (cfg["train"].pop("run_name"), base["train"].pop("run_name")) == ("svreg", "noise-std-1.0")
    assert (cfg.pop("seed"), base.pop("seed")) == (0, None)
    assert cfg == base


def test_config_values_are_the_constructor_defaults():
    cfg = compose(str(CONFIG))
    built, default = SVRegLoss(sim_coeff=cfg.train.sim_coeff, **dict(cfg.train.svreg)), SVRegLoss()
    assert built.extra_repr() == default.extra_repr()


def test_selector_builds_the_loss_from_the_config():
    small = ["model.dims=[4,8,8,8,8]", "model.num_res_blocks=[1,1,1,1,1]"]

    def build(overrides=()):
        trainer = object.__new__(current.Trainer)  # no dataset, no wandb
        trainer.cfg = compose(str(CONFIG), [*small, *overrides])
        trainer.train_cfg = trainer.cfg.train
        trainer.rank, trainer.world_size = "cpu", 1
        return trainer.get_model_components()

    (encoder, predictor), loss_fn = build(["seed=7", "train.svreg.level=both", "train.svreg.coeff=3", "train.sim_coeff=5"])
    assert isinstance(loss_fn, SVRegLoss)
    assert (loss_fn.seed, loss_fn.level, loss_fn.coeff, loss_fn.sim_coeff) == (7, "both", 3.0, 5.0)
    assert build()[1].seed == 0 and build(["seed=null"])[1].seed == 0
    assert not isinstance(build(["model.loss=null"])[1], SVRegLoss)  # other paths unchanged
    with pytest.raises(TypeError):
        build(["+train.svreg.not_a_setting=1"])


def test_svreg_settings_are_part_of_the_run_identity():
    a = compose(str(CONFIG))
    assert R.config_differences(a, compose(str(CONFIG))) == []
    for override in ("train.svreg.coeff=1", "train.svreg.level=tokens", "train.svreg.num_directions=64", "seed=1"):
        diffs = R.config_differences(a, compose(str(CONFIG), [override]))
        assert len(diffs) == 1 and diffs[0].startswith(override.split("=")[0])
    assert "svreg" in R.run_name_of(a)
    assert S.EVAL_SEED != a.seed


# ---------------------------------------------------------------- two_sided (local change after the 6-epoch screens)

def test_two_sided_penalizes_spread_above_the_target():
    z = as_5d(1.3 * torch.randn(20000, 16, generator=gen()))
    assert reg(z, level="tokens").item() == 0.0                                   # the floor is met
    assert reg(z, level="tokens", two_sided=True).item() == pytest.approx(0.09, rel=0.05)  # (1.3 - 1)^2


def test_two_sided_equals_the_floor_below_the_target():
    z = as_5d(0.5 * torch.randn(20000, 16, generator=gen()))
    assert reg(z, level="tokens", two_sided=True).item() == pytest.approx(reg(z, level="tokens").item(), rel=1e-6)


def test_two_sided_prefers_equal_spread_to_one_stretched_direction():
    """The failure of the screens: a floor is met by one long direction; two_sided is not."""
    iso = torch.randn(20000, 16, generator=gen())
    line = torch.randn(20000, 1, generator=gen(1)) * torch.full((1, 16), 1.0)  # rank 1, every coordinate std 1
    line = as_5d(8.0 * line)                                                     # projected std 8 * |sum u| >> 1 mostly
    assert reg(line, level="tokens").item() < 0.2
    assert reg(line, level="tokens", two_sided=True).item() > 5 * reg(as_5d(iso), level="tokens", two_sided=True).item() + 1.0


def test_two_sided_must_be_a_bool():
    with pytest.raises(ValueError):
        SVRegLoss(two_sided="yes")
