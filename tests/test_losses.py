"""InfoNCE / AnInfoNCE, Barlow Twins, BYOL and the SVReg additions: the values they compute."""
import math

import pytest
import torch
import torch.nn.functional as F

import toy
from physics_jepa.utils.hydra import compose
from preventing_collapse.ema import EmaTargetMixin
from preventing_collapse.losses import BarlowTwinsLoss, ByolLoss, InfoNCELoss, build_loss, to_rows
from preventing_collapse.svreg import SVRegLoss


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def as_5d(rows):
    return rows[:, :, None, None, None]


def maps(b=8, c=16, hw=5, seed=0, noise=0.1):
    g = gen(seed)
    target = torch.randn(b, c, 1, hw, hw, generator=g)
    return target + noise * torch.randn(b, c, 1, hw, hw, generator=g), target


# ---------------------------------------------------------------- InfoNCE

def test_infonce_is_the_cross_entropy_of_cosine_logits():
    pred, target = maps()
    out = InfoNCELoss(temperature=0.3, level="pooled", symmetric=False, coeff=2.0, sim_coeff=3.0)(pred, target)
    a, b = F.normalize(pred.flatten(2).mean(-1), dim=1), F.normalize(target.flatten(2).mean(-1), dim=1)
    expected = F.cross_entropy(a @ b.T / 0.3, torch.arange(8))
    assert out["infonce_loss"].item() == pytest.approx(expected.item(), rel=1e-5)
    assert out["loss"].item() == pytest.approx(3.0 * F.mse_loss(pred, target).item() + 2.0 * expected.item(), rel=1e-5)
    assert out["infonce_rows"].item() == 8


@pytest.mark.parametrize("level,stats,dim", [("pooled", "mean", 16), ("pooled", "meanstd", 32), ("tokens", "mean", 16)])
def test_aninfonce_starts_equal_to_infonce(level, stats, dim):
    pred, target = maps()
    kw = dict(temperature=0.2, level=level, pooled_stats=stats)
    plain = InfoNCELoss(**kw)(pred, target)["infonce_loss"]
    aniso = InfoNCELoss(anisotropic=True, dim=dim, **kw)(pred, target)
    assert aniso["infonce_loss"].item() == pytest.approx(plain.item(), rel=1e-4)
    assert aniso["lambda_mean"].item() == pytest.approx(1 / (2 * 0.2))


def test_infonce_of_collapsed_rows_is_log_n():
    z = torch.full((8, 16, 1, 3, 3), 0.5)
    out = InfoNCELoss(level="pooled")(z, z)
    assert out["infonce_loss"].item() == pytest.approx(math.log(8), rel=1e-5)


def test_aninfonce_lambda_is_trained_and_token_rows_are_capped():
    pred, target = maps(hw=6)
    loss = InfoNCELoss(level="tokens", anisotropic=True, dim=16, max_rows=100)
    out = loss(pred.requires_grad_(), target)
    out["loss"].backward()
    assert out["infonce_rows"].item() == 100
    assert loss.log_lambda.grad is not None and loss.log_lambda.grad.abs().sum() > 0
    assert [n for n, _ in loss.named_parameters()] == ["log_lambda"]


# ---------------------------------------------------------------- Barlow Twins

def test_barlow_is_zero_for_identical_decorrelated_rows_and_full_for_dead_columns():
    q = torch.linalg.qr(torch.randn(4000, 8, generator=gen()))[0]
    z = as_5d((q - q.mean(0)) * 7.0)
    z = as_5d(torch.linalg.qr(z.flatten(1) - z.flatten(1).mean(0))[0] * 3.0)  # exactly decorrelated after centring
    out = BarlowTwinsLoss(level="tokens", eps=1e-12)(z, z)
    assert out["bt_on_diag"].item() < 1e-6 and out["bt_off_diag"].item() < 1e-6
    dead = torch.full((4, 8, 1, 3, 3), 0.3)
    out = BarlowTwinsLoss(level="tokens")(dead, dead)
    assert out["bt_on_diag"].item() == pytest.approx(1.0)
    assert out["bt_std"].item() < 1e-6


def test_barlow_penalises_redundant_columns():
    base = torch.randn(5000, 1, generator=gen())
    z = as_5d(base.repeat(1, 4))  # four copies of one variable: c is all ones
    out = BarlowTwinsLoss(level="tokens", offdiag_coeff=1.0)(z, z)
    assert out["bt_on_diag"].item() < 1e-3
    assert out["bt_off_diag"].item() == pytest.approx(3.0, rel=1e-2)  # 12 off-diagonal ones / 4


# ---------------------------------------------------------------- BYOL

def test_byol_is_scale_free_and_sends_no_gradient_to_the_target():
    pred, target = maps()
    target.requires_grad_()
    out = ByolLoss()(5.0 * target.detach().clone().requires_grad_(), target)
    assert out["byol_loss"].item() == pytest.approx(0.0, abs=1e-5)
    pred.requires_grad_()
    out = ByolLoss()(pred, target)
    out["loss"].backward()
    assert target.grad is None and pred.grad.abs().sum() > 0
    assert out["byol_loss"].item() == pytest.approx(2 - 2 * F.cosine_similarity(pred, target, dim=1).mean().item(), rel=1e-5)
    assert ByolLoss.needs_ema_target


class _Sched:
    idx = 0


class _EmaHost(EmaTargetMixin):
    def __init__(self):
        self.online, self.target = torch.nn.Linear(3, 3), torch.nn.Linear(3, 3)
        self._ema = {"online": self.online, "target": self.target, "base": 0.9, "schedule": "cosine",
                     "accum": 1, "total": 10, "updates": 0}


def test_ema_update_follows_the_cosine_schedule():
    host = _EmaHost()
    before, online = host.target.weight.detach().clone(), host.online.weight.detach().clone()
    tau = host.ema_update()
    assert tau == pytest.approx(0.9)
    assert torch.allclose(host.target.weight, 0.9 * before + 0.1 * online, atol=1e-6)
    host._ema["updates"] = 10
    assert host.ema_rate() == pytest.approx(1.0)
    host._ema["schedule"] = "constant"
    assert host.ema_rate() == pytest.approx(0.9)


# ---------------------------------------------------------------- SVReg additions

def test_few_large_directions_pass_random_slices_but_not_principal_directions():
    """The failure of the first SVReg screens, in 16 dimensions: rank 2, large scale."""
    g = gen()
    basis = torch.linalg.qr(torch.randn(16, 2, generator=g))[0]
    rows = as_5d(40.0 * torch.randn(4000, 2, generator=g) @ basis.T)
    random = SVRegLoss(level="tokens", directions="random", apply_to="target")(rows, rows)["svreg_loss"].item()
    eig = SVRegLoss(level="tokens", directions="eig", apply_to="target")(rows, rows)["svreg_loss"].item()
    assert random < 0.02                      # nearly every random direction sees std > 1
    assert eig == pytest.approx(14 / 16 * (1 - 1e-4 ** 0.5) ** 2, rel=1e-3)   # 14 of 16 directions are empty


def test_eig_uses_n_minus_one_directions_for_few_rows_and_is_differentiable():
    rows = as_5d(3.0 * torch.randn(8, 32, generator=gen())).requires_grad_()
    loss = SVRegLoss(level="pooled", directions="eig", apply_to="target")
    x = rows.flatten(1) - rows.flatten(1).mean(0)
    assert loss.principal_directions(x).shape == (32, 7)
    out = loss(rows, rows)
    assert out["svreg_loss"].item() == 0.0    # 7 principal stds of 8 wide Gaussian rows are all far above 1
    small = (0.01 * rows.detach()).requires_grad_()
    out = loss(small, small)
    out["loss"].backward()
    assert out["svreg_loss"].item() > 0.5 and small.grad.abs().sum() > 0


def test_meanstd_rows_and_vicreg_terms():
    pred, target = maps(c=8)
    loss = SVRegLoss(level="pooled", pooled_stats="meanstd", directions="eig", vicreg_std_coeff=40.0, vicreg_cov_coeff=2.0)
    assert loss.level_rows(target, "pooled").shape == (8, 16)
    assert torch.allclose(loss.level_rows(target, "pooled"), to_rows(target, "pooled", "meanstd"))
    out = loss(pred, target)
    assert {"std_loss", "cov_loss", "svreg_loss_pooled"} <= set(out)
    expected = 2.0 * out["repr_loss"] + 10.0 * out["svreg_loss"] + 40.0 * out["std_loss"] + 2.0 * out["cov_loss"]
    assert out["loss"].item() == pytest.approx(expected.item(), rel=1e-5)
    plain = SVRegLoss(level="pooled")(pred, target)
    assert "std_loss" not in plain


# ---------------------------------------------------------------- configs

@pytest.mark.parametrize("name,loss,cls", [("infonce", "infonce", InfoNCELoss), ("barlow", "barlow", BarlowTwinsLoss),
                                           ("byol", "byol", ByolLoss)])
def test_configs_build_their_loss(name, loss, cls):
    cfg = compose(str(toy.REPO / "configs" / f"train_activematter_{name}.yaml"), [])
    assert cfg.model.loss == loss
    assert isinstance(build_loss(loss, cfg.train, seed=cfg.seed, embed_dim=cfg.model.dims[-1]), cls)


def test_anisotropic_config_sizes_lambda_from_the_row_width():
    cfg = compose(str(toy.REPO / "configs" / "train_activematter_infonce.yaml"), ["train.infonce.anisotropic=true"])
    loss = build_loss("infonce", cfg.train, seed=0, embed_dim=cfg.model.dims[-1])
    assert loss.log_lambda.shape == (2 * cfg.model.dims[-1],)   # meanstd rows


def test_svreg_clip_and_conjoint_configs():
    cfg = compose(str(toy.REPO / "configs" / "train_activematter_svreg_clip.yaml"), [])
    loss = SVRegLoss(sim_coeff=cfg.train.sim_coeff, seed=cfg.seed, **dict(cfg.train.svreg))
    assert loss.directions == "eig" and loss.vicreg_std_coeff == 40.0 and cfg.train.batch_size == 32
    cfg = compose(str(toy.REPO / "configs" / "train_activematter_conjoint.yaml"), [])
    assert cfg.model.loss == "two_scale" and list(cfg.model.dims) == [24, 48, 96, 192, 192]
    assert cfg.train.lie_aug.enabled and cfg.train.batch_size == 32


# ---------------------------------------------------------------- EMA target through the mixin

class _Perf:
    compile = False
    amp_dtype = None


class _Base:
    """The parts of PerfMixin / Trainer that EmaTargetMixin calls."""
    perf = _Perf()

    def __init__(self, loss_fn, epochs=2, batches=6, accum=2):
        self.loss_fn, self.accum = loss_fn, accum
        self.train_cfg = type("C", (), {"num_epochs": epochs})()
        self.train_loader = range(batches)
        self.tracker = type("T", (), {"_probe": None})()
        self.steps_seen = []

    def set_up_gradient_accumulation(self):
        return self.accum

    def get_model_components(self):
        return [toy.Enc(toy.DIM, toy.EMB), toy.Pred(toy.EMB, toy.EMB)], self.loss_fn

    def on_train_start(self, *a):
        return 0

    def on_step_end(self, epoch, i):
        self.steps_seen.append(i)

    def scale_loss_for_backward(self, loss_dict):
        return loss_dict

    def pred_fn(self, batch, components, loss_fn):
        return "upstream", {}


class _Host(EmaTargetMixin, _Base):
    pass


def _batch():
    g = gen(3)
    return {"context": torch.randn(4, toy.DIM, generator=g), "target": torch.randn(4, toy.DIM, generator=g)}


def test_ema_mixin_is_inert_for_other_losses():
    host = _Host(loss_fn=lambda p, t: {})
    components, _ = host.get_model_components()
    assert host._ema is None and not hasattr(components[1], "target_encoder")
    assert host.pred_fn(_batch(), components, None)[0] == "upstream"
    host.on_step_end(0, 0)
    assert host.steps_seen == [0]


def test_ema_target_rides_on_the_predictor_and_follows_the_encoder():
    class Loss5d(ByolLoss):  # toy embeddings are (B, C), (B, C, 1) after pred_fn: add the two map axes
        def forward(self, pred, target):
            return super().forward(pred[..., None, None], target[..., None, None])

    host = _Host(loss_fn=Loss5d(ema_base=0.5, ema_schedule="constant"))
    (encoder, predictor), loss_fn = host.get_model_components()
    target = predictor.target_encoder
    assert all(not p.requires_grad for p in target.parameters())
    assert any(k.startswith("target_encoder.") for k in predictor.state_dict())   # saved and resumed with the predictor
    assert torch.equal(target.weight, encoder.weight)
    host.on_train_start([encoder, predictor], None, None, None, 2)

    pred, out = host.pred_fn(_batch(), [encoder, predictor], loss_fn)
    out["loss"].backward()
    assert encoder.weight.grad.abs().sum() > 0 and target.weight.grad is None

    with torch.no_grad():
        encoder.weight.add_(1.0)
    before = target.weight.clone()
    host.on_step_end(0, 1)                       # not an optimizer step (accumulation of 2)
    assert torch.equal(target.weight, before)
    host.on_step_end(0, 2)                       # optimizer step
    assert torch.allclose(target.weight, 0.5 * before + 0.5 * encoder.weight, atol=1e-6)
    assert host.steps_seen == [1, 2]
    _, out = host.pred_fn(_batch(), [encoder, predictor], loss_fn)
    assert out["ema_rate"].item() == pytest.approx(0.5)
