"""RankMe (Garrido et al. 2022) in preventing_collapse/repr_metrics.py, computed from running moments,
against the definition applied to the embedding matrix itself."""
import math

import pytest
import torch

from preventing_collapse import repr_metrics as M
from preventing_collapse import tracking as T

EPS = M.RANKME_EPS


def direct_rankme(z, centered=False, eps=EPS):
    """The paper's formula on the singular values of the (N, K) matrix."""
    z = z.double()
    if centered:
        z = z - z.mean(0, keepdim=True)
    s = torch.linalg.svdvals(z)
    p = s / s.sum() + eps
    return torch.exp(-(p * p.log()).sum()).item()


def rows(n, k, seed=0, mean=0.0, scales=None):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, k, generator=g, dtype=torch.float64)
    if scales is not None:
        z = z * torch.as_tensor(scales, dtype=torch.float64)
    return z + mean


@pytest.mark.parametrize("n, k, mean", [(200, 16, 0.0), (500, 32, 3.0), (64, 128, 0.5), (1000, 8, -2.0)])
def test_both_variants_agree_with_svdvals(n, k, mean):
    z = rows(n, k, seed=n + k, mean=mean, scales=torch.linspace(0.1, 3.0, k))
    s = M.stats(z)
    assert s["rankme"] == pytest.approx(direct_rankme(z), rel=1e-4)
    assert s["rankme_centered"] == pytest.approx(direct_rankme(z, centered=True), rel=1e-4)
    # the covariance alone gives the centred value; the uncentred one needs the raw second moments
    assert M.covariance_stats(torch.cov(z.T), n=n)["rankme_centered"] == pytest.approx(s["rankme_centered"], rel=1e-9)


def test_rankme_is_not_erank():
    """erank is the entropy of the covariance eigenvalues (squared singular values of the centred matrix)."""
    z = rows(400, 12, seed=1, scales=[5.0] + [1.0] * 11)
    s = M.stats(z)
    assert s["rankme_centered"] > s["erank"] + 0.5


def test_isotropic_gaussian_has_full_rank():
    k = 16
    s = M.stats(rows(50_000, k, seed=2))
    assert s["rankme"] == pytest.approx(k, rel=1e-2) and s["rankme_centered"] == pytest.approx(k, rel=1e-2)
    assert s["rankme"] <= k + 1e-3                                   # eps can lift it above K only by K * eps


def test_rank_one_matrix():
    g = torch.Generator().manual_seed(3)
    z = torch.outer(torch.randn(300, generator=g, dtype=torch.float64), torch.randn(10, generator=g, dtype=torch.float64))
    s = M.stats(z)
    assert s["rankme"] == pytest.approx(1.0, abs=1e-3) and s["rankme_centered"] == pytest.approx(1.0, abs=1e-3)


def test_constant_rows():
    # exactly representable: the covariance is exactly zero, the convention for an empty spectrum is 1.0
    s = M.stats(torch.ones(10, 3))
    assert s["rankme"] == pytest.approx(1.0, abs=1e-3)
    assert s["rankme_centered"] == 1.0
    # arbitrary values: the covariance is round-off noise, so the centred value is not meaningful
    # (std_mean ~ 0 says so), but it must stay a finite number inside [1, K]
    row = rows(1, 7, seed=4)
    s = M.stats(row.expand(50, 7).float())
    assert s["rankme"] == pytest.approx(1.0, abs=1e-3)
    assert math.isfinite(s["rankme_centered"]) and 1.0 - 1e-9 <= s["rankme_centered"] <= 7.0 + 1e-3
    assert s["std_mean"] < 1e-6


def test_all_zero_rows_give_one_and_no_nan():
    s = M.stats(torch.zeros(5, 4))
    assert s["rankme"] == 1.0 and s["rankme_centered"] == 1.0


@pytest.mark.parametrize("scale", [1e-3, 7.0, 1e4])
def test_invariant_to_global_scale(scale):
    z = rows(300, 20, seed=5, mean=1.0, scales=torch.linspace(0.2, 2.0, 20))
    a, b = M.stats(z), M.stats(z * scale)
    assert b["rankme"] == pytest.approx(a["rankme"], rel=1e-9)
    assert b["rankme_centered"] == pytest.approx(a["rankme_centered"], rel=1e-9)


def test_several_updates_equal_one_update_on_the_concatenation():
    z = rows(330, 24, seed=6, mean=0.7)
    pooled, once = M.Moments(), M.Moments()
    for chunk in z.split(64):                                        # last chunk is smaller
        pooled.update(chunk)
    once.update(z)
    a, b = pooled.stats(), once.stats()
    assert a.keys() == b.keys()
    for key in ("rankme", "rankme_centered", "erank", "pr"):
        assert a[key] == pytest.approx(b[key], rel=1e-9)
    assert a["rankme"] == pytest.approx(direct_rankme(z), rel=1e-4)


def test_fewer_rows_than_dimensions():
    n, k = 8, 128                                                    # one training batch of pooled vectors
    z = rows(n, k, seed=7, mean=0.3)
    s = M.stats(z)
    # min(N, K) singular values, as an SVD returns: the K - N zero eigenvalues of Z^T Z are dropped
    assert s["rankme"] == pytest.approx(direct_rankme(z), rel=1e-4)
    assert s["rankme_centered"] == pytest.approx(direct_rankme(z, centered=True), rel=1e-4)
    assert s["rankme"] <= n * 1.001 and s["rankme_centered"] <= (n - 1) * 1.001
    # without the row count all K eigenvalues enter: each zero one adds -eps log eps to the entropy
    without_n = M.covariance_stats(torch.cov(z.T))["rankme_centered"]
    assert without_n == pytest.approx(s["rankme_centered"], rel=1e-3) and without_n > s["rankme_centered"]


def test_too_few_rows_and_empty_moments():
    assert M.stats(torch.randn(1, 4)) == {}
    assert M.Moments().rankme() is None and M.Moments().stats() == {}


def test_reading_the_statistics_changes_nothing():
    """A pure read: no random numbers drawn, the moments and the input untouched, no graph kept."""
    z = rows(40, 6, seed=8).float().requires_grad_()
    before = z.detach().clone()
    m = M.Moments()
    m.update(z)
    s1, s2, n = m.s1.clone(), m.s2.clone(), m.n
    state = torch.random.get_rng_state()
    out = m.stats()
    assert torch.equal(torch.random.get_rng_state(), state)
    assert torch.equal(m.s1, s1) and torch.equal(m.s2, s2) and m.n == n
    assert torch.equal(z.detach(), before) and z.grad is None
    assert all(isinstance(v, float) for v in out.values())


def test_embedding_probe_logs_rankme_wherever_it_logs_erank():
    """Training tokens, validation tokens and validation pooled vectors all carry both variants."""
    torch.manual_seed(0)
    encoder, predictor = torch.nn.Conv2d(3, 8, 1), torch.nn.Conv2d(8, 8, 1)
    probe = T.EmbeddingProbe(encoder, predictor)

    def batch():
        x = torch.randn(4, 3, 5, 5)
        predictor(encoder(x))
        encoder(x + 1)        # order differs from JepaTrainer; only the keys matter here

    probe.capture_next = True
    batch()
    train = probe.train_metrics()
    encoder.eval(), predictor.eval()
    batch(), batch()
    val = probe.val_metrics()
    for metrics, prefixes in ((train, ["repr/train"]), (val, ["repr/val", "repr/val_pooled"])):
        eranks = [k for k in metrics if k.endswith("/erank")]
        assert eranks and {k.rsplit("/", 2)[0] for k in eranks} == set(prefixes)
        for k in eranks:
            base = k[: -len("erank")]
            assert math.isfinite(metrics[base + "rankme"]) and math.isfinite(metrics[base + "rankme_centered"])
            assert base + "pr" in metrics


def test_probe_feature_stats_include_rankme():
    from preventing_collapse import probe_eval as PE
    z = rows(300, 10, seed=9, mean=2.0)
    s = PE.feature_stats(z)
    assert s["rankme"] == pytest.approx(direct_rankme(z), rel=1e-4)
    assert s["rankme_centered"] == pytest.approx(direct_rankme(z, centered=True), rel=1e-4)
    assert {"erank", "pr", "dim", "std_max"} <= set(s)
