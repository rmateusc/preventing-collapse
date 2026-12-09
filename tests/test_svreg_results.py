"""scripts/svreg_results.py: the table and the rank correlation from fake wandb runs (no network)."""
import csv
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from preventing_collapse import probe as PR
from preventing_collapse import probe_eval as PE

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("svreg_results", REPO / "scripts" / "svreg_results.py")
SR = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SR)

PREFIX = "active_matter-4frames-cnn-jepa-"


def pretrain(run_id, name, level="pooled", coeff=10.0, directions="random", seed=0, epochs=6, tags=("svreg", "screen"),
             loss="svreg", created="2026-12-09T10:00:00", done=None, **summary):
    model = {"name": "cnn", "objective": "jepa"}
    train = {"num_epochs": epochs, "run_name": name}
    if loss is not None:
        model["loss"] = loss
    if loss == "svreg":
        train["svreg"] = {"coeff": coeff, "level": level, "directions": directions, "num_directions": 256}
    full = {"val/epoch": epochs - 1 if done is None else done - 1}
    for key, value in summary.items():
        full[{"val_repr": "val/repr_loss", "tok_std": "repr/val/ctx/std_mean"}.get(key, f"repr/val_pooled/ctx/{key}")] = value
    return SimpleNamespace(id=run_id, name=PREFIX + name, group=PREFIX + name, job_type="pretrain", tags=list(tags),
                           config={"model": model, "train": train, "seed": seed}, summary=full, created_at=created, state="finished")


def probe(run_id, name, epoch=5, ridge=(0.1, 0.2), knn=(0.3, 0.4), report_split="valid-half", final=False,
          created="2026-12-09T13:00:00", condition="clean", pooling="mean", **probe_cfg):
    summary = {}
    for method, (a, z) in (("ridge", ridge), ("knn", knn)):
        p = f"headline/{condition}/{pooling}/{method}"
        summary.update({f"{p}/alpha_mse_norm": a, f"{p}/zeta_mse_norm": z, f"{p}/mean_mse_norm": (a + z) / 2,
                        f"{p}/alpha_r2": 1 - a, f"{p}/zeta_r2": 1 - z})
    cfg = {"probe": {"report_split": report_split, "final": final, "shuffle_labels": False, "random_init": False,
                     "pretrain": {"checkpoint": f"/scratch/x/checkpoints/{PREFIX}{name}_2026-12-09_10-00-00/ConvEncoder_{epoch}.pth"},
                     **probe_cfg}}
    return SimpleNamespace(id=run_id, name=f"probe-{name}", group=PREFIX + name, job_type="probe", tags=["probe", "svreg"],
                           config=cfg, summary=summary, created_at=created, state="finished")


def by_run(rows):
    return {r["run"]: r for r in rows}


def test_one_row_per_tagged_pretraining_run_with_its_development_probe():
    runs = [
        pretrain("a1", "u-svreg-pool-l10-6ep-s0", val_repr=0.5, tok_std=0.9, rankme=40.0, rankme_centered=38.0, erank=30.0, pr=20.0),
        probe("p1", "u-svreg-pool-l10-6ep-s0", epoch=5, ridge=(0.11, 0.22), knn=(0.33, 0.44)),
        pretrain("b1", "u-vicreg-6ep-s0", loss=None, rankme=3.0, pr=1.5, tok_std=1.03),
        pretrain("c1", "u-svreg-smoke-pooled", tags=("svreg", "smoke"), epochs=1),
        pretrain("d1", "someone-else", tags=("baseline",)),
    ]
    rows, notes = SR.build_table(runs)
    assert [r["run"] for r in rows] == ["u-vicreg-6ep-s0", "u-svreg-pool-l10-6ep-s0"]     # reference first; no smoke, no untagged
    row = by_run(rows)["u-svreg-pool-l10-6ep-s0"]
    assert (row["method"], row["level"], row["coeff"], row["directions"], row["seed"], row["epochs"]) == ("svreg", "pooled", 10.0, "random", 0, "6/6")
    assert (row["val_repr"], row["tok_std"], row["rankme"], row["rankme_c"], row["erank"], row["pr"]) == (0.5, 0.9, 40.0, 38.0, 30.0, 20.0)
    assert (row["ridge_alpha"], row["ridge_zeta"], row["knn_alpha"], row["knn_zeta"]) == (0.11, 0.22, 0.33, 0.44)
    assert row["ridge_mean"] == pytest.approx(0.165) and row["probe_ep"] == 5 and row["probe_id"] == "p1"
    ref = by_run(rows)["u-vicreg-6ep-s0"]
    assert ref["method"] == "vicreg" and ref["level"] is None and ref["ridge_alpha"] is None and ref["rankme"] == 3.0
    assert notes == []


def test_also_adds_untagged_runs_by_id():
    runs = [pretrain("old1", "noise-std-1.0", tags=(), loss=None, epochs=30, pr=1.5)]
    assert SR.build_table(runs)[0] == []
    rows, _ = SR.build_table(runs, also=["old1"])
    assert [r["run"] for r in rows] == ["noise-std-1.0"] and rows[0]["epochs"] == "30/30"


def test_test_split_and_control_probes_are_never_used():
    name = "u-svreg-tok-l10-6ep-s0"
    runs = [pretrain("a", name, level="tokens", rankme=5.0),
            probe("final", name, ridge=(0.9, 0.9), report_split="test", final=True, created="2026-12-10T00:00:00"),
            probe("old", name, ridge=(0.8, 0.8), report_split=None),                      # before development mode existed
            probe("shuffled", name, ridge=(0.7, 0.7), shuffle_labels=True)]
    rows, notes = SR.build_table(runs)
    assert rows[0]["ridge_alpha"] is None and rows[0]["probe_id"] is None
    assert len(notes) == 1 and "3 probe run(s) not used" in notes[0]
    rows, _ = SR.build_table(runs + [probe("dev", name, ridge=(0.1, 0.2))])
    assert rows[0]["probe_id"] == "dev" and rows[0]["ridge_alpha"] == 0.1


def test_latest_probed_epoch_wins_and_condition_pooling_are_selectable():
    name = "u-svreg-both-l10-6ep-s0"
    runs = [pretrain("a", name, level="both"),
            probe("e5", name, epoch=5, ridge=(0.5, 0.5), created="2026-12-09T12:00:00"),
            probe("e1", name, epoch=1, ridge=(0.1, 0.1), created="2026-12-09T14:00:00"),   # newer run, earlier epoch
            probe("g2", name, epoch=5, ridge=(0.2, 0.2), condition="noise1", pooling="grid2")]
    rows, _ = SR.build_table(runs)
    assert rows[0]["probe_id"] == "e5" and rows[0]["probe_ep"] == 5
    rows, _ = SR.build_table(runs, condition="noise1", pooling="grid2")
    assert rows[0]["probe_id"] == "g2" and rows[0]["ridge_zeta"] == 0.2


def test_a_continued_run_is_one_row_with_the_newest_values():
    name = "u-svreg-pool-l10-s1"
    first = pretrain("seg1", name, epochs=30, done=12, created="2026-12-09T10:00:00", rankme=50.0, pr=30.0, val_repr=0.9)
    second = pretrain("seg2", name, epochs=30, done=30, created="2026-12-09T20:00:00", rankme=20.0, val_repr=0.4)
    rows, _ = SR.build_table([second, first, probe("p", name, epoch=29)])
    assert len(rows) == 1
    row = rows[0]
    assert row["pretrain_ids"] == "seg1 seg2" and row["epochs"] == "30/30"
    assert row["rankme"] == 20.0 and row["val_repr"] == 0.4
    assert row["pr"] == 30.0                                         # only the first segment logged it
    assert row["probe_ep"] == 29


def test_missing_values_and_nan_are_none_and_print_as_dashes():
    rows, _ = SR.build_table([pretrain("a", "u-svreg-pool-l1-6ep-s0", coeff=1.0, rankme=float("nan"), done=2)])
    assert rows[0]["rankme"] is None and rows[0]["val_repr"] is None and rows[0]["epochs"] == "2/6"
    text = SR.format_table(rows)
    header, line = text.splitlines()
    assert header.split() == SR.COLUMNS and line.split()[:4] == ["u-svreg-pool-l1-6ep-s0", "svreg", "pooled", "1"]
    assert line.split().count("-") == len(SR.COLUMNS) - 7           # everything not known


def test_spearman():
    assert SR.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert SR.spearman([1, 2, 3, 4], [9, 7, 5, 1]) == pytest.approx(-1.0)
    assert SR.spearman([1, 2, 3, 4, 5], [1, 3, 2, 5, 4]) == pytest.approx(0.8)            # 1 - 6 * 4 / (5 * 24)
    assert SR.spearman([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(0.9486832980505138)   # ties: average ranks
    assert SR.spearman([1, 1, 1], [1, 2, 3]) is None and SR.spearman([1], [1]) is None and SR.spearman([], []) is None
    x = [0.3, 2.0, -1.0, 5.5, 4.0, 0.1]                                                    # monotone map: unchanged
    y = [3.0, 1.0, 2.0, 0.5, 9.0, 4.0]
    assert SR.spearman([np.exp(v) for v in x], y) == pytest.approx(SR.spearman(x, y))


def screens(n, epochs=6, tag="6ep-"):
    out = []
    for i in range(n):
        name = f"u-svreg-pool-l{i}-{tag}s0"
        out += [pretrain(f"r{tag}{i}", name, coeff=float(i), epochs=epochs, rankme=10.0 - i, rankme_centered=5.0 + i),
                probe(f"p{tag}{i}", name, epoch=epochs - 1, ridge=(1.0 - 0.1 * i, 1.0 - 0.1 * i), knn=(0.1 * i, 0.1 * i))]
    return out


def test_correlation_over_svreg_rows_with_n_and_small_n_note():
    reference = [pretrain("v", "u-vicreg-6ep-s0", loss=None, rankme=1.0), probe("pv", "u-vicreg-6ep-s0", ridge=(0.01, 0.01))]
    rows, _ = SR.build_table(screens(4) + reference + [pretrain("x", "u-svreg-tok-l10-6ep-s0", level="tokens", rankme_centered=99.0)])
    cors = {(c["x"], c["y"]): c for c in SR.correlations(rows)}
    assert set(cors) == {("rankme_c", "ridge_mean"), ("rankme_c", "knn_mean")}       # the centred RankMe only
    assert all(c["n"] == 4 and c["num_epochs"] == 6 for c in cors.values())          # not the VICReg row, not the unprobed run
    assert cors[("rankme_c", "ridge_mean")]["rho"] == pytest.approx(-1.0) and cors[("rankme_c", "knn_mean")]["rho"] == pytest.approx(1.0)
    text = SR.format_correlations(rows)
    assert "n = 4" in text and "not meaningful" in text and "1 row(s) of other methods" in text and "left out" not in text
    assert "rankme" in SR.COLUMNS and "rankme_c" in SR.COLUMNS and "probe_ep" in SR.COLUMNS   # the table still shows both

    rows, _ = SR.build_table(screens(5))
    text = SR.format_correlations(rows)
    assert "n = 5" in text and "not meaningful" not in text and "other methods" not in text

    rows, _ = SR.build_table([pretrain("only", "u-svreg-pool-l10-6ep-s0", rankme_centered=3.0)])
    text = SR.format_correlations(rows)
    assert "rho = undefined   n = 0" in text and "not meaningful" in text


def test_correlation_never_pools_runs_of_different_length():
    rows, _ = SR.build_table(screens(5) + screens(3, epochs=30, tag=""))
    cors = SR.correlations(rows)
    assert [(c["num_epochs"], c["y"], c["n"]) for c in cors] == [(6, "ridge_mean", 5), (6, "knn_mean", 5), (30, "ridge_mean", 3), (30, "knn_mean", 3)]
    text = SR.format_correlations(rows)
    assert "  6 epochs  rankme_c" in text and " 30 epochs  rankme_c" in text and "n = 5" in text and "n = 3" in text


def test_correlation_leaves_out_unfinished_runs_and_probes_of_an_earlier_epoch():
    """The table's diagnostics are those of the last validation pass: only a probe of that epoch matches them."""
    early = "u-svreg-pool-l7-6ep-s0"
    unfinished = "u-svreg-pool-l8-6ep-s0"
    runs = screens(5) + [pretrain("e", early, coeff=7.0, rankme_centered=99.0), probe("pe", early, epoch=3, ridge=(9.0, 9.0)),
                         pretrain("u", unfinished, coeff=8.0, done=4, rankme_centered=98.0), probe("pu", unfinished, epoch=3, ridge=(8.0, 8.0))]
    rows, _ = SR.build_table(runs)
    assert by_run(rows)[early]["probe_ep"] == 3 and by_run(rows)[early]["val_epoch"] == 5 and by_run(rows)[early]["num_epochs"] == 6
    assert not SR.comparable(by_run(rows)[early]) and not SR.comparable(by_run(rows)[unfinished])
    cors = SR.correlations(rows)
    assert all(c["n"] == 5 for c in cors) and cors[0]["rho"] == pytest.approx(-1.0)      # the two rows would break the perfect order
    text = SR.format_correlations(rows)
    assert f"2 SVReg row(s) left out, not finished or not probed at the last epoch: {early}, {unfinished}" in text

    rows, _ = SR.build_table([pretrain("u", unfinished, done=4)])
    assert "no finished SVReg run to correlate" in SR.format_correlations(rows)


def test_csv_goes_to_an_ignored_place_by_default(tmp_path):
    assert not SR.tracked_by_git(SR.DEFAULT_CSV)                     # /logs/ is git-ignored
    assert SR.tracked_by_git(REPO / "svreg_results.csv") and not SR.tracked_by_git(tmp_path / "x.csv")
    rows, _ = SR.build_table(screens(2))
    path = SR.write_csv(rows, tmp_path / "sub" / "table.csv")
    with open(path) as f:
        read = list(csv.DictReader(f))
    assert len(read) == 2 and list(read[0]) == SR.CSV_COLUMNS
    assert read[1]["probe_id"] == "p6ep-1" and float(read[1]["ridge_alpha_r2"]) == pytest.approx(0.1) and read[0]["tags"] == "screen svreg"


# ---- the key names are the ones the code writes, not guesses ----

def test_probe_keys_are_what_the_probe_writes_to_the_summary():
    """Real `evaluate_probes` output -> `results_rows` -> `rows_summary`: the keys this script reads exist."""
    g = torch.Generator().manual_seed(0)
    data = {}
    for split, n_traj in (("train", 12), ("valid", 6), ("test", 6)):
        labels = torch.randn(n_traj, 2, generator=g).repeat_interleave(5, 0)
        data[split] = {"maps": labels @ torch.randn(2, 6, generator=g) + 0.1 * torch.randn(n_traj * 5, 6, generator=g),
                       "labels": labels, "params": labels.numpy(), "traj": np.repeat([f"{split}/f#{i}" for i in range(n_traj)], 5)}
    res = PR.evaluate_probes(data, ["mean"], {"pooling": "mean"}, n_boot=20, log=lambda m: None, with_sgd=False)
    res["raw_statistics"] = None
    summary = PR.rows_summary(PR.results_rows({"conditions": {"clean": res}, "report_split": "valid-half"}))
    for column, key in SR.probe_keys("clean", "mean").items():
        assert isinstance(summary[key], float), key
    test = res["poolings"]["mean"]["ridge"]["test"]
    assert summary["headline/clean/mean/ridge/mean_mse_norm"] == pytest.approx(test["mse_norm"])
    assert test["mse_norm"] == pytest.approx((test["alpha"]["mse_norm"] + test["zeta"]["mse_norm"]) / 2)


def test_summarize_per_target_mse_is_the_mse_of_each_column():
    pred = torch.tensor([[1.0, 0.0], [2.0, 0.0], [3.0, 2.0], [4.0, 2.0]])
    y = torch.tensor([[1.0, 1.0], [2.0, 1.0], [3.0, 1.0], [6.0, 1.0]])
    out = PE.summarize(pred, y, np.array(["a", "a", "b", "b"]), ("alpha", "zeta"), n_boot=10)
    assert out["alpha"]["mse_norm"] == pytest.approx(1.0) and out["zeta"]["mse_norm"] == pytest.approx(1.0)
    assert out["mean"]["mse_norm"] == pytest.approx(out["mse_norm"]) == pytest.approx(1.0)


def test_pretrain_keys_are_what_the_tracker_logs():
    from preventing_collapse import tracking as T
    encoder, predictor = torch.nn.Conv2d(3, 8, 1).eval(), torch.nn.Conv2d(8, 8, 1).eval()
    hooks = T.EmbeddingProbe(encoder, predictor)
    for _ in range(2):
        x = torch.randn(4, 3, 5, 5)
        encoder(x), encoder(x + 1)
        predictor(encoder(x))
    logged = hooks.val_metrics()
    for embedding in ("ctx", "tgt", "pred"):
        keys = SR.pretrain_keys(embedding)
        assert keys.pop("val_repr") == "val/repr_loss" and keys.pop("val_epoch") == "val/epoch"   # upstream's own rows
        for key in keys.values():
            assert key in logged, key
    source = (REPO / "physics_jepa" / "train.py").read_text() + (REPO / "physics_jepa" / "model.py").read_text()
    assert "'val/epoch'" in source and "repr_loss" in source
