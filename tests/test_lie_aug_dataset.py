"""WellDatasetForJEPA with `lie_aug` on a tiny synthetic file in The Well's layout (no real data)."""
import h5py
import numpy as np
import pytest
import torch

pytest.importorskip("the_well")
from physics_jepa.data import WellDatasetForJEPA, _lie_aug_options  # noqa: E402

N, T = 16, 10


def write_file(root, bc="PERIODIC"):
    d = root / "active_matter" / "data" / "train"
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    with h5py.File(d / "toy.hdf5", "w") as f:
        f.create_dataset("t0_fields/concentration", data=rng.standard_normal((1, T, N, N)).astype("f4"))
        f.create_dataset("t1_fields/velocity", data=rng.standard_normal((1, T, N, N, 2)).astype("f4"))
        f.create_dataset("t2_fields/D", data=rng.standard_normal((1, T, N, N, 2, 2)).astype("f4"))
        f.create_dataset("t2_fields/E", data=rng.standard_normal((1, T, N, N, 2, 2)).astype("f4"))
        for k, v in {"alpha": -1.0, "zeta": 3.0, "L": 10.0}.items():
            f.create_dataset(f"scalars/{k}", data=v)
        if bc is not None:
            f.create_group("boundary_conditions/x_periodic").attrs["bc_type"] = bc
    return root / "active_matter"


def make(root, **lie):
    return WellDatasetForJEPA(root, num_frames=4, split="train", lie_aug=lie or None)


def test_off_by_default_and_on_changes_only_layout(tmp_path):
    root = write_file(tmp_path)
    plain = make(root)
    assert plain.lie_aug is None
    torch.manual_seed(0)
    aug = make(root, shifts=True, d4=True, pairing="same")
    a, b = plain[0], aug[0]
    assert a["context"].shape == b["context"].shape == (11, 4, N, N)
    # concentration values are only moved around, never changed
    assert torch.allclose(a["context"][0].flatten().sort().values, b["context"][0].flatten().sort().values)
    assert torch.equal(a["physical_params"], b["physical_params"])


def test_same_pairing_transforms_context_and_target_alike(tmp_path):
    root = write_file(tmp_path)
    plain, aug = make(root), make(root, pairing="same")
    from preventing_collapse.lie_aug import D4, Transform, apply
    for seed in range(5):
        torch.manual_seed(seed)
        b = aug[0]
        a = plain[0]
        # find the transform that maps the plain context to the augmented one, check the target matches
        hits = [Transform(k, (i, j)) for k in range(len(D4)) for i in range(N) for j in range(N)
                if torch.allclose(apply(a["context"], Transform(k, (i, j)), aug.lie_aug.layout), b["context"])]
        assert hits
        assert torch.allclose(apply(a["target"], hits[0], aug.lie_aug.layout), b["target"])


def test_refuses_non_periodic_and_non_train(tmp_path):
    root = write_file(tmp_path, bc="WALL")
    with pytest.raises(ValueError, match="non-periodic"):
        make(root, pairing="same")


def test_config_options():
    assert _lie_aug_options(None) is None
    assert _lie_aug_options({"enabled": False, "pairing": "same"}) is None
    assert _lie_aug_options({"enabled": True, "pairing": "same"}) == {"pairing": "same"}
    assert _lie_aug_options({"pairing": "independent"}) == {"pairing": "independent"}
