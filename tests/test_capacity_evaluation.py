"""Synthetic frozen evaluation and HDF5-key tests; never opens project data."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch
from omegaconf import OmegaConf

from physics_jepa.model import get_model_and_loss_cnn
from physics_jepa.utils.hydra import compose
from preventing_collapse.capacity_eval import (compare, digest, evaluate, extract, identity_hash,
                                              load_encoder, read_protocol)

ROOT = Path(__file__).resolve().parents[1]


def protocol(ids):
    return dict(confirmed=True, evidence='Synthetic correctness fixture only', dataset='active_matter',
                target_names=['alpha', 'zeta'], num_frames=4, resolution=224, stride=1, noise_std=0,
                aggregation='mean', feature_preprocessing='standardize', target_std_ddof=0,
                hdf5_target_keys={'alpha': 'a_verified', 'zeta': 'z_verified'},
                splits={s: {'count': len(v), 'sample_ids_sha256': identity_hash(v)} for s, v in ids.items()})


def save_cache(path, split, x, y, ids, protocol_path, checkpoint='synthetic-checkpoint'):
    metadata = dict(split=split, checkpoint_sha256=checkpoint, protocol_sha256=digest(protocol_path),
                    sample_ids_sha256=identity_hash(ids), feature_dim=x.shape[1], aggregation='mean',
                    target_names=['alpha', 'zeta'], targets_sha256=hashlib.sha256(y.astype(np.float64).tobytes()).hexdigest())
    np.savez(path, features=x, targets=y, sample_ids=np.asarray(ids), metadata=json.dumps(metadata))


class CapacityEvaluationTests(unittest.TestCase):
    def test_protocol_and_test_gate_before_data_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'cache.npz'
            cfg = compose(str(ROOT / 'configs/train_activematter_large_spectral.yaml'))
            with self.assertRaisesRegex(ValueError, 'unresolved'):
                extract(cfg, 'absent.pt', 'absent', ROOT / 'configs/capacity_evaluation_protocol.json',
                        'train', output, device='cpu')
            ids = {s: [f'{s}-0', f'{s}-1'] for s in ('train', 'val', 'test')}
            confirmed = Path(tmp) / 'protocol.json'
            confirmed.write_text(json.dumps(protocol(ids)))
            with self.assertRaisesRegex(ValueError, 'Test access'):
                extract(cfg, 'absent.pt', 'absent', confirmed, 'test', output, device='cpu')
            with self.assertRaisesRegex(ValueError, 'Test access'):
                evaluate('absent', 'absent', confirmed, output, test='absent')

    def test_training_only_normalization_selection_and_matching(self):
        generator = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids = {s: [f'{s}-{i}' for i in range(n)] for s, n in [('train', 12), ('val', 6), ('test', 5)]}
            pp = root / 'protocol.json'
            pp.write_text(json.dumps(protocol(ids)))
            arrays = {}
            for split in ids:
                x = generator.normal(size=(len(ids[split]), 192))
                y = np.column_stack((2 * x[:, 0] + 10, 3 * x[:, 1] - 2))
                if split == 'test': y += 1000  # must not affect train-fitted normalization or validation selection
                arrays[split] = (x, y)
                save_cache(root / f'{split}.npz', split, x, y, ids[split], pp)
            validation = evaluate(root / 'train.npz', root / 'val.npz', pp, root / 'val.json')
            final = evaluate(root / 'train.npz', root / 'val.npz', pp, root / 'final.json',
                             test=root / 'test.npz', allow_test=True)
            np.testing.assert_allclose(final['target_mean'], arrays['train'][1].mean(0))
            np.testing.assert_allclose(final['target_std'], arrays['train'][1].std(0, ddof=0))
            self.assertFalse(validation['test_accessed'])
            self.assertTrue(final['test_accessed'])
            for method, selected in [('linear', 'selected_lambda'), ('knn', 'selected_k')]:
                self.assertEqual(validation[method][selected], final[method][selected])
                self.assertEqual(validation[method]['val_mse'], final[method]['val_mse'])
                self.assertGreater(final[method]['test_mse']['mean'], 1)
            # A reference-width cache with the same labels/identities remains comparable.
            for split in ('train', 'val'):
                x, y = arrays[split]
                save_cache(root / f'ref-{split}.npz', split, x[:, :128], y, ids[split], pp, 'reference-checkpoint')
            reference = evaluate(root / 'ref-train.npz', root / 'ref-val.npz', pp, root / 'ref.json')
            records = compare([root / 'val.json', root / 'ref.json'])
            self.assertEqual([r['feature_dim'] for r in records], [192, 128])
            with self.assertRaisesRegex(ValueError, 'Test access'):
                compare([root / 'final.json', root / 'final.json'])
            self.assertEqual(len(compare([root / 'final.json', root / 'final.json'], allow_test=True)), 2)
            reference['val_ids_sha256'] = 'wrong'
            (root / 'ref.json').write_text(json.dumps(reference))
            with self.assertRaises(ValueError): compare([root / 'val.json', root / 'ref.json'])
            save_cache(root / 'bad-val.npz', 'val', *arrays['val'], ids['val'], pp, 'other-checkpoint')
            with self.assertRaisesRegex(ValueError, 'same frozen checkpoint'):
                evaluate(root / 'train.npz', root / 'bad-val.npz', pp, root / 'bad.json')

    def test_dynamic_encoder_and_both_checkpoint_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = compose(str(ROOT / 'configs/train_activematter_large_vicreg.yaml'))
            encoder, _, _ = get_model_and_loss_cnn(cfg.model.dims, cfg.model.num_res_blocks, 4, in_chans=11)
            raw, resume = Path(tmp) / 'encoder.pth', Path(tmp) / 'last.pt'
            torch.save({'module.' + k: v for k, v in encoder.state_dict().items()}, raw)
            torch.save({'components': {'ConvEncoder': encoder.state_dict()},
                        'config': OmegaConf.to_container(cfg, resolve=True)}, resume)
            for checkpoint in (raw, resume):
                restored = load_encoder(cfg, checkpoint)
                self.assertFalse(restored.training)
                self.assertTrue(all(not p.requires_grad for p in restored.parameters()))
                for k, value in encoder.state_dict().items():
                    torch.testing.assert_close(restored.state_dict()[k], value, rtol=0, atol=0)
            cfg.model.dims = [16, 32, 64, 128, 128]
            with self.assertRaises(ValueError): load_encoder(cfg, resume)
            with self.assertRaises(RuntimeError): load_encoder(cfg, raw)

    def test_named_hdf5_labels_and_extraction_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            split_root = root / 'active_matter/data/train'
            split_root.mkdir(parents=True)
            with h5py.File(split_root / 'synthetic.h5', 'w', track_order=True) as handle:
                fields = handle.create_group('t0_fields')
                for c in range(11):
                    fields.create_dataset(f'c{c:02}', data=np.zeros((2, 8, 4, 4), dtype=np.float32))
                scalars = handle.create_group('scalars', track_order=True)
                scalars['z_verified'] = [9., 12.]  # deliberately opposite alpha/zeta insertion order
                scalars['L'] = [4., 4.]
                scalars['a_verified'] = [1., 3.]
            ids = {'train': ['train/synthetic.h5:0:0', 'train/synthetic.h5:1:0'],
                   'val': ['valid-0', 'valid-1'], 'test': ['test-0', 'test-1']}
            pp = root / 'protocol.json'
            pp.write_text(json.dumps(protocol(ids)))
            checkpoint = root / 'dummy.pt'
            checkpoint.write_bytes(b'synthetic checkpoint identity; model replaced below')
            cfg = compose(str(ROOT / 'configs/train_activematter_large_vicreg.yaml'))
            class SyntheticEncoder(torch.nn.Module):
                def forward(self, batch):
                    return torch.zeros(len(batch), 192, 2, 2)
            with patch('preventing_collapse.capacity_eval.load_encoder', return_value=SyntheticEncoder()):
                meta = extract(cfg, checkpoint, root, pp, 'train', root / 'cache.npz', device='cpu')
            self.assertEqual(meta['feature_dim'], 192)
            with np.load(root / 'cache.npz', allow_pickle=False) as cache:
                np.testing.assert_array_equal(cache['targets'], [[1, 9], [3, 12]])
                self.assertEqual(cache['features'].shape, (2, 192))
            bad = protocol(ids)
            bad['splits']['train']['count'] = 8750
            pp.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, 'do not force a subset'):
                extract(cfg, checkpoint, root, pp, 'train', root / 'bad.npz', device='cpu')


if __name__ == '__main__':
    unittest.main()
