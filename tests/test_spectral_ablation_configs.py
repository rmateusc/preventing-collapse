"""Check declarative drift locally; real Hydra composition also runs in the team env."""
import copy
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CASES = [('channel_only', 'channel-only', 'sample_weight'),
         ('variance_only', 'variance-only', 'spectral_coeff'),
         ('spectral_only', 'spectral-only', 'variance_coeff')]


def merge(a, b):
    result = copy.deepcopy(a)
    for k, v in b.items():
        result[k] = merge(result[k], v) if k in result and isinstance(v, dict) and isinstance(result[k], dict) else copy.deepcopy(v)
    return result


def yaml_inheritance(name):
    # A structural YAML check, deliberately not a substitute for Hydra/resolver execution.
    raw = yaml.safe_load((ROOT/'configs'/name).read_text())
    result = {}
    for default in raw.pop('defaults', []):
        if default == '_self_': continue
        if isinstance(default, str): result = merge(result, yaml_inheritance(default+'.yaml'))
        else:
            for group, value in default.items():
                result = merge(result, {group: yaml_inheritance(f'{group}/{value}.yaml')})
    return merge(result, raw)


@pytest.mark.parametrize('stem,label,coefficient', CASES)
def test_inheritance_changes_only_one_coefficient_and_metadata(stem, label, coefficient):
    file = f'train_activematter_spectral_{stem}.yaml'
    raw = yaml.safe_load((ROOT/'configs'/file).read_text())
    assert raw['defaults'] == ['train_activematter_spectral', '_self_']
    assert raw['train']['spectral'] == {coefficient: 0.0}
    full = yaml_inheritance('train_activematter_spectral.yaml')
    ablation = yaml_inheritance(file)
    expected = copy.deepcopy(full)
    expected['train']['spectral'][coefficient] = 0.0
    expected['train']['run_name'] = 'multilevel-spectral-'+label
    expected['out_path'] += '/ablations/'+label
    assert ablation == expected
    assert ablation['seed'] == 42 and ablation['train']['num_epochs'] == 30
    assert ablation['train']['sim_coeff'] == 2
    assert ablation['dataset'] == full['dataset'] and ablation['model'] == full['model']
    assert ablation['perf'] == full['perf']
    assert not ablation['train'].get('encoder_path') and not ablation['train'].get('predictor_path')


def test_output_and_run_names_are_independent():
    configs = [yaml_inheritance(f'train_activematter_spectral_{stem}.yaml') for stem, _, _ in CASES]
    full = yaml_inheritance('train_activematter_spectral.yaml')
    assert len({cfg['out_path'] for cfg in [full, *configs]}) == 4
    assert len({cfg['train']['run_name'] for cfg in [full, *configs]}) == 4


@pytest.mark.parametrize('stem,label,coefficient', CASES)
def test_actual_hydra_composition_and_resolved_differences(monkeypatch, tmp_path, stem, label, coefficient):
    pytest.importorskip('omegaconf')
    pytest.importorskip('hydra')
    from omegaconf import OmegaConf
    from physics_jepa.utils.hydra import compose
    monkeypatch.setenv('USER', 'synthetic')
    monkeypatch.setenv('JEPA_OUT_PATH', str(tmp_path/'checkpoints'))
    monkeypatch.setenv('JEPA_CACHE_PATH', str(tmp_path/'cache'))
    def resolved(name): return OmegaConf.to_container(compose(str(ROOT/'configs'/name)), resolve=True)
    full = resolved('train_activematter_spectral.yaml')
    ablation = resolved(f'train_activematter_spectral_{stem}.yaml')
    expected = copy.deepcopy(full)
    expected['train']['spectral'][coefficient] = 0.0
    expected['train']['run_name'] = 'multilevel-spectral-'+label
    expected['out_path'] += '/ablations/'+label
    assert ablation == expected
    assert ablation['out_path'] == str(tmp_path/'checkpoints'/'ablations'/label)
