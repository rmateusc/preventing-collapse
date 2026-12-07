"""Exercise the existing recovery resolver unchanged, isolated from optional imports."""
import ast
import copy
from pathlib import Path
import re

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def resolver():
    names = {'ResumeError','_plain','run_name_of','experiment_signature','_flatten',
             'config_differences','load_checkpoint','is_finished','_validate','find_resume_checkpoint'}
    tree = ast.parse((ROOT/'preventing_collapse/resume.py').read_text())
    body = [n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    ns = dict(torch=torch,Path=Path,re=re,RESUME_FILE='last.pt',PREV_FILE='last.prev.pt',
              DATE_SUFFIX=r'_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}',
              NON_DEFINING_TRAIN_KEYS=('report_every','save_every','save_every_steps','resume_save_every_steps'),
              DictConfig=type('FixtureDictConfig',(),{}))
    exec(compile(ast.Module(body=body,type_ignores=[]),'shared_resume_resolver', 'exec'),ns)
    return ns


def cfg(tmp_path):
    return {'dataset':{'name':'active_matter','num_frames':4},
            'model':{'name':'cnn','objective':'jepa','loss':'multilevel_spectral'},
            'train':{'run_name':'multilevel-spectral-channel-only','num_epochs':30,
                     'spectral':{'sample_weight':0}},'seed':42,'out_path':str(tmp_path)}


def checkpoint(ns,config,*,finished=False,previous=False):
    directory = Path(config['out_path'])/(ns['run_name_of'](config)+'_2026-12-06_12-00-00')
    directory.mkdir(parents=True,exist_ok=True)
    path = directory/('last.prev.pt' if previous else 'last.pt')
    torch.save({'components':{},'config':config,'epoch':29 if finished else 0,'step_in_epoch':None},path)
    return path


def test_auto_errors_without_checkpoint_so_launcher_must_decide_first_start(tmp_path):
    ns = resolver()
    with pytest.raises(ns['ResumeError'],match='no checkpoint'):
        ns['find_resume_checkpoint']('auto',cfg(tmp_path))


def test_matching_resume_previous_fallback_config_mismatch_and_finished(tmp_path):
    ns = resolver()
    config = cfg(tmp_path)
    previous = checkpoint(ns,config,previous=True)
    latest = previous.with_name('last.pt')
    latest.write_bytes(b'corrupt synthetic checkpoint')
    assert ns['find_resume_checkpoint']('auto',config) == latest
    state,used = ns['load_checkpoint'](latest)
    assert used == previous and state['epoch'] == 0
    other = copy.deepcopy(config)
    other['train']['spectral']['sample_weight'] = .1
    with pytest.raises(ns['ResumeError'],match='different experiment'):
        ns['find_resume_checkpoint']('auto',other)
    checkpoint(ns,config,finished=True)
    with pytest.raises(ns['ResumeError'],match='already completed'):
        ns['find_resume_checkpoint']('auto',config)
