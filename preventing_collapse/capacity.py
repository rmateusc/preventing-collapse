"""Controlled capacity runner. CPU description is safe; GPU work is owner-launched only.

python -m preventing_collapse.capacity CONFIG --describe
python -m preventing_collapse.capacity CONFIG --feasibility --report REPORT.json
python -m preventing_collapse.capacity CONFIG --recover
"""
import argparse
import contextlib
import fcntl
import json
import math
from pathlib import Path
import time

import torch
from omegaconf import OmegaConf

from physics_jepa.model import get_model_and_loss_cnn
from physics_jepa.utils.hydra import compose
from .capacity_metrics import covariance_summary, representation_summary
from .repr_metrics import Moments, to_rows, to_pooled_rows


def describe(cfg):
    with torch.device('meta'):
        encoder, predictor, _ = get_model_and_loss_cnn(
            cfg.model.dims, cfg.model.num_res_blocks, cfg.dataset.num_frames,
            in_chans=cfg.dataset.num_chans)
        shape = encoder(torch.empty(8, cfg.dataset.num_chans, 4, 224, 224)).shape
        assert predictor(torch.empty(shape)).shape == shape
    counts = {name: sum(p.numel() for p in model.parameters())
              for name, model in [('encoder', encoder), ('predictor', predictor)]}
    counts['total'] = sum(counts.values())
    if counts['total'] >= 100_000_000:
        raise ValueError('Model must have strictly fewer than 100M parameters')
    return {'parameters': counts, 'embedding_shape': list(shape),
            'config': OmegaConf.to_container(cfg, resolve=True)}


def validate_controls(cfg):
    from .perf import PerfSettings
    if cfg.model.objective != 'jepa' or cfg.dataset.name != 'active_matter':
        raise ValueError('Capacity experiment requires Active Matter JEPA')
    if list(cfg.model.dims) not in ([16, 32, 64, 128, 128], [24, 48, 96, 192, 192]):
        raise ValueError('Use the reference or controlled 1.5x widths')
    if list(cfg.model.num_res_blocks) != [3, 3, 3, 9, 3]:
        raise ValueError('Residual depths must remain fixed')
    expected = {'num_epochs': 30, 'batch_size': 8, 'target_global_batch_size': 256,
                'sim_coeff': 2, 'lr': .001, 'weight_decay': .05, 'noise_std': 1.,
                'lr_scheduler': 'cosine', 'min_lr': 1e-6, 'lr_scheduler_warmup_epochs': 2,
                'save_every': 2, 'distributed': False}
    for key, value in expected.items():
        if cfg.train.get(key) != value:
            raise ValueError(f'Controlled setting train.{key} must remain {value!r}')
    if cfg.seed != 42 or cfg.dataset.num_frames != 4 or cfg.dataset.resolution != 224:
        raise ValueError('Retain seed 42, four frames and resolution 224')
    if cfg.dataset.num_chans != 11 or cfg.dataset.offset != 1:
        raise ValueError('Retain all 11 input channels and stride 1')
    if not PerfSettings.from_cfg(cfg).is_reference:
        raise ValueError('Retain reference numerical settings')
    if any(cfg.train.get(k) is not None for k in
           ('steps', 'val_steps', 'encoder_path', 'predictor_path', 'fields', 'subset_config_path')):
        raise ValueError('No training truncation, field/subset changes, or warm-start weights')
    if cfg.train.get('start_step', 0) != 0:
        raise ValueError('No schedule offset')
    mode = cfg.model.get('loss', 'vicreg')
    if mode not in ('vicreg', 'gaussian_matching', 'multilevel_spectral'):
        raise ValueError('Unknown capacity criterion')
    if mode == 'vicreg' and (cfg.train.std_coeff, cfg.train.cov_coeff) not in ((40, 2), (0, 0)):
        raise ValueError('Use reference VICReg or prediction-only coefficients')
    if mode == 'gaussian_matching' and (cfg.train.bcs_coeff != 1 or cfg.train.num_slices != 1024):
        raise ValueError('Retain supplied original Gaussian matching settings')
    if mode == 'multilevel_spectral':
        reference = dict(variance_coeff=1., spectral_coeff=1., channel_weight=1.,
                         sample_weight=.1, variance_target=1., epsilon_relative=1e-6,
                         diagnostic_interval=100)
        values = dict(cfg.train.spectral)
        variance = values.pop('variance_coeff')
        reference.pop('variance_coeff')
        if variance not in (1., 5.) or values != reference:
            raise ValueError('Retain original spectral settings; only variance 1 or 5 is supported')


@contextlib.contextmanager
def exclusive_output(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.capacity.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Another process owns {root}') from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def recovery_choice(cfg, recover):
    """No checkpoints: seed restart. Existing invalid/mismatched state: never restart silently."""
    from .resume import (ResumeError, config_differences, experiment_signature,
                         find_resume_checkpoint, is_finished, load_checkpoint)
    from .tracking import git_info
    root = Path(cfg.out_path)
    marker = root / 'capacity-config.json'
    current = OmegaConf.to_container(cfg, resolve=True)
    current['capacity_source_revision'] = git_info()['commit']
    if marker.exists():
        saved = json.loads(marker.read_text())
        if config_differences(saved, current) or saved.get('perf') != current.get('perf'):
            raise ResumeError('Stable output root belongs to a different configuration')
        if saved.get('capacity_source_revision') != current['capacity_source_revision']:
            raise ResumeError('Source revision changed; do not silently resume with different code')
    checkpoints = list(root.glob('*/last*.pt'))
    if checkpoints:
        if not recover:
            raise ResumeError('Checkpoints already exist; use --recover or a fresh output root')
        # Native selection validates names/configs, chooses newest run, and tries last.prev.pt.
        # Check completion separately; native find_resume_checkpoint intentionally rejects it.
        newest = max(checkpoints, key=lambda p: p.stat().st_mtime)
        state, _ = load_checkpoint(newest.parent / 'last.pt')
        if experiment_signature(state['config']) != experiment_signature(cfg):
            raise ResumeError('Newest checkpoint has a different experiment configuration')
        if state['config'].get('perf') != current.get('perf'):
            raise ResumeError('Checkpoint numerical settings differ')
        if is_finished(state, cfg):
            return None, True
        return find_resume_checkpoint('auto', cfg), False
    if list(root.glob('**/*.pth')) or list(root.glob('**/*.pt*')):
        raise ResumeError('Orphaned weight/temporary checkpoint files require manual inspection')
    if marker.exists() and not recover:
        raise ResumeError('Previously started root; use --recover to explicitly restart from seed')
    if not marker.exists():
        marker.write_text(json.dumps(current, indent=2) + '\n')
    elif recover:
        print('No checkpoint exists yet: restarting independently from seed 42', flush=True)
    return None, False


class Diagnostics:
    """Small channel/pooled moments over validation; sample spectra remain per microbatch."""
    def __init__(self, trainer, components, path, interval=100):
        self.trainer, self.path, self.interval = trainer, Path(path), interval
        self.calls, self.encoder_calls = 0, 0
        self.phase_calls = {'train': 0, 'val_batch': 0}
        self.epoch = 0
        self.val_moments = {}
        self.handles = [components[0].register_forward_hook(self.encoder),
                        components[1].register_forward_hook(self.predictor)]

    def write(self, record):
        record['epoch'] = self.epoch
        record['global_step'] = self.trainer.tracker.global_step
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('a') as stream:
            stream.write(json.dumps(record, allow_nan=False) + '\n')
        tracker = self.trainer.tracker
        if tracker.active:
            import wandb
            prefix = f"capacity/{record['phase']}/{record['view']}/{record['level']}"
            scalars = {f'{prefix}/{k}': v for k, v in record['stats'].items() if k != 'eigenvalues'}
            eig = record['stats']['eigenvalues']
            scalars[f'{prefix}/eigenvalue_distribution'] = wandb.Histogram(eig)
            tracker.run.log({**scalars, 'trainer/global_step': tracker.global_step})

    def record(self, module, name, x):
        if not module.training:
            for level, rows in [('channel', to_rows(x)), ('pooled', to_pooled_rows(x))]:
                self.val_moments.setdefault((name, level), Moments()).update(rows)
        phase = 'train' if module.training else 'val_batch'
        batch_index = self.phase_calls[phase]
        if batch_index % self.interval == 0:
            for level, values in representation_summary(x).items():
                self.write(dict(phase=phase, view=name,
                                level=level, batch_index=batch_index, stats=values))

    def encoder(self, module, args, output):
        self.record(module, 'ctx' if self.encoder_calls % 2 == 0 else 'tgt', output)
        self.encoder_calls += 1

    def predictor(self, module, args, output):
        self.record(module, 'pred', output)
        self.encoder_calls = 0
        self.calls += 1
        self.phase_calls['train' if module.training else 'val_batch'] += 1

    def finish_validation(self):
        for (name, level), moments in self.val_moments.items():
            cov = moments.covariance()
            if cov is not None:
                self.write(dict(phase='val_epoch', view=name, level=level,
                                batch_index=self.calls, stats=covariance_summary(cov, moments.n)))
        self.val_moments.clear()
        self.phase_calls['val_batch'] = 0

    def close(self):
        for handle in self.handles:
            handle.remove()


def trainer_class():
    # Native runtime imports are deferred so CPU description needs no HPC/data packages.
    from .train import ResumableJepaTrainer

    class CapacityTrainer(ResumableJepaTrainer):
        def on_train_start(self, components, optimizer, scheduler, out_path, accum):
            start = super().on_train_start(components, optimizer, scheduler, out_path, accum)
            # Diagnostics create this directory before the native lazy checkpoint writer.
            # Save the resolved config here so that lazy creation cannot skip config.yaml.
            out_path.mkdir(parents=True, exist_ok=True)
            if not (out_path / 'config.yaml').exists():
                OmegaConf.save(self.cfg, out_path / 'config.yaml')
            self.capacity_diagnostics = Diagnostics(self, components, out_path / 'capacity-diagnostics.jsonl')
            self.capacity_diagnostics.epoch = start
            if self.tracker.active:
                self.tracker.run.define_metric('capacity/*', step_metric='trainer/global_step')
            self.tracker.update_config({'capacity': describe(self.cfg)['parameters']})
            return start

        def val(self, components, loss, epoch):
            self.capacity_diagnostics.epoch = epoch
            result = super().val(components, loss, epoch)
            self.capacity_diagnostics.finish_validation()
            self.capacity_diagnostics.epoch = epoch + 1
            return result

        def train(self):
            try:
                return super().train()
            finally:
                if hasattr(self, 'capacity_diagnostics'):
                    self.capacity_diagnostics.close()

    return CapacityTrainer


def feasibility_class():
    from .spectral_sanity import _BoundedLoader, _FinishedSanity, require_finite

    class CapacityFeasibility(trainer_class()):
        def __init__(self, cfg, train_batches=34, val_batches=2):
            super().__init__(cfg)
            self.full_lengths = (len(self.train_loader), len(self.val_loader))
            self.train_loader = _BoundedLoader(self.train_loader, train_batches)
            self.val_loader = _BoundedLoader(self.val_loader, val_batches)
            self.timings, self.val_seconds, self.gradient_hooks = [], 0., []

        def on_train_start(self, components, optimizer, scheduler, out_path, accum):
            start = super().on_train_start(components, optimizer, scheduler, out_path, accum)
            # Include the native report boundary and extra diagnostics in the bounded check.
            self.capacity_diagnostics.interval = 10
            self.capacity_diagnostics.calls = 0
            self.gradient_hooks = [p.register_hook(require_finite) for c in components for p in c.parameters()]
            self._step_started = time.perf_counter()
            return start

        def pred_fn(self, batch, components, loss):
            prediction, result = super().pred_fn(batch, components, loss)
            for value in result.values():
                require_finite(value)
            return prediction, result

        def on_step_end(self, epoch, i):
            # Do not call ResumableMixin: partial epochs must not write recovery checkpoints.
            self.tracker.on_step_end(epoch, i)
            torch.cuda.synchronize()
            now = time.perf_counter()
            self.timings.append(now - self._step_started)
            self._step_started = now

        def val(self, components, loss, epoch):
            torch.cuda.synchronize()
            started = time.perf_counter()
            result = super().val(components, loss, epoch)
            torch.cuda.synchronize()
            self.val_seconds = time.perf_counter() - started
            return result

        def on_epoch_end(self, epoch):
            self.tracker.on_epoch_end(epoch)
            raise _FinishedSanity()

        def train(self):
            try:
                super().train()
            except _FinishedSanity:
                pass
            finally:
                for hook in self.gradient_hooks:
                    hook.remove()

    return CapacityFeasibility


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('overrides', nargs='*')
    parser.add_argument('--describe', action='store_true')
    parser.add_argument('--recover', action='store_true')
    parser.add_argument('--feasibility', action='store_true')
    parser.add_argument('--train-batches', type=int, default=34)
    parser.add_argument('--val-batches', type=int, default=2)
    parser.add_argument('--report', type=Path)
    args = parser.parse_intermixed_args(argv)
    cfg = compose(args.config, args.overrides)
    OmegaConf.set_struct(cfg, False)
    info = describe(cfg)
    if args.describe:
        print(json.dumps(info, indent=2))
        return
    validate_controls(cfg)
    from .train import check_dataset, check_wandb_login, resolve_wandb_settings, seed_everything
    tracking = resolve_wandb_settings(cfg)
    if (tracking['mode'], tracking['entity'], tracking['project']) != ('offline', 'preventing-collapse', 'experiment'):
        raise ValueError('Capacity training requires offline W&B at preventing-collapse/experiment')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; execute only inside an owner-allocated HPC job')
    if torch.cuda.device_count() != 1 or 'A100' not in torch.cuda.get_device_name(0):
        raise RuntimeError('This controlled experiment requires exactly one visible NVIDIA A100')
    from .tracking import git_info
    source = git_info()
    if source['dirty'] or not source['commit']:
        raise RuntimeError('Commit reviewed source manually before running the HPC experiment')
    cfg.dry_run = False
    check_dataset(cfg)
    check_wandb_login(cfg)
    # Record actual parameter counts and every active coefficient as distinct tags.
    tags = [tag for tag in cfg.wandb.tags if not tag.startswith(
        ('params-', 'width-', 'latent-', 'std-', 'cov-', 'bcs-', 'slices-'))]
    tags += [f'params-{info["parameters"]["total"]}', f'width-{cfg.model.dims[0] / 16}',
             f'latent-{cfg.model.dims[-1]}', f'criterion-{cfg.model.get("loss", "vicreg")}',
             f'sim-{cfg.train.sim_coeff}', f'seed-{cfg.seed}']
    if cfg.model.get('loss') == 'multilevel_spectral':
        tags += [f'{k}-{v}' for k, v in cfg.train.spectral.items()]
    elif cfg.model.get('loss') == 'gaussian_matching':
        tags += [f'bcs-{cfg.train.bcs_coeff}', f'slices-{cfg.train.num_slices}']
    else:
        tags += [f'std-{cfg.train.std_coeff}', f'cov-{cfg.train.cov_coeff}']
    cfg.wandb.tags = list(dict.fromkeys(tags))
    cfg.wandb.name = f'{cfg.train.run_name}-p{info["parameters"]["total"]}'
    if args.feasibility:
        if args.recover or args.train_batches < 34 or args.val_batches < 2 or args.report is None:
            raise ValueError('Feasibility needs >=34 train / >=2 val batches, --report, and no --recover')
        cfg.train.resume_save_every_steps = None
        cfg.train.report_every = 10
        cfg.train.run_name = str(cfg.train.run_name) + '-feasibility'
        cfg.wandb.name = f'{cfg.train.run_name}-p{info["parameters"]["total"]}'
        if args.report.exists():
            raise FileExistsError('Choose a fresh feasibility report path')
    with exclusive_output(cfg.out_path):
        resume, done = (None, False) if args.feasibility else recovery_choice(cfg, args.recover)
        if done:
            print('All 30 epochs already completed; no work executed')
            return
        seed_everything(42)
        trainer = (feasibility_class()(cfg, args.train_batches, args.val_batches) if args.feasibility
                   else trainer_class()(cfg, resume=resume))
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        trainer.train()
        torch.cuda.synchronize()
        if args.feasibility:
            # Exclude two startup microsteps, retaining the update at index 32 and diagnostics.
            # Optimizer initialization still contributes to measured peak memory.
            steady = trainer.timings[2:]
            train_step = max(steady)
            val_step = trainer.val_seconds / args.val_batches
            seconds = 30 * (trainer.full_lengths[0] * train_step + trainer.full_lengths[1] * val_step)
            from .tracking import git_info
            source = git_info()
            report = dict(parameters=info['parameters'], config=OmegaConf.to_container(cfg, resolve=True),
                          source_revision=source['commit'], source_dirty=source['dirty'],
                          gpu_name=torch.cuda.get_device_name(0),
                          gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,
                          full_train_batches=trainer.full_lengths[0], full_val_batches=trainer.full_lengths[1],
                          train_batches_measured=len(trainer.timings), train_step_seconds=trainer.timings,
                          startup_microsteps_excluded=2, steady_train_step_max_seconds=train_step,
                          steady_train_step_mean_seconds=sum(steady) / len(steady),
                          val_batches_measured=args.val_batches, validation_seconds=trainer.val_seconds,
                          elapsed_seconds=time.perf_counter()-started,
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                          recommended_hours=math.ceil(seconds * 1.25 / 3600 + 1),
                          walltime_method='30 epochs; max post-startup train step + mean val step; 25% + 1h margin',
                          limitations='Bounded estimate; full validation accumulation, I/O and checkpoint costs can vary')
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open('x') as stream:
                json.dump(report, stream, indent=2)
            print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
