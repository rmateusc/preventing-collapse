"""Validate a real GPU feasibility report and derive a bounded full-run allocation."""
import argparse
import json
import math
import subprocess

from physics_jepa.utils.hydra import compose
from .capacity import describe, validate_controls


def allocation_hours(report, cfg, max_hours, revision):
    validate_controls(cfg)
    if report.get('source_revision') != revision:
        raise ValueError('Feasibility report belongs to a different source revision')
    if report.get('source_dirty') is not False:
        raise ValueError('Use a feasibility report from a clean reviewed source checkout')
    if report.get('parameters') != describe(cfg)['parameters']:
        raise ValueError('Feasibility report has different model parameters')
    previous = report['config']
    current = describe(cfg)['config']
    for key in ('dataset', 'model', 'seed', 'perf'):
        if previous[key] != current[key]:
            raise ValueError(f'Feasibility {key} differs')
    operational = {'report_every', 'resume_save_every_steps', 'run_name'}
    if ({k: v for k, v in previous['train'].items() if k not in operational}
            != {k: v for k, v in current['train'].items() if k not in operational}):
        raise ValueError('Feasibility training coefficients/settings differ')
    if report.get('train_batches_measured', 0) < 34 or report.get('val_batches_measured', 0) < 2:
        raise ValueError('Insufficient bounded feasibility measurement')
    for key in ('peak_allocated_bytes', 'peak_reserved_bytes'):
        if not isinstance(report.get(key), (int, float)) or report[key] <= 0:
            raise ValueError('Missing GPU memory measurement')
    total_memory = report.get('gpu_total_bytes', 0)
    if not isinstance(total_memory, int) or total_memory <= 0 or 'A100' not in report.get('gpu_name', ''):
        raise ValueError('Feasibility must report the actual A100 memory capacity')
    if report['peak_reserved_bytes'] >= total_memory * .95:
        raise ValueError('Insufficient headroom on a 40GB A100; inspect before full submission')
    hours = report.get('recommended_hours')
    if not isinstance(hours, int) or hours < 1 or not math.isfinite(max_hours) or not 1 <= max_hours:
        raise ValueError('Invalid allocation bound')
    if hours > max_hours:
        raise ValueError(f'Estimated {hours}h exceeds confirmed partition/allocation bound {max_hours}h')
    return hours


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--variance', type=float, default=1.)
    parser.add_argument('--max-hours', type=float, required=True)
    args = parser.parse_args()
    overrides = ['train.spectral.variance_coeff=' + str(args.variance)] if args.config.endswith('_spectral.yaml') else []
    cfg = compose(args.config, overrides)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    if subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip():
        raise ValueError('Commit reviewed source before planning full HPC runs')
    with open(args.report) as stream:
        print(allocation_hours(json.load(stream), cfg, args.max_hours, revision))


if __name__ == '__main__':
    main()
