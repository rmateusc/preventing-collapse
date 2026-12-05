#!/usr/bin/env python3
"""Extract observed records from instructor JEPA logs; standard library only."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys

ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
VALIDATION = re.compile(r'\bEpoch\s+(\d+)\s+val loss:\s*(\S+)')
BATCH = re.compile(r'\bbatch\s+(\d+)\s+loss:\s*(\S+)')
FIELDS = ['attempt', 'line_number', 'epoch_index', 'batch_index', 'metric', 'value', 'aggregation']


def parse_log(text):
    """Keep duplicates, zero-based epochs and line locations; never infer a curve."""
    records, warnings, references, markers = [], [], [], []
    attempt = 1
    started = False
    seen = set()
    last_epoch = None
    pending_revision = False
    for number, raw in enumerate(text.splitlines(), 1):
        line = ANSI.sub('', raw).strip()
        if '=== STARTING VICREG BASELINE ===' in line:
            if started:
                attempt += 1
                warnings.append(f'line {number}: multiple training start markers; attempt {attempt}')
            started = True
            last_epoch = None
        if pending_revision:
            if re.fullmatch(r'[0-9a-fA-F]{7,40}', line):
                references.append(dict(kind='git_revision', value=line, line_number=number, attempt=attempt))
            pending_revision = False
        if '=== SOURCE REVISION ===' in line:
            pending_revision = True
        for kind, pattern in [
            ('config_field', r'^(out_path|cache_path|run_name):\s*(.+)$'),
            ('checkpoint_directory', r'all checkpoints saved to\s+(.+)$'),
            ('step_checkpoint_directory', r'checkpoint at step \d+ saved to\s+(.+)$'),
        ]:
            match = re.search(pattern, line)
            if match:
                references.append(dict(kind=kind, value=match.group(0) if kind == 'config_field' else match.group(1),
                                       line_number=number, attempt=attempt))
        # Capture explicit path references, not a guessed reconstruction of the YAML.
        for path in re.findall(r'[^\s\'"=]+\.(?:yaml|yml|pth)\b', line):
            references.append(dict(kind='file_reference', value=path, line_number=number, attempt=attempt))
        if '=== TRAINING COMPLETE ===' in line or 'all checkpoints saved to' in line:
            markers.append(dict(marker='job_complete' if '=== TRAINING COMPLETE ===' in line else 'trainer_finished',
                                attempt=attempt, line_number=number))
        match = VALIDATION.search(line)
        batch = BATCH.search(line) if match is None else None
        if match is None and batch is None:
            if 'val loss:' in line or re.search(r'\bbatch\s+\S+\s+loss:', line):
                warnings.append(f'line {number}: malformed loss record ignored')
            continue
        selected = match if match is not None else batch
        try:
            value = float(selected.group(2))
            if not math.isfinite(value):
                raise ValueError('non-finite')
        except ValueError:
            warnings.append(f'line {number}: non-numeric or non-finite loss ignored')
            continue
        epoch = int(match.group(1)) if match else None
        if match:
            if epoch in seen:
                warnings.append(f'line {number}: duplicate epoch {epoch}; records retained')
            if last_epoch is not None and epoch < last_epoch:
                warnings.append(f'line {number}: epoch index decreased; possible restart (not automatically segmented)')
            seen.add(epoch)
            last_epoch = epoch
        records.append(dict(attempt=attempt, line_number=number, epoch_index=epoch,
                            batch_index=int(batch.group(1)) if batch else None,
                            metric='validation_loss' if match else 'training_batch_loss', value=value,
                            aggregation='mean_of_validation_batch_losses' if match else 'single_batch'))
    if not any(r['metric'] == 'validation_loss' for r in records):
        warnings.append('No valid epoch validation losses found')
    if not any(m['attempt'] == attempt for m in markers):
        warnings.append('Final attempt has no completion marker; completion is unverified')
    if attempt > 1:
        warnings.append('Multiple attempts detected; select an attempt explicitly before scientific use')
    return dict(schema_version=1, records=records, references=references,
                completion_markers=markers, explicit_attempt_count=attempt, warnings=warnings)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='New directory on scratch; existing paths are refused')
    args = parser.parse_args(argv)
    try:
        data = args.log.read_bytes()
        result = parse_log(data.decode('utf-8', errors='replace'))
        result['source'] = dict(path=str(args.log.resolve()), sha256=hashlib.sha256(data).hexdigest(),
                                evidence='parsed_log', encoding='utf-8; invalid bytes replaced')
        # Never overwrite earlier imports or merge separate attempts silently.
        args.output_dir.mkdir(parents=True, exist_ok=False)
        (args.output_dir / 'parsed_log.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        with (args.output_dir / 'pretraining_metrics.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(result['records'])
    except OSError as exc:
        parser.exit(1, f'Error: {exc}\n')
    for warning in result['warnings']:
        print('WARNING: ' + warning, file=sys.stderr)
    print(f"Exported {len(result['records'])} records to {args.output_dir}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
