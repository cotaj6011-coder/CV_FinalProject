"""Stage 2 supplementary experiment: retrain without overlapping training images.

Removes every training image listed in audits/stage2_validation_audit.json
(confirmed_pairs[].train) from a COPY of the classification data, copies
submission/Team07_Stage2 to a work directory, and retrains the 2x2 grid there.
The submission folder, its checkpoint and the original dataset are never modified.

Usage:
    python tools/stage2_dedup_experiment.py --data <classification dir> --workdir <empty dir> [--device cuda] [--prepare-only]
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'audits' / 'stage2_validation_audit.json'
STAGE2 = ROOT / 'submission' / 'Team07_Stage2'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True, help='classification/ folder with train/ and validation/')
    parser.add_argument('--workdir', type=Path, required=True, help='new or empty folder for the copies and outputs')
    parser.add_argument('--device', default=None)
    parser.add_argument('--prepare-only', action='store_true', help='build the filtered data and Stage 2 copy, do not train')
    args = parser.parse_args()

    work = args.workdir.resolve()
    if work.exists() and any(work.iterdir()):
        sys.exit(f'workdir must be empty: {work}')
    data, stage = work / 'data', work / 'Stage2'

    shutil.copytree(args.data, data)
    pairs = json.loads(AUDIT.read_text(encoding='utf-8'))['confirmed_pairs']
    removed = sorted({p['train'] for p in pairs})
    for rel in removed:
        (data / rel).unlink()
    counts = {split: sum(1 for f in (data / split).rglob('*') if f.is_file()) for split in ('train', 'validation')}
    print(f'removed {len(removed)} training images; remaining {counts}')

    shutil.copytree(STAGE2, stage, ignore=shutil.ignore_patterns('experiments', '__pycache__'))
    (stage / 'experiments').mkdir()
    if args.prepare_only:
        return
    cmd = [sys.executable, 'src/train.py', '--data', str(data)]
    if args.device:
        cmd += ['--device', args.device]
    subprocess.run(cmd, cwd=stage, check=True)


if __name__ == '__main__':
    main()
