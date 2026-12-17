"""Checkpoint-preserving EdgeVision status, preflight, and continuous execution.

Does not modify research.py, legacy_models.py, existing checkpoints, or plan.json.
"""
import argparse
import datetime as dt
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expected_jobs(root):
    root = Path(root)
    plan = read_json(root / 'plan.json')
    required = {'phase', 'datasets', 'seeds', 'epochs', 'train_size', 'val_size',
                'temperature', 'soft_weight', 'split_seed'}
    if not required <= plan.keys() or plan['phase'] not in {'pilot', 'confirm'}:
        raise ValueError('Unsupported or incomplete campaign plan')
    jobs = []
    for dataset in plan['datasets']:
        for seed in plan['seeds']:
            base = root / dataset / f'seed_{seed}'
            for model in ['W8', 'W16', 'W32', 'W64']:
                jobs.append(dict(path=base / f'{model}_CE', dataset=dataset,
                                 seed=seed, model=model, teacher=None))
            for model in ['W8', 'W16']:
                for teacher in ['W32', 'W64']:
                    jobs.append(dict(path=base / f'{model}_KD_{teacher}',
                                     dataset=dataset, seed=seed, model=model,
                                     teacher=teacher))
    if len({str(j['path']) for j in jobs}) != len(jobs):
        raise ValueError('Duplicate jobs/seeds in plan')
    return plan, jobs


def inspect_campaign(root, check_checkpoint_files=False):
    root = Path(root)
    plan, jobs = expected_jobs(root)
    rows = []
    for job in jobs:
        file = job['path'] / 'progress.json'
        row = dict(job, epoch=0, complete=False, progress=None)
        if file.exists():
            data = read_json(file)
            cfg = data['config']
            expected = dict(dataset=job['dataset'], seed=job['seed'],
                            model=job['model'], teacher_model=job['teacher'],
                            epochs=plan['epochs'], train_size=plan['train_size'],
                            val_size=plan['val_size'], split_seed=plan['split_seed'],
                            temperature=plan['temperature'],
                            soft_weight=plan['soft_weight'] if job['teacher'] else 0.,
                            fake=False)
            for key, value in expected.items():
                if cfg.get(key) != value:
                    raise ValueError(f'{file}: plan/config mismatch in {key}')
            epoch = data['epoch']
            if not isinstance(epoch, int) or not 0 < epoch <= plan['epochs']:
                raise ValueError(f'{file}: invalid epoch')
            history = data['history']
            if [h['epoch'] for h in history] != list(range(1, epoch + 1)):
                raise ValueError(f'{file}: incomplete or duplicated epoch history')
            if abs(max(h['val_accuracy'] for h in history) - data['best_val']) > 1e-8:
                raise ValueError(f'{file}: best validation value disagrees with history')
            if check_checkpoint_files:
                for name in ['last.pt', 'best.pt']:
                    if not (job['path'] / name).is_file():
                        raise ValueError(f'{job["path"]}: missing {name}; recover before continuing')
            row.update(epoch=epoch, complete=epoch == plan['epochs'], progress=data)
        rows.append(row)
    return plan, rows


def show_status(root, verbose=False):
    plan, rows = inspect_campaign(root)
    finished = sum(r['complete'] for r in rows)
    epochs = sum(r['epoch'] for r in rows)
    print(f'{plan["phase"]}: {finished}/{len(rows)} runs complete; '
          f'{epochs}/{len(rows) * plan["epochs"]} saved epochs', flush=True)
    pending = [r for r in rows if not r['complete']]
    if pending:
        first = pending[0]
        print(f'Next: {first["path"].relative_to(root)} '
              f'({first["epoch"]}/{plan["epochs"]} epochs)', flush=True)
    else:
        print('Training complete. Validation and final test remain separate.', flush=True)
    if verbose:
        for row in rows:
            print(f'{row["path"].relative_to(root)}: '
                  f'{row["epoch"]}/{plan["epochs"]}', flush=True)
    return plan, rows


def check_sources(rows, code_dir):
    hashes = {key: sha256(Path(code_dir) / file)
              for key, file in [('code_sha256', 'research.py'),
                                ('models_sha256', 'legacy_models.py')]}
    for row in rows:
        if row['progress']:
            for key, value in hashes.items():
                if row['progress']['config'].get(key) != value:
                    raise ValueError('Training source differs from saved checkpoint. '
                                     'Restore the exact original research.py/legacy_models.py; '
                                     'do not bypass source checks or rewrite checkpoint metadata.')
    return hashes


def check_environment(rows, actual):
    for row in rows:
        if not row['progress']:
            continue
        saved = row['progress']['environment']
        for key in ['torch', 'torchvision', 'numpy']:
            if saved.get(key) != actual.get(key):
                raise ValueError(
                    f'Environment mismatch BEFORE dataset loading: {key} '
                    f'was {saved.get(key)!r}, now {actual.get(key)!r}. '
                    'Restore that environment and restart the runtime, '
                    'or use a separately labeled new campaign. '
                    'Existing checkpoints have not been changed.')
        if bool(saved.get('gpu')) != bool(actual.get('gpu')):
            raise ValueError('CPU/GPU execution changed. Restore the original accelerator '
                             'or use a separate campaign; do not silently mix trajectories.')


def active_training(root):
    """Detect legacy train processes in this Linux runtime before launching another."""
    root = Path(root).resolve()
    found = []
    if not Path('/proc').exists():
        return found
    for entry in Path('/proc').glob('[0-9]*'):
        try:
            args = (entry / 'cmdline').read_bytes().decode().split('\0')
            if '--out' not in args or not any(Path(x).name == 'research.py' for x in args if x):
                continue
            out = Path(args[args.index('--out') + 1]).resolve()
            if out == root or root in out.parents:
                found.append(entry.name)
        except (OSError, UnicodeError, ValueError, IndexError):
            continue
    return found


def log_session(root, event):
    event = dict(time_utc=dt.datetime.now(dt.timezone.utc).isoformat(), **event)
    with (Path(root) / 'runtime_sessions.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(event) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def require_final_test_ready(root, require_opened=False):
    plan, rows = inspect_campaign(root, check_checkpoint_files=True)
    if plan['phase'] != 'confirm' or not all(r['complete'] for r in rows):
        raise ValueError('Final test is closed: finish every planned confirmation run first.')
    if require_opened and not (Path(root) / 'test_opened.json').is_file():
        raise ValueError('Run the explicit final-test stage before benchmark test evaluation.')
    return plan, rows


def execute(root, code_dir, stage, max_jobs=0):
    root = Path(root).resolve()
    code_dir = Path(code_dir).resolve()
    if stage == 'test':
        plan, rows = require_final_test_ready(root)
    else:
        plan, rows = inspect_campaign(root, check_checkpoint_files=True)
        if all(r['complete'] for r in rows):
            show_status(root)
            return
        if plan['phase'] == 'confirm':
            pilot = root.parent / 'pilot_v1'
            if pilot.exists():
                _, pilot_rows = inspect_campaign(pilot)
                if not all(r['complete'] for r in pilot_rows):
                    raise ValueError('Finish/review the pilot before continuing confirmation.')
    hashes = check_sources(rows, code_dir)
    running = active_training(root)
    if running:
        raise ValueError(f'Another training process is active for this campaign (PID {running}). '
                         'Let it finish or stop it before launching this controller.')
    # Import framework packages only after source/plan checks; no dataset is loaded here.
    sys.path.insert(0, str(code_dir))
    runtime = importlib.import_module('research')
    actual = runtime.env()
    check_environment(rows, actual)
    print('Preflight passed before dataset loading:', json.dumps(actual), flush=True)
    import fcntl
    with (root / '.controller.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('A controller already holds this campaign lock.') from None
        command = [sys.executable, '-u', str(code_dir / 'suite.py'),
                   'test' if stage == 'test' else plan['phase'], '--root', str(root),
                   '--max-runs-this-call', str(max_jobs), '--max-epochs-this-call', '0']
        if stage != 'test':
            command += ['--temperature', str(plan['temperature']),
                        '--soft-weight', str(plan['soft_weight'])]
        log_session(root, dict(action=stage, status='start', environment=actual,
                               source_hashes=hashes, command=command))
        result = subprocess.run(command, cwd=code_dir,
                                env={**os.environ, 'PYTHONUNBUFFERED': '1'})
        log_session(root, dict(action=stage, status='end', returncode=result.returncode))
        result.check_returncode()
    show_status(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['status', 'preflight', 'run', 'test'])
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--code-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--max-jobs', type=int, default=0,
                        help='0 continues through all pending jobs; 1 completes one pending model.')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()
    if args.max_jobs < 0:
        parser.error('--max-jobs must be nonnegative')
    if args.action == 'status':
        show_status(args.root, args.verbose)
    elif args.action == 'preflight':
        _, rows = inspect_campaign(args.root, check_checkpoint_files=True)
        check_sources(rows, args.code_dir)
        sys.path.insert(0, str(args.code_dir))
        check_environment(rows, importlib.import_module('research').env())
        print('Preflight passed; no dataset download or training was started.')
    else:
        execute(args.root, args.code_dir, args.action, args.max_jobs)


if __name__ == '__main__':
    main()
