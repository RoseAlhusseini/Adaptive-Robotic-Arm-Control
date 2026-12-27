"""Headless V5 evaluation with explicit task/detection/diagnosis checks.

Scenario labels are used by this evaluator only, never by the controller.
Results are written after each episode so interrupted work remains inspectable.
"""
import argparse
from collections import Counter
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import tempfile

import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import hybrid_residual_rl_v5_dynamics_shift as v5


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def verify_release():
    root = Path(v5.__file__).resolve().parent
    path = root / 'v5_dynamics_release.json'
    if not path.exists():
        raise SystemExit('No reviewed dynamics release exists yet; finish runtime validation first.')
    release = json.loads(path.read_text(encoding='utf-8'))
    if release.get('status') != 'PASS':
        raise SystemExit('The recorded dynamics release did not pass.')
    for package, expected in release.get('dependency_versions', {}).items():
        if version(package) != expected:
            raise SystemExit(f'Dynamics dependency version changed: {package}; rerun validation.')
    for name, expected in release['artifact_sha256'].items():
        asset = root / name
        if not asset.is_file() or digest(asset) != expected:
            raise SystemExit(f'Dynamics release asset changed or missing: {name}')
    rows = []
    for name in release['episode_evidence']:
        with (root / name).open(encoding='utf-8', newline='') as stream:
            rows.extend(csv.DictReader(stream))
    truth = lambda value: str(value).lower() in ('true', '1', '1.0')
    for row in rows:
        normal = row['shift_type'] == 'normal'
        correct = (truth(row['success']) and not truth(row['false_alarm'])
            and (not truth(row['detected_shift']) if normal else
                 truth(row['shift_applied']) and truth(row['detected_shift']))
            and row['dominant_diagnosis'] == ('none' if normal else row['shift_type'])
            and float(row['steps']) <= release['max_episode_steps'][row['task']])
        if not correct:
            raise SystemExit(f'Failed evidence: {row["task"]} {row["shift_type"]} seed={row["seed"]}')
    expected = {(task, shift): release['episodes_per_case']
        for task in release['tasks'] for shift in v5.SHIFT_TYPES}
    actual = Counter((row['task'], row['shift_type']) for row in rows)
    if dict(actual) != expected:
        raise SystemExit('Dynamics evidence is incomplete or duplicated.')
    print(f'V5 DYNAMICS CHECK PASSED: {len(rows)}/{len(rows)} episodes; '
          'task, detection, diagnosis, budgets and asset hashes match.')
    print('No simulation, training or installation performed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', nargs='+', choices=['all', *v5.v2.TASKS], default=['all'])
    parser.add_argument('--shifts', nargs='+', choices=v5.SHIFT_TYPES, default=list(v5.SHIFT_TYPES))
    parser.add_argument('--episodes', type=int, default=3)
    parser.add_argument('--seed-base', type=int, default=3200000)
    parser.add_argument('--severity', choices=v5.SHIFT_SEVERITIES, default='severe')
    parser.add_argument('--check', action='store_true',
                        help='Verify the reviewed dynamics release and its saved episode evidence; no simulation.')
    args = parser.parse_args()
    if args.check:
        return verify_release()
    if args.episodes < 1:
        parser.error('--episodes must be positive')
    tasks = list(v5.v2.TASKS) if 'all' in args.tasks else args.tasks
    root = Path('results/v5_completion_review')
    root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='runtime_', dir=root))
    provenance = dict(source_sha256=digest(v5.__file__), seed_base=args.seed_base,
                      severity=args.severity, episodes_per_case=args.episodes, tasks={})
    observer_source = Path(v5.__file__).with_name('v5_switch_confirmation.py')
    provenance['switch_confirmation_sha256'] = digest(observer_source)
    for task in tasks:
        provenance['tasks'][task] = dict(
            calibration_sha256=digest(v5.calibration_path(task)),
            diagnoser_sha256=digest(v5.diagnoser_path(task)),
            sindy_sha256=digest(v5.sindy_model_path(task)),
            neural_ode_sha256=digest(v5.node_model_path(task)))
        assets = out / 'assets' / task
        assets.mkdir(parents=True, exist_ok=True)
        (assets / 'dynamics_monitor_calibration.json').write_bytes(v5.calibration_path(task).read_bytes())
        (assets / 'shift_diagnoser.pkl').write_bytes(v5.diagnoser_path(task).read_bytes())
    (out / 'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    (out / 'controller_source.py').write_bytes(Path(v5.__file__).read_bytes())
    (out / 'switch_confirmation_source.py').write_bytes(observer_source.read_bytes())
    print(f'RESULTS: {out.resolve()}', flush=True)
    # Keep traces with this run so later reruns cannot overwrite the evidence.
    v5.RESULTS_ROOT = out / 'traces'
    rows = []
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for task in tasks:
            for shift in args.shifts:
                for ep in range(args.episodes):
                    seed = args.seed_base + 20000 * v5.SHIFT_TYPES.index(shift) + ep
                    row = v5.rollout(task=task, controller_name='v5', shift_type=shift,
                        seed=seed, recovery=True, shift_step=v5.scenario_shift_step(task, 130),
                        disturbance=0.0, shift_severity=args.severity)
                    row.pop('_frames', None)
                    failures = []
                    if not row['success']:
                        failures.append('task_failed')
                    if row['false_alarm']:
                        failures.append('false_alarm')
                    if shift != 'normal':
                        if not row['shift_applied']:
                            failures.append('shift_not_applied')
                        if not row['detected_shift']:
                            failures.append('missed_shift')
                        if row['dominant_diagnosis'] != shift:
                            failures.append('wrong_diagnosis')
                    row.update(episode=ep, validation_passed=not failures,
                               validation_failures='+'.join(failures))
                    rows.append(row)
                    frame = pd.DataFrame(rows)
                    frame.to_csv(out / 'episodes.csv', index=False)
                    summary = frame.groupby(['task', 'shift_type']).agg(
                        episodes=('success', 'size'), success_rate=('success', 'mean'),
                        detection_rate=('detected_shift', 'mean'), false_alarms=('false_alarm', 'sum'),
                        diagnosis_accuracy=('diagnosis_correct', 'mean'),
                        passed=('validation_passed', 'sum')).reset_index()
                    summary.to_csv(out / 'summary.csv', index=False)
                    print(f'{task} {shift} seed={seed}: success={row["success"]} '
                          f'detected={row["detected_shift"]} diagnosis={row["dominant_diagnosis"]} '
                          f'false_alarm={row["false_alarm"]} '
                          f'{"PASS" if not failures else "+".join(failures)}', flush=True)
    print(summary.to_string(index=False), flush=True)
    assets_unchanged = (digest(v5.__file__) == provenance['source_sha256']
                       and digest(observer_source) == provenance['switch_confirmation_sha256'])
    for task in tasks:
        expected = provenance['tasks'][task]
        assets_unchanged &= all(digest(path) == expected[key] for path, key in (
            (v5.calibration_path(task), 'calibration_sha256'),
            (v5.diagnoser_path(task), 'diagnoser_sha256'),
            (v5.sindy_model_path(task), 'sindy_sha256'),
            (v5.node_model_path(task), 'neural_ode_sha256')))
    passed = assets_unchanged and all(row['validation_passed'] for row in rows)
    (out / 'status.json').write_text(json.dumps(dict(complete=True, passed=passed,
        assets_unchanged=assets_unchanged,
        episodes=len(rows), failures=sum(not r['validation_passed'] for r in rows)), indent=2), encoding='utf-8')
    print(f'ALL PASSED: {passed}. REPORT: {out.resolve()}', flush=True)
    raise SystemExit(0 if passed else 1)


if __name__ == '__main__':
    main()
