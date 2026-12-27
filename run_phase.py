"""Shared phase import path and non-executing dependency check."""
from pathlib import Path
import argparse, ast, importlib.util, json, runpy, sys
ROOT = Path(__file__).resolve().parent
DIRS = [p / 'code' for p in sorted(ROOT.glob('Phase [1-5] - *'))]
ENTRY = {1:'play_task', 2:'hybrid_residual_rl_v2', 3:'hybrid_residual_rl_v3b_counterfactual_tuned', 4:'hybrid_residual_rl_v4_event_triggered', 5:'hybrid_residual_rl_v5_dynamics_shift'}
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', type=int, choices=ENTRY, required=True)
    parser.add_argument('--check', action='store_true')
    args, rest = parser.parse_known_args()
    if rest[:1] == ["--"]:
        rest = rest[1:]
    if args.check and rest:
        parser.error('--check accepts no experiment arguments')
    for path in reversed(DIRS):
        sys.path.insert(0, str(path))
    local = {p.stem:p for d in DIRS for p in d.glob('*.py')}
    roots = [ENTRY[i] for i in range(1,args.phase+1)]
    checked, missing_local, missing_packages = set(), set(), set()
    known_project = {'pick_gate_frozen'}
    def visit(name):
        if name in checked: return
        checked.add(name)
        for node in ast.walk(ast.parse(local[name].read_text(encoding='utf-8-sig'))):
            imports = [a.name for a in node.names] if isinstance(node, ast.Import) else ([node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for mod in imports:
                top = mod.split('.')[0]
                if top in local: visit(top)
                elif top in known_project: missing_local.add(top)
                elif top not in sys.stdlib_module_names and importlib.util.find_spec(top) is None: missing_packages.add(top)
    for name in roots: visit(name)
    missing_scenes = [name for name in ('push.xml', 'pick_and_place.xml', 'switch.xml') if not (DIRS[0] / name).is_file()]
    status = {'missing_scene_assets': missing_scenes, 'phase': args.phase, 'source_modules_checked':sorted(checked), 'missing_project_modules':sorted(missing_local), 'missing_packages':sorted(missing_packages), 'runtime_executed':False}
    if args.check:
        print(json.dumps(status, indent=2))
        return 2 if missing_local or missing_packages or missing_scenes else 0
    if missing_local or missing_packages or missing_scenes:
        print(json.dumps(status, indent=2)); return 2
    sys.argv = [str(local[ENTRY[args.phase]]), *rest]
    runpy.run_path(sys.argv[0], run_name='__main__')
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
