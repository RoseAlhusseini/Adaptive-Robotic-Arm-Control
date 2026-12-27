"""Runtime-only Pick candidate. Never writes the baseline, models or calibration."""
import ast

VERSION = 'pick_gate_final_candidate_v1'
FAULTS = frozenset(('mass', 'friction', 'actuator', 'combined'))


def adaptation_allowed(controller):
    # A monitor alarm alone is insufficient. A sensor rule or accepted classifier
    # diagnosis enters the existing lock; provisional classifier output does not.
    return controller.locked_diagnosis in FAULTS


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError('Unsupported local V5 source: expected one patch anchor: ' + old[:100])
    return source.replace(old, new, 1)


def build_source(source, variant):
    if variant not in ('baseline', 'gate'):
        raise ValueError(variant)
    ast.parse(source)
    if variant == 'baseline':
        return source
    # Insert into both control entry points, before any post-alarm intervention.
    anchor = '        phase = env.current_phase\n\n        # Never carry a held controller'
    gate = '''        if self.task == "pick_and_place" and not _pick_adaptation_allowed(self):
            env.set_post_shift_adaptation(False, "none", 1.0, 1.0)
            self.held_controller = None
            self.hold_steps_remaining = 0
            self.attention_remaining = 0
            choice = self.v4.decide(env, self.last_info)
            self.last_adaptation_mode = f"diagnosis_observe_only:v4:{choice.reason}"
            return choice.selected, self.last_adaptation_mode, choice.base_decision

'''
    source = replace_once(source, anchor, gate + anchor)
    anchor = '            self.attention_remaining = max(\n'
    source = replace_once(source, anchor, '''            if self.task == "pick_and_place" and not _pick_adaptation_allowed(self):
                env.set_post_shift_adaptation(False, "none", 1.0, 1.0)
                self.attention_remaining = 0
                return state, sig

''' + anchor)
    # Inject after all future imports without touching module-level configuration.
    tree = ast.parse(source)
    future = [n.end_lineno for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == '__future__']
    if not future:
        raise ValueError('Expected future import')
    lines = source.splitlines(keepends=True)
    lines.insert(max(future), '\nfrom pick_gate_frozen import adaptation_allowed as _pick_adaptation_allowed\n')
    result = ''.join(lines)
    compile(result, '<pick candidate>', 'exec')
    return result
