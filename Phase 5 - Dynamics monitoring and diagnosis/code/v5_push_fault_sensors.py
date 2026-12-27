"""Additional ideal contact-force/encoder and arm-output sensors for push.

Detects changes in repeated stable sliding resistance, not a live model coefficient.
No injected labels, effectiveness, gains, friction or mass parameters are read.
"""
import json
from collections import deque
import numpy as np
import mujoco
from v5_switch_arm_observer import SwitchSensorSuite

VERSION = "push_floor_sliding_resistance_v3"


def plateau_window_metrics(values, cal):
    """Require a full stable window or a tightly repeated upper majority.

    Lower force transients can occur before fully developed sliding. The upper
    cluster needs five of eight samples; alternating low values cannot qualify.
    Its tolerance is learned from stable nominal windows, never shifted data.
    """
    values = np.asarray(values, float)
    spread = float(np.ptp(values))
    full_limit = cal["plateau_relative_spread"] * cal["plateau_reference_force_ratio"]
    upper = np.sort(values)[-int(cal.get("plateau_upper_samples", 5)):]
    upper_spread = float(np.ptp(upper))
    full_stable = spread <= full_limit
    upper_stable = (len(upper) >= int(cal.get("plateau_upper_samples", 5))
                    and upper_spread <= cal.get("plateau_upper_spread_limit", -1.))
    estimate = float(np.median(values if full_stable else upper))
    return full_stable or upper_stable, estimate, spread, upper_spread


def calibrate_push_friction(records):
    valid = [r for r in records if np.isfinite(r.get("push_floor_force_ratio", np.nan))]
    ids = sorted({int(r["episode"]) for r in valid})
    if len(ids) < 8 or len(valid) < 100:
        raise ValueError("Push friction calibration needs >=8 episodes and >=100 valid sliding substeps; inspect nominal_push_friction_substeps.csv")
    cut = int(.7 * len(ids)); train_ids = set(ids[:cut])
    tr = [r["push_floor_force_ratio"] for r in valid if r["episode"] in train_ids]
    va = [r["push_floor_force_ratio"] for r in valid if r["episode"] not in train_ids]
    if len(tr) < 60 or len(va) < 30:
        raise ValueError("Insufficient sliding samples in nominal train/validation episodes")
    reference = float(np.median(tr)); upper = float(max(tr + va))
    if reference < .05:
        raise ValueError("Nominal sliding resistance is insufficiently observable")
    # A low ratio during a transient is not a low-friction estimate. Learn
    # bounds only for repeated stable sliding windows, using nominal data only.
    plateau_reference = float(np.quantile(tr, .9))
    windows = []
    for ep in ids:
        queue = deque(maxlen=8)
        for rec in sorted((x for x in valid if int(x["episode"]) == ep), key=lambda x:float(x["time"])):
            if queue and float(rec["time"]) - float(queue[-1]["time"]) > .04 + 1e-9: queue.clear()
            queue.append(rec)
            if len(queue) < 8: continue
            if float(queue[-1]["time"]) - float(queue[0]["time"]) > .1 + 1e-9: continue
            values = np.array([x["push_floor_force_ratio"] for x in queue])
            if np.ptp(values) <= .03 * plateau_reference:
                windows.append(dict(episode=ep, ratio=float(np.median(values)),
                    upper_spread=float(np.ptp(np.sort(values)[-5:]))))
    train_windows = [x["ratio"] for x in windows if x["episode"] in train_ids]
    validation_windows = [x["ratio"] for x in windows if x["episode"] not in train_ids]
    if (len(train_windows) < 10 or len(validation_windows) < 3
        or len({x["episode"] for x in windows if x["episode"] in train_ids}) < 3
        or len({x["episode"] for x in windows if x["episode"] not in train_ids}) < 2):
        raise ValueError("Insufficient repeated stable nominal sliding windows in train/validation; retain existing calibration")
    upper_spread_limit = max(1e-6 * plateau_reference,
                             max(x["upper_spread"] for x in windows))
    metrics_cal = dict(plateau_relative_spread=.03,
        plateau_reference_force_ratio=plateau_reference, plateau_upper_samples=5,
        plateau_upper_spread_limit=upper_spread_limit)
    # Recompute bounds with the same combined eligibility used online. A new
    # branch must not silently admit low nominal transients below the old bound.
    windows = []
    for ep in ids:
        queue = deque(maxlen=8)
        for rec in sorted((x for x in valid if int(x["episode"]) == ep), key=lambda x:float(x["time"])):
            if queue and float(rec["time"]) - float(queue[-1]["time"]) > .04 + 1e-9: queue.clear()
            queue.append(rec)
            if len(queue) < 8 or float(queue[-1]["time"]) - float(queue[0]["time"]) > .1 + 1e-9: continue
            stable, estimate, _, _ = plateau_window_metrics(
                [x["push_floor_force_ratio"] for x in queue], metrics_cal)
            if stable: windows.append(dict(episode=ep, ratio=estimate))
    train_windows = [x["ratio"] for x in windows if x["episode"] in train_ids]
    validation_windows = [x["ratio"] for x in windows if x["episode"] not in train_ids]
    lower = min(.8 * plateau_reference, float(min(train_windows + validation_windows)) - .05)
    if lower <= 0:
        raise ValueError("Nominal stable sliding data cannot support a positive lower bound")
    return dict(version=VERSION, enabled=True, reference_force_ratio=reference,
        upper_force_ratio=max(1.25 * upper, upper + .10), minimum_slip_m_s=.01,
        minimum_valid_substeps=3, minimum_bad_fraction=.8, confirm_control_steps=3,
        train_episodes=ids[:cut], validation_episodes=ids[cut:],
        train_samples=len(tr), validation_samples=len(va), nominal_max_force_ratio=upper,
        lower_force_ratio=lower, plateau_reference_force_ratio=plateau_reference,
        plateau_window_samples=8, plateau_max_span_s=.1, plateau_max_gap_s=.04,
        plateau_relative_spread=.03, plateau_confirm_windows=3,
        plateau_upper_samples=5, plateau_upper_spread_limit=upper_spread_limit,
        plateau_train_windows=len(train_windows), plateau_validation_windows=len(validation_windows),
        plateau_episodes=sorted({x["episode"] for x in windows}),
        scope="effective_sliding_resistance_with_nominal_upper_majority_v3")


class PushFrictionObserver:
    def __init__(self, cal=None, collect=False, enabled=True):
        self.cal = dict(cal or {}); self.collect = bool(collect)
        self.enabled = bool(enabled and self.cal.get("enabled") and self.cal.get("version") == VERSION)
        if self.enabled and (not np.isfinite(self.cal.get("upper_force_ratio", np.nan)) or self.cal["upper_force_ratio"] <= 0):
            raise ValueError("Invalid push sliding-resistance threshold")
        self.records = []; self.trace_enabled = False; self.reset()

    def reset(self, episode=0):
        self.episode = int(episode); self.count = 0; self.confirmed = False
        self.trace_rows = []
        self.frame = []; self.total = 0; self.status = "not_sampled"
        self.plateau_samples = deque(maxlen=int(self.cal.get("plateau_window_samples", 8)))
        self.plateau_count = 0; self.plateau_estimate = float("nan")
        self.plateau_direction = "none"; self.last_sample_time = None

    def before_physics(self, base):
        dof = int(base.cube_dof_adr); bid = int(base.cube_bid)
        return (np.asarray(base.data.qvel[dof:dof+3], float).copy(),
                np.asarray(base.data.xmat[bid], float).reshape(3,3) @ np.asarray(base.data.qvel[dof+3:dof+6], float),
                np.asarray(base.data.xpos[bid], float).copy())

    def after_physics(self, base, state):
        if not self.trace_enabled:
            return self._capture_physics(base, state)
        previous_time = self.last_sample_time
        self._trace_contact_details = []
        try:
            return self._capture_physics(base, state)
        finally:
            now = float(base.data.time)
            valid = self.status == "valid"
            values = np.array([r["push_floor_force_ratio"] for r in self.plateau_samples])
            size = len(values)
            span = now - float(self.plateau_samples[0]["time"]) if size else float("nan")
            spread = float(np.ptp(values)) if size else float("nan")
            stable, _, _, upper_spread = plateau_window_metrics(values, self.cal) if size and self.enabled else (False, float("nan"), spread, float("nan"))
            spread_limit = self.cal.get("plateau_relative_spread", .03) * self.cal.get("plateau_reference_force_ratio",float("nan"))
            if not valid: reason = "sensor:" + self.status
            elif not self.enabled: reason = "observer_disabled"
            elif size < self.plateau_samples.maxlen: reason = "insufficient_samples"
            elif span > self.cal.get("plateau_max_span_s", .1) + 1e-9: reason = "window_too_old"
            elif not stable: reason = "ratio_not_stable"
            elif self.plateau_direction == "none": reason = "within_nominal_bounds"
            elif self.plateau_count >= self.cal.get("plateau_confirm_windows",3): reason = "confirmed:" + self.plateau_direction
            else: reason = "candidate:" + self.plateau_direction
            row = dict(control_step=int(getattr(base,"_step_count",0))+1, substep=self.total,
                time=now, sensor_valid=valid, sensor_status=self.status,
                gap_from_previous_valid_s=now-previous_time if previous_time is not None else float("nan"),
                window_samples=size, window_required=self.plateau_samples.maxlen,
                window_span_s=span, window_max_span_s=self.cal.get("plateau_max_span_s",.1),
                ratio_spread=spread, ratio_spread_limit=spread_limit,
                upper_cluster_spread=upper_spread,
                upper_cluster_spread_limit=self.cal.get("plateau_upper_spread_limit",float("nan")),
                upper_cluster_required=self.cal.get("plateau_upper_samples",5),
                window_ratio_min=float(values.min()) if size else float("nan"),
                window_ratio_max=float(values.max()) if size else float("nan"),
                plateau_estimate=self.plateau_estimate, plateau_count=self.plateau_count,
                plateau_direction=self.plateau_direction, shift_confirmed=self.confirmed,
                lower_force_ratio=self.cal.get("lower_force_ratio",float("nan")),
                upper_force_ratio=self.cal.get("upper_force_ratio",float("nan")), decision_reason=reason,
                contact_details_json=json.dumps(self._trace_contact_details))
            if valid and self.frame: row.update(self.frame[-1])
            self.trace_rows.append(row)

    def _capture_physics(self, base, state):
        self.total += 1
        now = float(base.data.time)
        if self.last_sample_time is not None and now - self.last_sample_time > float(self.cal.get("plateau_max_gap_s", .04)) + 1e-9:
            self.plateau_samples.clear(); self.plateau_count = 0; self.plateau_direction = "none"
        if not (self.enabled or self.collect): self.status = "disabled"; return
        velocity, angular, center = state
        if not np.all(np.isfinite(np.r_[velocity, angular, center])):
            self.status = "nonfinite_encoder"; return
        m, d = base.model, base.data; cube = int(base.cube_geom_id)
        normal_sum = tangent_sum = 0.; slips = []
        for i in range(int(d.ncon)):
            c = d.contact[i]; g1, g2 = int(c.geom1), int(c.geom2)
            other = g2 if g1 == cube else g1 if g2 == cube else -1
            if other < 0 or int(c.efc_address) < 0: continue
            # Only static world planes. Robot contacts are deliberately excluded.
            if int(m.geom_bodyid[other]) != 0 or int(m.geom_type[other]) != int(mujoco.mjtGeom.mjGEOM_PLANE): continue
            if int(c.dim) != 3:
                self.status = "unsupported_contact_dimension"; return
            frame = np.asarray(c.frame, float).reshape(3,3); normal = frame[0]
            if abs(normal[2]) < .99:
                self.status = "nonhorizontal_floor"; return
            local = np.zeros(6); mujoco.mj_contactForce(m,d,i,local)
            if not np.all(np.isfinite(local)):
                self.status = "nonfinite_force"; return
            if local[0] <= .05: continue
            # Use the pre-integration twist with contact geometry from that solve.
            point_v = velocity + np.cross(angular, np.asarray(c.pos,float) - center)
            tangent_v = point_v - normal * float(point_v @ normal)
            speed = float(np.linalg.norm(tangent_v))
            if self.trace_enabled:
                sample_sign = -1. if g1 == cube else 1.
                measured_tangent = sample_sign * frame[1:].T @ local[1:3]
                measured_norm = float(np.linalg.norm(measured_tangent))
                opposition = float(-measured_tangent @ tangent_v) / max(measured_norm * speed,1e-12)
                self._trace_contact_details.append(dict(contact_index=i, normal_force_n=float(local[0]),
                    tangent_force_n=measured_norm, point_slip_m_s=speed, opposition_cosine=opposition,
                    measured_force_ratio=measured_norm/float(local[0])))
            if speed < float(self.cal.get("minimum_slip_m_s", .01)):
                self.status = "not_sliding"; return
            sign = -1. if g1 == cube else 1.
            tangent_f = sign * frame[1:].T @ local[1:3]
            tangential = float(np.linalg.norm(tangent_f))
            if tangential < 1e-7 or float(-tangent_f @ tangent_v)/(tangential * speed) < .9:
                self.status = "force_not_opposing_slip"; return
            normal_sum += float(local[0]); tangent_sum += tangential; slips.append(speed)
        if normal_sum < .2 or not slips:
            self.status = "no_loaded_floor_contact"; return
        ratio = tangent_sum / normal_sum
        if not np.isfinite(ratio) or ratio > 10.:
            self.status = "invalid_force_ratio"; return
        record = dict(episode=self.episode, time=float(d.time), push_floor_force_ratio=ratio,
                      push_floor_normal_force_n=normal_sum, push_floor_tangent_force_n=tangent_sum,
                      push_floor_slip_m_s=float(np.min(slips)))
        if self.collect: self.records.append(record)
        self.frame.append(record); self.status = "valid"
        self._observe_plateau(record)

    def _observe_plateau(self, record):
        now = float(record["time"])
        if self.last_sample_time is not None and (now <= self.last_sample_time or now - self.last_sample_time > float(self.cal.get("plateau_max_gap_s", .04)) + 1e-9):
            self.plateau_samples.clear(); self.plateau_count = 0; self.plateau_direction = "none"
        self.last_sample_time = now
        self.plateau_samples.append(record)
        self.plateau_estimate = float("nan")
        if not self.enabled or "lower_force_ratio" not in self.cal: return
        if len(self.plateau_samples) < self.plateau_samples.maxlen: return
        values = np.array([x["push_floor_force_ratio"] for x in self.plateau_samples])
        span = now - float(self.plateau_samples[0]["time"])
        stable, estimate, _, _ = plateau_window_metrics(values, self.cal)
        stable = bool(stable and span <= float(self.cal.get("plateau_max_span_s", .1)) + 1e-9)
        direction = ("lower" if estimate < self.cal["lower_force_ratio"] else
                     "upper" if estimate > self.cal["upper_force_ratio"] else "none") if stable else "none"
        if stable: self.plateau_estimate = estimate
        if direction == "none": self.plateau_count = 0
        elif direction == self.plateau_direction: self.plateau_count += 1
        else: self.plateau_count = 1
        self.plateau_direction = direction
        self.confirmed = self.confirmed or self.plateau_count >= int(self.cal.get("plateau_confirm_windows",3))

    def finish_frame(self):
        threshold = self.cal.get("upper_force_ratio", float("nan"))
        bad = sum(r["push_floor_force_ratio"] > threshold for r in self.frame)
        minimum = int(self.cal.get("minimum_valid_substeps", 3))
        fraction = bad / max(1,len(self.frame))
        frame_bad = bool(self.enabled and len(self.frame) >= minimum and bad >= minimum
                         and fraction >= float(self.cal.get("minimum_bad_fraction", .8)))
        self.count = self.count + 1 if frame_bad else 0
        self.confirmed = self.confirmed or self.count >= int(self.cal.get("confirm_control_steps",3))
        out = dict(push_friction_observer_enabled=self.enabled, push_friction_sensor_valid=bool(self.frame),
            push_friction_sensor_status=self.status, push_friction_shift_confirmed=self.confirmed,
            push_friction_confirm_count=max(self.count,self.plateau_count), push_friction_bad_fraction=fraction,
            push_friction_plateau_count=self.plateau_count, push_friction_plateau_estimate=self.plateau_estimate,
            push_friction_plateau_direction=self.plateau_direction,
            push_friction_lower_force_ratio=self.cal.get("lower_force_ratio",float("nan")),
            push_friction_valid_substeps=len(self.frame), push_friction_total_substeps=self.total,
            push_friction_upper_force_ratio=threshold, push_friction_frame_bad=frame_bad)
        for key in ["push_floor_force_ratio", "push_floor_normal_force_n", "push_floor_tangent_force_n", "push_floor_slip_m_s"]:
            out[key] = float(np.median([r[key] for r in self.frame])) if self.frame else float("nan")
        self.frame = []; self.total = 0; self.status = "not_sampled"
        return out


class PushSensorSuite(SwitchSensorSuite):
    def __init__(self, friction_cal=None, arm_cal=None, collect=False, arm_enabled=True, friction_enabled=True):
        self.friction = PushFrictionObserver(friction_cal, collect, friction_enabled)
        super().__init__(arm_cal=arm_cal, collect=collect, arm_enabled=arm_enabled, button_enabled=False)

    def reset(self, episode=0):
        super().reset(episode); self.friction.reset(episode)

    def attach(self, env):
        if env.task == "push": env.base.switch_sensor_callback = self

    def __call__(self, base, position, velocity):
        pass

    def before_physics(self, base):
        return super().before_physics(base), self.friction.before_physics(base)

    def after_physics(self, base, state):
        arm, floor = state
        super().after_physics(base, arm); self.friction.after_physics(base, floor)

    def finish_frame(self):
        out = super().finish_frame(); out.update(self.friction.finish_frame()); return out
