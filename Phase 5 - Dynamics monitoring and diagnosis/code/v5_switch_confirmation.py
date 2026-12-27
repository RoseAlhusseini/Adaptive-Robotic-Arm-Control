"""Bounded confirmation across brief gaps in button tactile measurements.

The measured features and nominal force model remain unchanged. Missing
measurements are not shift evidence. Only consecutive VALID above-threshold
samples count, with a bounded gap and total duration. A valid normal reading
resets immediately. This module does not use scenario labels or live parameters.
"""
from v5_switch_dynamics_observer import SwitchDynamicsObserver as BaseObserver


class SwitchDynamicsObserver(BaseObserver):
    MAX_VALID_GAP_S = 0.04
    MAX_CONFIRM_SPAN_S = 0.10
    STRONG_FORCE_RATIO = 4.0
    STRONG_CONFIRM_SAMPLES = 3
    SOFT_GAPS = {"near_joint_limit", "stationary_button", "no_force_bearing_contact"}

    def reset(self, episode=0):
        super().reset(episode)
        self.valid_count = 0
        self.strong_valid_count = 0
        self.first_valid_time = None
        self.last_valid_time = None
        self.frame_max_valid_count = 0

    def _clear_candidate(self):
        self.valid_count = 0
        self.strong_valid_count = 0
        self.first_valid_time = self.last_valid_time = None

    def capture(self, base, position, velocity):
        previous_length = len(self.frame)
        previously_confirmed = self.confirmed
        super().capture(base, position, velocity)
        self.confirmed = previously_confirmed
        now = float(base.data.time)
        if (self.last_valid_time is not None
            and (now < self.last_valid_time
                 or now - self.last_valid_time > self.MAX_VALID_GAP_S + 1e-9
                 or now - self.first_valid_time > self.MAX_CONFIRM_SPAN_S + 1e-9)):
            self._clear_candidate()
        if len(self.frame) > previous_length:
            sample = self.frame[-1]
            if self.enabled and sample["ratio"] > 1.0:
                if self.valid_count == 0:
                    self.first_valid_time = now
                self.last_valid_time = now
                self.valid_count += 1
                # Short button contacts may contain only a few valid solver
                # samples before reaching the joint stop. Three consecutive
                # valid errors at least four times the unchanged nominal force
                # bound confirm a strong event; weaker evidence still needs
                # all five samples. Gaps and normal/hard-invalid readings keep
                # the same reset rules as the ordinary persistence path.
                self.strong_valid_count = (self.strong_valid_count + 1
                    if sample["ratio"] >= self.STRONG_FORCE_RATIO else 0)
                self.frame_max_valid_count = max(self.frame_max_valid_count, self.valid_count)
                if (self.valid_count >= int(self.cal.get("confirm_substeps", 5))
                    or self.strong_valid_count >= self.STRONG_CONFIRM_SAMPLES):
                    self.confirmed = True
            else:
                self._clear_candidate()
        elif self.frame_status not in self.SOFT_GAPS:
            # Unsupported support or unmeasured forces must break confirmation.
            self._clear_candidate()

    def finish_frame(self):
        result = super().finish_frame()
        result.update({"switch_shift_confirm_count": self.valid_count,
                       "switch_frame_max_confirm_count": self.frame_max_valid_count,
                       "switch_confirmation_policy": "consecutive_valid_bounded_gaps_strong_v3",
                       "switch_strong_confirm_count": self.strong_valid_count,
                       "switch_confirmation_max_gap_s": self.MAX_VALID_GAP_S,
                       "switch_confirmation_max_span_s": self.MAX_CONFIRM_SPAN_S,
                       "switch_sensor_last_substep_status": result["switch_sensor_status"]})
        # A frame can contain valid samples followed by a rejected substep.
        # Keep both facts visible rather than marking the whole frame invalid.
        if result["switch_sensor_valid"]:
            result["switch_sensor_status"] = "valid_partial" if result["switch_sensor_valid_fraction"] < 1.0 else "valid"
        self.frame_max_valid_count = 0
        return result
