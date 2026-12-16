"""Apply keep/switch decisions subject to minimum green and clearance times."""

from __future__ import annotations

from typing import List, Tuple

from utils.scenario_builder import (ALL_RED, EW_GREEN, EW_YELLOW,
                                    NS_GREEN, NS_YELLOW)

ACTION_KEEP = 0
ACTION_SWITCH = 1
ACTION_NAMES = {ACTION_KEEP: "KEEP", ACTION_SWITCH: "SWITCH"}

NUM_ACTIONS = 2

# Phase index -> signal state string (16 characters, one per controlled link)
PHASE_NS = 0
PHASE_EW = 1
GREEN_STATE = {PHASE_NS: NS_GREEN, PHASE_EW: EW_GREEN}
YELLOW_STATE = {PHASE_NS: NS_YELLOW, PHASE_EW: EW_YELLOW}
PHASE_NAMES = {PHASE_NS: "North-South green", PHASE_EW: "East-West green"}

NUM_PHASES = 2


class ActionController:
    """Translates an action into the signal states SUMO has to display.

    The controller holds no SUMO connection; it only produces the plan. The
    environment executes that plan, which keeps the timing logic testable
    without starting a simulator.
    """

    def __init__(self, decision_interval: float, yellow_time: float,
                 all_red_time: float, min_green: float, max_green: float,
                 step_length: float = 1.0,
                 clearance_outside_interval: bool = False):
        self.decision_interval = float(decision_interval)
        self.yellow_time = float(yellow_time)
        self.all_red_time = float(all_red_time)
        self.min_green = float(min_green)
        self.max_green = float(max_green)
        self.step_length = float(step_length)
        self.clearance_outside_interval = bool(clearance_outside_interval)

        transition = self.yellow_time + self.all_red_time
        if self.clearance_outside_interval:
            # The clearance is served in ADDITION to the interval, so a
            # switching decision lasts interval + yellow + all-red seconds and
            # always delivers a full interval of green. This decouples the
            # green quantum from the clearance: greens become whole multiples
            # of decision_interval instead of (interval - clearance) + k*interval.
            #
            # Why that matters here: with the clearance inside the interval the
            # reachable greens are {interval - 4, 2*interval - 4, ...}, so the
            # two directions can only ever differ by a whole interval. Measured
            # on heavy traffic, the best fixed plan gives north-south 7 s and
            # east-west 6 s (5.72 s mean waiting against 12.82 s for the best
            # symmetric plan), and a one-second difference between the two
            # directions is unreachable unless the interval is one second.
            if self.decision_interval <= 0:
                raise ValueError("decision_interval must be positive.")
        elif transition >= self.decision_interval:
            raise ValueError(
                "decision_interval ({:.0f} s) must be longer than "
                "yellow + all-red ({:.0f} s), or clearance_outside_interval "
                "must be enabled.".format(self.decision_interval, transition))

        self.phase = PHASE_NS        # the intersection starts North-South green
        self.green_elapsed = 0.0     # seconds the current green has been on
        self.switch_count = 0

    def reset(self, phase: int = PHASE_NS) -> None:
        self.phase = phase
        self.green_elapsed = 0.0
        self.switch_count = 0

    def resolve(self, action: int) -> Tuple[int, dict]:
        """Decide what will actually happen, before touching the simulation.

        Returns the effective action and a small dictionary explaining why it
        differs from the requested one, if it does.
        """
        info = {
            "requested_action": int(action),
            "switch_blocked": False,
            "forced_switch": False,
        }

        if action == ACTION_SWITCH:
            if self.green_elapsed < self.min_green:
                info["switch_blocked"] = True
                return ACTION_KEEP, info
            return ACTION_SWITCH, info

        # action == KEEP
        if self.green_elapsed >= self.max_green:
            info["forced_switch"] = True
            return ACTION_SWITCH, info
        return ACTION_KEEP, info

    def plan(self, effective_action: int) -> List[Tuple[str, int]]:
        """Build the (signal state, number of simulation steps) segments that
        fill exactly one decision interval."""
        total_steps = self._steps(self.decision_interval)

        if effective_action == ACTION_KEEP:
            return [(GREEN_STATE[self.phase], total_steps)]

        yellow_steps = self._steps(self.yellow_time)
        all_red_steps = self._steps(self.all_red_time)
        if self.clearance_outside_interval:
            # The clearance is extra time, not time taken from the green.
            green_steps = total_steps
        else:
            green_steps = total_steps - yellow_steps - all_red_steps

        other = self.other_phase()
        segments = [(YELLOW_STATE[self.phase], yellow_steps)]
        if all_red_steps > 0:
            segments.append((ALL_RED, all_red_steps))
        segments.append((GREEN_STATE[other], green_steps))
        return [(state, steps) for state, steps in segments if steps > 0]

    def commit(self, effective_action: int) -> None:
        """Update the controller's own state after the plan has been run."""
        if effective_action == ACTION_SWITCH:
            self.phase = self.other_phase()
            self.switch_count += 1
            if self.clearance_outside_interval:
                # The clearance did not eat into the green, so the new green
                # has had a full interval.
                self.green_elapsed = self.decision_interval
            else:
                # Only the green part of the interval counted as green time.
                self.green_elapsed = (self.decision_interval
                                      - self.yellow_time - self.all_red_time)
        else:
            self.green_elapsed += self.decision_interval

    def other_phase(self) -> int:
        return PHASE_EW if self.phase == PHASE_NS else PHASE_NS

    def current_state(self) -> str:
        return GREEN_STATE[self.phase]

    def phase_name(self) -> str:
        return PHASE_NAMES[self.phase]

    def _steps(self, seconds: float) -> int:
        return int(round(float(seconds) / self.step_length))
