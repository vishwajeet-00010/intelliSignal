"""Green duration choices and timing limits shared by all controllers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

RESPONSIVE = "responsive"
STANDARD = "standard"


@dataclass(frozen=True)
class TimingProfile:
    """One named set of operational timing limits."""

    name: str
    min_green: float
    max_green: float
    durations: Tuple[float, ...]
    max_red_factor: float = 4.0
    description: str = ""

    def __post_init__(self) -> None:
        if self.min_green <= 0:
            raise ValueError("min_green must be positive.")
        if self.max_green < self.min_green:
            raise ValueError("max_green must be at least min_green.")
        if not self.durations:
            raise ValueError("durations must not be empty.")
        if list(self.durations) != sorted(self.durations):
            raise ValueError("durations must be in increasing order.")
        if len(set(self.durations)) != len(self.durations):
            raise ValueError("durations must not repeat a value.")
        if self.durations[0] < self.min_green:
            raise ValueError(
                "the shortest duration ({:g} s) is below min_green ({:g} s)."
                .format(self.durations[0], self.min_green))
        if self.durations[-1] > self.max_green:
            raise ValueError(
                "the longest duration ({:g} s) is above max_green ({:g} s)."
                .format(self.durations[-1], self.max_green))
        if self.max_red_factor <= 0:
            raise ValueError("max_red_factor must be positive.")

    def max_red_seconds(self, preceding_green: float) -> float:
        """The longest continuous red allowed after a green of that length.

        An upper limit. Nothing is required to wait this long, and the
        first red of an episode has no preceding green - see
        `initial_max_red_seconds`.
        """
        return self.max_red_factor * float(preceding_green)

    def initial_max_red_seconds(self) -> float:
        """The limit for a group that has not been green yet.

        There is no preceding green to multiply, so the minimum green is
        used. That is the strictest reading of the rule and it cannot be
        gamed by starting the episode on a very short green.
        """
        return self.max_red_factor * self.min_green

    def red_limit_analysis(self, yellow: float,
                           all_red: float = 0.0) -> Dict[str, Any]:
        """Whether the red limit can ever bind on a two-group junction."""
        clearance = float(yellow) + float(all_red)
        worst_red = self.max_green + clearance
        tightest_limit = self.max_red_factor * self.min_green
        binding = worst_red >= tightest_limit
        return {
            "profile": self.name,
            "clearance_seconds": clearance,
            "worst_case_red_seconds": worst_red,
            "worst_case_formula": "max_green + yellow + all_red",
            "tightest_limit_seconds": tightest_limit,
            "tightest_limit_formula": "max_red_factor x min_green",
            "can_bind": binding,
            "explanation": (
                "On this two-group junction a group's red is exactly the "
                "other group's green plus the clearance, so the worst case "
                "is {:.0f} s. The tightest the limit can ever be is "
                "{:.0f} s, so the rule {}."
                .format(worst_red, tightest_limit,
                        "can bind and is enforced" if binding
                        else "can never bind on this junction")),
        }

    @property
    def cycle_range(self) -> Tuple[float, float]:
        return (2 * self.min_green, 2 * self.max_green)

    def contains_green(self, seconds: float) -> bool:
        return self.min_green - 1e-9 <= seconds <= self.max_green + 1e-9

    def nearest_duration(self, seconds: float) -> float:
        """The menu entry closest to `seconds`. Used to port a fixed plan."""
        return min(self.durations, key=lambda d: abs(d - float(seconds)))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "min_green": self.min_green,
            "max_green": self.max_green,
            "durations": list(self.durations),
            "max_red_factor": self.max_red_factor,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TimingProfile":
        return cls(name=data["name"], min_green=float(data["min_green"]),
                   max_green=float(data["max_green"]),
                   durations=tuple(float(d) for d in data["durations"]),
                   max_red_factor=float(data.get("max_red_factor", 4.0)),
                   description=data.get("description", ""))

    def describe(self) -> str:
        return ("{}: green {:g}-{:g} s, menu {}, red at most {:g}x the "
                "preceding green".format(
                    self.name, self.min_green, self.max_green,
                    "/".join("{:g}".format(d) for d in self.durations),
                    self.max_red_factor))


PROFILES: Dict[str, TimingProfile] = {
    # The operating profile is listed first, so nothing that takes the
    # first entry can end up with the historical one.
    STANDARD: TimingProfile(
        name=STANDARD,
        min_green=15.0, max_green=30.0,
        # Dense where the measured optimum sits and sparse above it: with
        # the Indian fleet's startup lost time the junction's best plans
        # are in the 15-25 s range, so resolution matters at the bottom.
        durations=(15, 16, 17, 18, 20, 22, 25, 30),
        max_red_factor=4.0,
        description=(
            "Conventional signal practice, and what the product runs: a "
            "15 s minimum green, long enough for a pedestrian phase, and "
            "a 30 s maximum so nobody waits through a whole cycle."),
    ),
    RESPONSIVE: TimingProfile(
        name=RESPONSIVE,
        min_green=4.0, max_green=20.0,
        durations=(4, 5, 6, 7, 8, 9, 10, 12, 15, 20),
        max_red_factor=4.0,
        description=(
            "Short greens, as every model up to 23 Nov 2026 was trained. "
            "Kept only so those checkpoints can still be loaded and "
            "explained. It looked like the better regime because the "
            "simulation then had no startup lost time; with the Indian "
            "fleet a 4 s green is the worst plan on the junction."),
    ),
}

#: The 15-30 s profile is the default. With the Indian fleet's startup
#: lost time modelled, a 4 s green gives 61 s of mean waiting against
#: 8 s at the 12 s optimum, so short greens are no longer merely
#: impractical - they are measurably bad. 15 s is the pedestrian-safe
#: minimum and costs about half the difference to that optimum.
DEFAULT_PROFILE = STANDARD


def get_profile(name: Optional[str]) -> TimingProfile:
    """Look a profile up by name.

    `None` gives DEFAULT_PROFILE, which is the one the product operates
    under - `standard`, not the historical `responsive`. The docstring
    used to say the opposite of what the code did, and a caller that
    believed it would have put a four-second green on a junction whose
    minimum is fifteen.
    """
    if name is None:
        return PROFILES[DEFAULT_PROFILE]
    if isinstance(name, TimingProfile):
        return name
    try:
        return PROFILES[str(name)]
    except KeyError:
        raise ValueError(
            "Unknown timing profile {!r}. Available: {}.".format(
                name, ", ".join(sorted(PROFILES))))


def profile_for_durations(durations: Sequence[float]) -> Optional[str]:
    """Which profile a checkpoint's menu belongs to, if any.

    Used to refuse to run a model under a profile it was not trained for -
    a 4 s-green policy loaded into the standard profile is not a
    conservative choice, it is an invalid one.
    """
    wanted = tuple(float(d) for d in durations)
    for name, profile in PROFILES.items():
        if tuple(float(d) for d in profile.durations) == wanted:
            return name
    return None


def compatible(profile: TimingProfile, durations: Sequence[float]) -> bool:
    """Can a checkpoint with this menu be run under this profile?"""
    return all(profile.contains_green(float(d)) for d in durations)
