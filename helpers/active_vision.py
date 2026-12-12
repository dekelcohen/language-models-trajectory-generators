"""Bounded acquisition and evidence ledger for a stationary visual target."""

import math
import time
from dataclasses import dataclass, field


def view_key(view):
    camera = view["camera"]
    if camera == "head":
        return (camera,)
    if camera != "wrist":
        raise ValueError("use a head or wrist candidate")
    elevation = float(view.get("elevation_deg", 90.))
    distance = float(view.get("stand_off", .14))
    bearing = view.get("bearing")
    if (not 15. <= elevation <= 90. or not .08 <= distance <= .30
            or (elevation < 90. and (bearing is None or not math.isfinite(bearing)))):
        raise ValueError("need a supported wrist elevation, stand-off, and bearing for oblique views")
    heading = None if elevation == 90. else round(math.degrees(bearing) % 360. / 5.) % 72
    return camera, heading, round(elevation / 5.), round(distance / .02)


def watch_region(sample, center, radius, max_samples, deadline, *, displacement=None):
    """Reacquire a unique target in an observed region without moving a camera."""
    previous = None
    records = []
    for _ in range(max_samples):
        if time.monotonic() >= deadline:
            break
        stamp, hits = sample()
        candidates = [h for h in hits if len(h["position"]) == 3
                      and math.dist(h["position"], center) <= radius]
        current = candidates[0] if len(candidates) == 1 else None
        records.append({"captured_at_monotonic_s": stamp, "hit": current,
                        "candidates_in_region": len(candidates)})
        if current is not None and time.monotonic() < deadline:
            if displacement is None:
                return {"outcome": "visible", "samples": records}
            if previous is not None and stamp > previous[0]:
                distance = math.dist(current["position"], previous[1]["position"])
                if distance >= displacement:
                    return {"outcome": "displaced", "displacement_m": distance, "samples": records}
            previous = stamp, current
        else:
            previous = None
    return {"outcome": "timeout" if time.monotonic() >= deadline else "sample_limit", "samples": records}


@dataclass
class ViewScan:
    deadline: float
    max_views: int
    attempts: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    final_outcome: str | None = None

    def run(self, views, goals, capture, review):
        """Check measured geometry before VLM review, retain each accepted goal's snapshot."""
        for view in views:
            if self._stop(goals):
                break
            if not any(name not in self.evidence for name in view.get("helps", goals)):
                continue
            key = view_key(view)
            if key in self.attempts:
                continue
            self.attempts[key] = {"outcome": "capture_started"}
            frame = capture(view, self.deadline)
            self.attempts[key] = frame
            if frame["outcome"] != "captured" or time.monotonic() >= self.deadline:
                continue
            elevation = frame["elevation_deg"]
            eligible = {name: criterion for name, (criterion, low, high) in goals.items()
                        if name not in self.evidence and low <= elevation <= high}
            if not eligible:
                continue
            accepted = set(review(frame, eligible))
            frame["reviewed_goals"] = list(eligible)
            frame["accepted_goals"] = [name for name in eligible if name in accepted]
            for name in frame["accepted_goals"]:
                self.evidence[name] = frame
        self.final_outcome = self._stop(goals)
        outcome = self.final_outcome or "needs_views"
        return {"outcome": outcome, "evidence": dict(self.evidence),
                "remaining": [name for name in goals if name not in self.evidence],
                "attempts": list(self.attempts.values())}

    def _stop(self, goals):
        if self.final_outcome is not None:
            return self.final_outcome
        if all(name in self.evidence for name in goals):
            return "satisfied"
        if time.monotonic() >= self.deadline:
            return "timeout"
        if len(self.attempts) >= self.max_views:
            return "view_limit"
        return None
