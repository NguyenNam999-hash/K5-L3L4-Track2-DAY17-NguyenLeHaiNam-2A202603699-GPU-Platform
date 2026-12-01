"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """TODO (section 2, stage 6): scale on the work that is waiting, not on CPU.

    Things a good answer thinks about (no formula given on purpose):
      * how much work one worker clears per decision interval
      * workers that are still starting will help soon, but not now
      * a burst that lasts less than one cold start
      * scaling down too eagerly, then paying the cold start again
    """
    cap = max(obs.capacity, 1e-9)

    # Arrival rate: what was served this second plus how fast the queue grew since last decision.
    prev_t, prev_wait = mem.get("prev", (obs.t, obs.waiting))
    dt = max(obs.t - prev_t, 1)
    lam = max(0.0, obs.running + (obs.waiting - prev_wait) / dt)
    mem["prev"] = (obs.t, obs.waiting)

    # Workers for the steady flow, plus enough to drain the backlog within one decision interval.
    desired = math.ceil((lam + obs.waiting / DECIDE_EVERY) / cap)

    # Scale up at once. Scale down only after the lower recommendation has held for about one
    # cold start: shrinking sooner risks paying the cold start again when the next burst arrives.
    hold = max(DECIDE_EVERY, min(obs.cold_s, 30.0))
    hist = [(t, d) for t, d in mem.get("recs", []) if obs.t - t < hold] + [(obs.t, desired)]
    mem["recs"] = hist
    current = obs.ready + obs.starting
    if desired < current:
        desired = min(current, max(d for _, d in hist))
    return desired


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
