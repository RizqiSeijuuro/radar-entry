#!/usr/bin/env python3
"""Undervisited Radar: Rank the Next Roblox Breakout.

Reads one JSON snapshot of Roblox game records and writes a ranked shortlist
of at most 10 "eligible" game ids (visits < 25,000) that look most likely to
reach 100,000 total visits within 30 days of the snapshot.

I/O contract (make.fun program/v1 harness):
  - The grader runs this script once per test case with argv = ["python3",
    "main.py"], cwd "/bot", stdin /dev/null. It mounts a fresh read-only
    directory at /input holding exactly one "<id>.in" file for the case, and
    expects the answer written to "/output/<id>.out". There is no CLI
    argument carrying the path.
  - For local testing convenience only (never used by the real grader) this
    script also accepts an explicit input path as argv[1] and an explicit
    output path as argv[2], and falls back to stdin / stdout when neither
    /input nor an argv path is available.

Everything below is a deterministic, stdlib-only heuristic: no randomness,
no network, no third-party packages. Running it twice on the same input
byte-for-byte reproduces the same output.
"""

import json
import math
import os
import sys

# --------------------------------------------------------------------------
# Tunable model parameters, calibrated against the 12 public practice
# snapshots in examples/reference/ (three quiet, three normal, three viral,
# three "nothing broke out" weeks).
# --------------------------------------------------------------------------

# Weights for the per-game composite score (see `raw_features`). Every
# weight is applied to that feature's percentile rank *within this
# snapshot's eligible games*, so the composite score is always a weighted
# average of values in [0, 1].
FEATURE_WEIGHTS = {
    "fade": 2.163,        # last day's visits vs. the window's peak day: still rising, not faded
    "fav_ratio": 1.576,   # favorites / visits: a stickiness / quality signal
    "proj_log": 0.661,    # log of a 30-day exponential growth projection vs. the 100k gap
    "youth": 0.630,       # 1 / (days_since_release + 1): younger launches score higher
    "session": 0.371,     # avg_session_min: longer sessions hint at staying power
    "momentum": 0.213,    # last day's visits vs. the 14-day mean
    "growth_log": 0.193,  # log ratio of the second half vs. the first half of the window
    "accel_log": 0.108,   # log ratio of the last 3 days vs. the previous 3 days
    "rel_slope": 0.057,   # linear trend slope over the window, relative to mean daily visits
}

# Whole-platform mood gate: the average daily visits across *every* game in
# the snapshot (eligible or not), second half of the window vs. the first
# half. Practice data shows "nothing broke out" weeks sit distinctly below
# ~0.08 while every week that had breakouts sits above it.
GATE_NOTHING = 0.087
# Softer breakpoints used only to size the shortlist (how many picks to
# surface), not to decide whether to pick at all.
GATE_QUIET = 0.267
GATE_NORMAL = 0.574

# How many picks to output once the nothing-gate says "something is
# happening", scaled by how strongly the platform is trending up.
L_QUIET = 5
L_NORMAL = 8
L_VIRAL = 10

MAX_PICKS = 10
ELIGIBLE_VISITS_CEILING = 25000
BREAKOUT_TARGET_VISITS = 100000
FORECAST_DAYS = 30


# --------------------------------------------------------------------------
# Feature engineering
# --------------------------------------------------------------------------

def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _lin_slope(dv):
    """Least-squares slope of dv against its day index (0-based)."""
    n = len(dv)
    if n < 2:
        return 0.0
    xs = list(range(n))
    mx = _mean(xs)
    my = _mean(dv)
    num = sum((xs[i] - mx) * (dv[i] - my) for i in range(n))
    den = sum((xs[i] - mx) ** 2 for i in range(n))
    return num / den if den else 0.0


def _recent_windows(dv):
    """(last-3-day mean, previous-3-day mean), tolerant of short histories."""
    n = len(dv)
    last3 = dv[-3:]
    prev3 = dv[-6:-3] if n >= 6 else dv[:max(0, n - 3)]
    return _mean(last3), _mean(prev3)


def _projected_ratio(visits, dv):
    """Project ~FORECAST_DAYS of future visits from the recent trend and
    compare it against the gap remaining to BREAKOUT_TARGET_VISITS.

    Uses the ratio of the last-3-day average to the previous-3-day average
    as a per-day compounding growth rate (clamped to a sane range), then
    sums a geometric series forward. A ratio near/under 1 (flat or
    declining games) only accumulates ~last_day * FORECAST_DAYS, a strongly
    accelerating game projects much more.
    """
    l3m, p3m = _recent_windows(dv)
    last_day = dv[-1] if dv else 0
    if p3m <= 0.5:
        r = 0.15 if l3m > 0 else 0.0
    else:
        ratio = l3m / p3m
        ratio = max(0.2, min(ratio, 4.0))
        r = ratio ** (1.0 / 3.0) - 1.0
    r = max(-0.25, min(r, 0.60))
    base = max(last_day, l3m)
    if abs(r) < 1e-9:
        proj = base * FORECAST_DAYS
    else:
        proj = base * ((1 + r) * (((1 + r) ** FORECAST_DAYS - 1) / r))
    gap = max(BREAKOUT_TARGET_VISITS - visits, 1)
    return proj / gap


def raw_features(game):
    dv = game["daily_visits"]
    n = len(dv)
    half = n // 2
    first_mean = _mean(dv[:half]) if half else 0.0
    second_mean = _mean(dv[half:]) if n - half else 0.0
    growth_log = math.log((second_mean + 1.0) / (first_mean + 1.0))

    l3m, p3m = _recent_windows(dv)
    accel_log = math.log((l3m + 1.0) / (p3m + 1.0))

    slope = _lin_slope(dv)
    rel_slope = slope / (_mean(dv) + 1.0)

    visits = game["visits"]
    fav_ratio = game["favorites"] / (visits + 1.0)
    session = game["avg_session_min"]
    youth = 1.0 / (game["days_since_release"] + 1.0)
    momentum = (dv[-1] if dv else 0) / (_mean(dv) + 1.0)
    proj_log = math.log(_projected_ratio(visits, dv) + 0.01)
    peak = max(dv) if dv else 0
    fade = (dv[-1] if dv else 0) / (peak + 1.0)

    return {
        "growth_log": growth_log,
        "accel_log": accel_log,
        "rel_slope": rel_slope,
        "fav_ratio": fav_ratio,
        "session": session,
        "youth": youth,
        "momentum": momentum,
        "proj_log": proj_log,
        "fade": fade,
    }


def percentile_ranks(values):
    """Average-rank percentile in [0, 1] for each value, tie-aware, stable."""
    n = len(values)
    if n == 0:
        return []
    if n == 1:
        return [0.0]
    order = sorted(range(n), key=lambda i: values[i])
    pct = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0
        p = avg_rank / (n - 1)
        for k in range(i, j + 1):
            pct[order[k]] = p
        i = j + 1
    return pct


def platform_growth(games):
    """Second-half vs. first-half relative change of total daily visits,
    across every game in the snapshot (the whole-platform mood signal)."""
    if not games:
        return 0.0
    n_days = len(games[0].get("daily_visits") or [])
    if n_days < 2:
        return 0.0
    totals = [0] * n_days
    for g in games:
        dv = g.get("daily_visits") or []
        for i in range(min(n_days, len(dv))):
            totals[i] += dv[i]
    half = n_days // 2
    first = totals[:half]
    second = totals[half:]
    pf = _mean(first)
    ps = _mean(second)
    return (ps - pf) / (pf + 1.0)


# --------------------------------------------------------------------------
# Ranking
# --------------------------------------------------------------------------

def rank_eligible_games(snapshot):
    games = snapshot.get("games") or []
    eligible = [g for g in games if g.get("visits", 0) < ELIGIBLE_VISITS_CEILING]
    if not eligible:
        return [], 0.0

    feats = {g["id"]: raw_features(g) for g in eligible}
    ids = [g["id"] for g in eligible]

    pct_by_feature = {}
    for key in FEATURE_WEIGHTS:
        values = [feats[i][key] for i in ids]
        pct_by_feature[key] = dict(zip(ids, percentile_ranks(values)))

    wsum = sum(FEATURE_WEIGHTS.values()) or 1.0
    scored = []
    for gid in ids:
        score = sum(FEATURE_WEIGHTS[k] * pct_by_feature[k][gid] for k in FEATURE_WEIGHTS) / wsum
        scored.append((gid, score))

    # Highest score first; break ties on the id string so the order is
    # fully deterministic regardless of dict/set iteration quirks.
    scored.sort(key=lambda kv: (-kv[1], kv[0]))

    pg = platform_growth(games)
    return scored, pg


def pick_shortlist(snapshot):
    scored, pg = rank_eligible_games(snapshot)
    if not scored:
        return []
    if pg < GATE_NOTHING:
        return []
    if pg < GATE_QUIET:
        limit = L_QUIET
    elif pg < GATE_NORMAL:
        limit = L_NORMAL
    else:
        limit = L_VIRAL
    limit = min(limit, MAX_PICKS, len(scored))
    return [gid for gid, _ in scored[:limit]]


# --------------------------------------------------------------------------
# I/O wiring
# --------------------------------------------------------------------------

def find_input_path():
    """Where to read the snapshot from.

    The real grader never passes a CLI argument: it mounts exactly one
    "<id>.in" file under /input. argv[1] is accepted only as a local-testing
    convenience (e.g. running `python3 main.py path/to/case.in` by hand).
    """
    if len(sys.argv) > 1 and sys.argv[1] != "-":
        return sys.argv[1]
    in_dir = "/input"
    try:
        if os.path.isdir(in_dir):
            candidates = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
            if candidates:
                return os.path.join(in_dir, candidates[0])
    except OSError:
        pass
    return None


def case_id_of(path):
    if not path:
        return None
    base = os.path.basename(path)
    if base.endswith(".in"):
        base = base[:-3]
    return base or None


def find_output_path(case_id):
    if len(sys.argv) > 2 and sys.argv[2] != "-":
        return sys.argv[2]
    if case_id is None:
        return None
    out_dir = "/output"
    try:
        os.makedirs(out_dir, exist_ok=True)
        return os.path.join(out_dir, f"{case_id}.out")
    except OSError:
        return None


def read_snapshot_text():
    path = find_input_path()
    if path is not None:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        text = sys.stdin.read()
    return text, case_id_of(path)


def write_answer(picks, case_id):
    payload = json.dumps({"ranked": picks}, separators=(",", ":")) + "\n"
    out_path = find_output_path(case_id)
    if out_path is not None:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(payload)
    else:
        sys.stdout.write(payload)


def main():
    text, case_id = read_snapshot_text()
    text = text.lstrip("\ufeff")
    try:
        snapshot = json.loads(text)
        picks = pick_shortlist(snapshot)
    except Exception:
        # Never crash the case: an empty list is a valid, safe fallback.
        picks = []
    write_answer(picks, case_id)


if __name__ == "__main__":
    main()
