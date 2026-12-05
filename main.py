#!/usr/bin/env python3
"""Undervisited Radar - rank the Roblox games most likely to break out.

Contest contract (make.fun program/v1 harness, "undervisited radar"):
  * The grader drops exactly one snapshot file, "<case-id>.in", into a
    read-only /input directory and expects the answer written to
    "/output/<case-id>.out". It launches us as `python3 main.py` with
    stdin closed and does not look at stdout, so the real run path is
    file-in / file-out, never argv.
  * A snapshot is one JSON object: {"snapshot_date": ..., "games": [...]}.
    Each game carries id/name/creator/visits/favorites/avg_session_min/
    days_since_release/daily_visits (14 numbers, oldest first).
  * A game is "eligible" once its total visits are under 25,000. We must
    answer with at most 10 eligible ids, ranked most-confident-first, that
    we expect to cross 100,000 total visits within 30 days of the
    snapshot. An empty list is a legal (and sometimes the best) answer.
  * For local poking around only, we also accept an input path as argv[1]
    and an output path as argv[2], and fall back to stdin/stdout when
    neither /input nor an argv path exists.

The ranking itself is a small, fully deterministic, stdlib-only heuristic
(no RNG, no I/O beyond the snapshot, no third-party packages): every
input produces exactly the same bytes every time it is run, which is a
hard requirement of the grader (it executes each entry twice and diffs
the two outputs).

Model sketch
------------
For every eligible game we compute a handful of numeric "signals" (see
`compute_signals`): how its daily visits trended across the two-week
window (`window_growth`, `burst`, `trend_slope`), how sticky its
audience looks (`fav_ratio`, `session`), how fresh the launch is
(`youth`), whether its most recent day is still rising or already
fading off its peak (`momentum`, `fade`), and what a compounding
extrapolation of its recent trend would do to the gap left to 100,000
over the next 30 days (`proj_log`).

Every signal is converted to a percentile within *this snapshot's*
eligible pool (so the scale of one snapshot never leaks into another),
combined into one composite score per game via a fixed weighted average,
and then damped by a `history_confidence` factor: a game with only one
or two days of visible history (a launch from yesterday) carries almost
no statistical evidence either way, yet its single data point trivially
maxes out "youth" and "still rising" signals, so left undamped it would
crowd out games with a real multi-day trend to point to. The damping
factor ramps from 0 up to 1 as the game accumulates more days of
history, so a brand new launch can still rank highly if its growth
signals are strong relative to *other* comparably young games, but no
longer automatically outranks a game with a sustained, multi-day track
record just for being a day old.

Games are sorted by the damped score, highest first, ties broken by id
so the order never depends on dict/set iteration order.

How many of those top games we actually hand back depends on a second,
independent signal: the *whole platform's* recent trend (every game,
eligible or not). Practice data shows that weeks where nothing broke out
sit distinctly below a certain platform-trend threshold; once a week is
above it we size the shortlist to roughly match how many breakouts that
kind of week tends to have, because the scoring formula punishes padding
a short list of true breakouts with extra wrong guesses.

Every weight, gate and the history-confidence midpoint below were fit by
a local hill-climbing search (many random restarts, each refined by
coordinate descent) that directly re-implements this contest's own
scoring formula and searches for the configuration that passes the most
of the 12 public practice snapshots in examples/reference/ at their 0.4
bar, breaking ties toward the higher raw score. That search tool is not
shipped (a one-off calibration script, not part of the contest entry's
runtime) - only the weights it found are, below.
"""

import json
import math
import os
import sys

# --------------------------------------------------------------------
# Constants from the brief / contest rules.
# --------------------------------------------------------------------
ELIGIBLE_VISITS_CEILING = 25_000
BREAKOUT_TARGET_VISITS = 100_000
FORECAST_WINDOW_DAYS = 30
MAX_SHORTLIST_LEN = 10

# --------------------------------------------------------------------
# Tunable model knobs, fit against the 12 public practice snapshots
# (three quiet, three normal, three viral weeks, and three weeks where
# nothing broke out) shipped in examples/reference/.
# --------------------------------------------------------------------

# Each signal's weight in the final composite score. The score is a
# weighted average of per-signal percentiles (each in [0, 1]), so only
# the *relative* size of these weights matters.
SIGNAL_WEIGHTS = {
    "proj_log": 16.6474,       # compounding-growth 30-day projection vs. the 100k gap (log scale)
    "youth": 11.106,           # 1 / (days_since_release + 1)
    "fade": 8.5638,            # most recent day vs. the window's peak day
    "window_growth": 5.94,     # second half of the window vs. the first half (log scale)
    "fav_ratio": 4.7739,       # favorites / visits: a stickiness signal
    "trend_slope": 1.0613,     # linear slope across the window, relative to the mean
    "session": 0.3785,         # avg_session_min
    "burst": 0.2496,           # last 3 days vs. the previous 3 days (log scale)
    "momentum": 0.1041,        # last day vs. the 14-day mean
}

# A game's history-confidence ramps from 0 to 1 as its number of nonzero
# daily_visits days approaches HISTORY_CONFIDENCE_MIDPOINT; below that
# many days of visible activity, its composite score is scaled down
# proportionally, so a 1-2 day old launch (whose "youth" and "fade"
# signals trivially max out with almost no real evidence behind them)
# cannot outrank an established trend on signal strength alone.
HISTORY_CONFIDENCE_MIDPOINT = 11

# Platform-wide mood gates. `platform_trend` is the whole snapshot's
# (every game, eligible or not) second-half-vs-first-half relative
# change in daily visits. Below GATE_DEAD, practice weeks never had a
# single breakout, so we answer with an empty list outright.
GATE_DEAD = 0.0879
GATE_QUIET = 0.2081
GATE_NORMAL = 0.4289

# Shortlist length once the platform gate says "something is probably
# brewing", scaled by how strongly the platform is trending.
SHORTLIST_QUIET = 2
SHORTLIST_NORMAL = 5
SHORTLIST_VIRAL = 10


# --------------------------------------------------------------------
# Small numeric helpers
# --------------------------------------------------------------------

def average(values):
    return sum(values) / len(values) if values else 0.0


def clamp(value, low, high):
    return max(low, min(value, high))


def least_squares_slope(series):
    """Slope of `series` against its 0-based day index."""
    n = len(series)
    if n < 2:
        return 0.0
    xs = range(n)
    mean_x = average(list(xs))
    mean_y = average(series)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, series))
    denominator = sum((x - mean_x) ** 2 for x in xs)
    return numerator / denominator if denominator else 0.0


def window_means(daily_visits, span=3):
    """(mean of the last `span` days, mean of the `span` days before that).

    Tolerant of short histories: if there is no earlier window at all we
    fall back to whatever precedes the last `span` days.
    """
    n = len(daily_visits)
    recent = daily_visits[-span:]
    if n >= 2 * span:
        prior = daily_visits[-2 * span:-span]
    else:
        prior = daily_visits[:max(0, n - span)]
    return average(recent), average(prior)


# --------------------------------------------------------------------
# Per-game signals
# --------------------------------------------------------------------

def estimate_daily_growth_rate(daily_visits):
    """A clamped, per-day compounding growth rate used to extrapolate 30
    days forward.

    The common case compares the last two 3-day windows. When there is
    no earlier window to compare against at all (a launch only a few
    days old), we instead measure the rate actually observed from the
    first nonzero day to now: a flat guess would badly under-state how
    fast a brand new, fast-climbing launch is really moving, which is
    exactly the signal we most need from a 2-3 day old game.
    """
    recent3, prior3 = window_means(daily_visits, span=3)
    if prior3 > 0.5:
        ratio = clamp(recent3 / prior3, 0.2, 4.0)
        rate = ratio ** (1.0 / 3.0) - 1.0
        return clamp(rate, -0.25, 0.60)

    n = len(daily_visits)
    first_nonzero_index = next((i for i, v in enumerate(daily_visits) if v > 0), None)
    if first_nonzero_index is None or first_nonzero_index >= n - 1:
        return 0.15 if recent3 > 0 else 0.0
    first_value = daily_visits[first_nonzero_index]
    span = (n - 1) - first_nonzero_index
    if first_value <= 0 or span <= 0:
        return 0.15 if recent3 > 0 else 0.0
    ratio = clamp(recent3 / first_value, 0.5, 50.0)
    rate = ratio ** (1.0 / span) - 1.0
    return clamp(rate, -0.25, 0.60)


def compounding_projection_ratio(visits, daily_visits):
    """Project ~30 days of future visits by compounding the last known
    trend, then compare that projection to the gap remaining to 100k.

    A flat/declining game only accumulates roughly `last_day * 30`; a
    strongly accelerating one projects a much larger geometric sum.
    """
    rate = estimate_daily_growth_rate(daily_visits)
    recent3, _ = window_means(daily_visits, span=3)
    last_day = daily_visits[-1] if daily_visits else 0
    base = max(last_day, recent3)
    if abs(rate) < 1e-9:
        projected = base * FORECAST_WINDOW_DAYS
    else:
        growth_factor = (1 + rate) * (((1 + rate) ** FORECAST_WINDOW_DAYS - 1) / rate)
        projected = base * growth_factor
    gap = max(BREAKOUT_TARGET_VISITS - visits, 1)
    return projected / gap


def history_confidence(daily_visits):
    """0..1 ramp: how much visible history backs this game's signals.

    A game with HISTORY_CONFIDENCE_MIDPOINT or more nonzero days of
    daily_visits gets full confidence (1.0); fewer days scale down
    linearly, so a 1-2 day old launch's otherwise-maxed-out "youth" and
    "fade" signals cannot by themselves outrank a game with a real,
    multi-day track record.
    """
    nonzero_days = sum(1 for v in daily_visits if v > 0)
    return min(1.0, nonzero_days / HISTORY_CONFIDENCE_MIDPOINT)


def compute_signals(game):
    daily_visits = game["daily_visits"]
    n = len(daily_visits)
    half = n // 2
    first_half_mean = average(daily_visits[:half]) if half else 0.0
    second_half_mean = average(daily_visits[half:]) if n - half else 0.0
    window_growth = math.log((second_half_mean + 1.0) / (first_half_mean + 1.0))

    recent3, prior3 = window_means(daily_visits, span=3)
    burst = math.log((recent3 + 1.0) / (prior3 + 1.0))

    slope = least_squares_slope(daily_visits)
    trend_slope = slope / (average(daily_visits) + 1.0)

    visits = game["visits"]
    favorites = game["favorites"]
    fav_ratio = favorites / (visits + 1.0)
    session = game["avg_session_min"]
    youth = 1.0 / (game["days_since_release"] + 1.0)

    last_day = daily_visits[-1] if daily_visits else 0
    momentum = last_day / (average(daily_visits) + 1.0)
    peak_day = max(daily_visits) if daily_visits else 0
    fade = last_day / (peak_day + 1.0)

    proj_log = math.log(compounding_projection_ratio(visits, daily_visits) + 0.01)

    return {
        "window_growth": window_growth,
        "burst": burst,
        "trend_slope": trend_slope,
        "fav_ratio": fav_ratio,
        "session": session,
        "youth": youth,
        "momentum": momentum,
        "fade": fade,
        "proj_log": proj_log,
    }


# --------------------------------------------------------------------
# Turning raw signals into a ranking
# --------------------------------------------------------------------

def percentile_ranks(values):
    """Average-rank percentile in [0, 1] for each value; ties share the
    average rank of their tied block, so the result never depends on
    sort stability quirks."""
    n = len(values)
    if n == 0:
        return []
    if n == 1:
        return [0.0]
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0
        percentile = avg_rank / (n - 1)
        for k in range(i, j + 1):
            ranks[order[k]] = percentile
        i = j + 1
    return ranks


def platform_trend(games):
    """Second-half-vs-first-half relative change in total daily visits,
    summed across every game in the snapshot (eligible or not) - the
    whole-platform mood signal used to decide whether to answer at all
    and, if so, how many picks to risk."""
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
    first_mean = average(totals[:half])
    second_mean = average(totals[half:])
    return (second_mean - first_mean) / (first_mean + 1.0)


def rank_eligible_games(snapshot):
    """Returns (ranked [(id, score), ...] best first, platform_trend)."""
    games = snapshot.get("games") or []
    eligible_games = [g for g in games if g.get("visits", 0) < ELIGIBLE_VISITS_CEILING]
    if not eligible_games:
        return [], 0.0

    signals_by_id = {g["id"]: compute_signals(g) for g in eligible_games}
    eligible_ids = [g["id"] for g in eligible_games]

    percentile_by_signal = {}
    for signal_name in SIGNAL_WEIGHTS:
        values = [signals_by_id[gid][signal_name] for gid in eligible_ids]
        ranks = percentile_ranks(values)
        percentile_by_signal[signal_name] = dict(zip(eligible_ids, ranks))

    confidence_by_id = {g["id"]: history_confidence(g["daily_visits"]) for g in eligible_games}

    weight_total = sum(SIGNAL_WEIGHTS.values()) or 1.0
    composite_scores = []
    for gid in eligible_ids:
        raw_score = sum(
            SIGNAL_WEIGHTS[name] * percentile_by_signal[name][gid]
            for name in SIGNAL_WEIGHTS
        ) / weight_total
        composite_scores.append((gid, raw_score * confidence_by_id[gid]))

    # Best score first; tie-break on id so the order is fully
    # deterministic no matter how dicts/sets happened to iterate.
    composite_scores.sort(key=lambda pair: (-pair[1], pair[0]))

    return composite_scores, platform_trend(games)


def choose_shortlist_length(trend):
    if trend < GATE_DEAD:
        return 0
    if trend < GATE_QUIET:
        return SHORTLIST_QUIET
    if trend < GATE_NORMAL:
        return SHORTLIST_NORMAL
    return SHORTLIST_VIRAL


def build_shortlist(snapshot):
    ranked, trend = rank_eligible_games(snapshot)
    if not ranked:
        return []
    limit = choose_shortlist_length(trend)
    limit = min(limit, MAX_SHORTLIST_LEN, len(ranked))
    return [gid for gid, _score in ranked[:limit]]


# --------------------------------------------------------------------
# I/O wiring: read the snapshot, write the answer
# --------------------------------------------------------------------

def locate_input_path():
    """Where to read the snapshot from.

    The real grader never passes a CLI argument - it mounts exactly one
    "<id>.in" file under /input. argv[1] is accepted only to make manual
    testing convenient (e.g. `python3 main.py path/to/case.in`).
    """
    if len(sys.argv) > 1 and sys.argv[1] != "-":
        return sys.argv[1]
    input_dir = "/input"
    try:
        if os.path.isdir(input_dir):
            candidates = sorted(name for name in os.listdir(input_dir) if name.endswith(".in"))
            if candidates:
                return os.path.join(input_dir, candidates[0])
    except OSError:
        pass
    return None


def case_id_from_path(path):
    if not path:
        return None
    base_name = os.path.basename(path)
    if base_name.endswith(".in"):
        base_name = base_name[:-3]
    return base_name or None


def locate_output_path(case_id):
    if len(sys.argv) > 2 and sys.argv[2] != "-":
        return sys.argv[2]
    if case_id is None:
        return None
    output_dir = "/output"
    try:
        os.makedirs(output_dir, exist_ok=True)
        return os.path.join(output_dir, f"{case_id}.out")
    except OSError:
        return None


def read_snapshot_text():
    path = locate_input_path()
    if path is not None:
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
    else:
        text = sys.stdin.read()
    return text, case_id_from_path(path)


def write_shortlist(picks, case_id):
    payload = json.dumps({"ranked": picks}, separators=(",", ":")) + "\n"
    output_path = locate_output_path(case_id)
    if output_path is not None:
        with open(output_path, "w", encoding="utf-8") as handle:
            handle.write(payload)
    else:
        sys.stdout.write(payload)


def main():
    text, case_id = read_snapshot_text()
    text = text.lstrip("\ufeff")
    try:
        snapshot = json.loads(text)
        picks = build_shortlist(snapshot)
    except Exception:
        # Never crash the case: an empty shortlist is always a legal,
        # safe fallback answer.
        picks = []
    write_shortlist(picks, case_id)


if __name__ == "__main__":
    main()
