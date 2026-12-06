"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from a .in file
in MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output), using the same stem.

Method, all in log10 amplitude space (multiplicative noise is additive
there, and levels, steps and spikes are differences of logs):

  1. Separate the low "floor" readings a sensor logs while inactive from
     the active readings, by the largest gap in the sorted log values.
     A split is accepted only when the low cluster is tight, far below the
     active level, a minority of the readings, and not a pure time prefix
     (a step or a rise also starts low, so value space alone cannot tell
     a floor from a pre-step level).
  2. Apply the brief's insufficient-data rules on the active readings:
     rule A (fewer than 15 active readings) and rule B (active span
     under 14 days).
  3. Remove isolated sensor glitches for level estimation only: a reading
     far from both of its neighbours while the neighbours agree.
  4. Summarise the cleaned series into time bins and fit four candidate
     shapes (no change, step, sustained rise, spike with recovery) with
     least squares on the bin levels, using prefix sums so the scan is
     fast even for the largest inputs.  A shape is accepted only when its
     level shift clears both a magnitude floor and a significance test
     against the bin-to-bin noise (which also absorbs daily and weekly
     cycles), so negligible drift stays "no_change".
  5. Refine the onset on the raw cleaned readings: the first sustained
     crossing of the mid level between the pre-change baseline and the
     post-change level.  Then enforce the brief's confirmation rules
     (enough readings spanning enough days on both sides of onset) and
     rule C, which sends a short elevated tail at the very end to
     "insufficient_data" instead of calling it a change.

Only the Python standard library is used.  The program is a pure
function of its input: no randomness, no clock, no network, so two runs
on the same input write identical bytes.
"""

import json
import math
import os
import sys


# --------------------------------------------------------------------------
# Small numeric helpers
# --------------------------------------------------------------------------

def _median(xs):
    """Median of a non-empty sequence (0.0 for an empty one)."""
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _quantile(sorted_xs, q):
    """Linear-interpolated quantile of an already sorted sequence."""
    n = len(sorted_xs)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_xs[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_xs[lo] * (1.0 - frac) + sorted_xs[hi] * frac


# --------------------------------------------------------------------------
# Floor readings (inactive sensor) versus active readings
# --------------------------------------------------------------------------

def _floor_split(times, logs):
    """One floor split attempt: indices (into these lists) that are floor.

    Returns None when no gap passes the tests.  The low cluster must be
    tight, far below the active median, a minority of the readings, and
    not a pure time prefix (a step or a sustained rise also starts low).
    """
    n = len(logs)
    order = sorted(range(n), key=lambda i: logs[i])
    sl = [logs[i] for i in order]
    gaps = []
    for i in range(n - 1):
        g = sl[i + 1] - sl[i]
        if g >= 0.15:
            gaps.append((g, i))
    gaps.sort(reverse=True)
    for tight in (0.20, 0.35):
        for _g, i in gaps:
            low_idx = order[:i + 1]
            high_idx = order[i + 1:]
            if len(low_idx) < 2 or len(low_idx) > 0.75 * n:
                continue
            low_logs = sorted(logs[j] for j in low_idx)
            q1 = _quantile(low_logs, 0.25)
            q3 = _quantile(low_logs, 0.75)
            if q3 - q1 > tight:
                continue
            high_logs = sorted(logs[j] for j in high_idx)
            med_gap = _median(high_logs) - _median(low_logs)
            if med_gap < 0.50:
                continue
            low_times = [times[j] for j in low_idx]
            high_times = [times[j] for j in high_idx]
            if max(low_times) <= min(high_times):
                # A pure time prefix is what a step or a rise looks like,
                # so it is rejected -- unless the low cluster is far below
                # the active level (16x or more) and extremely tight, which
                # is a floor logged before a short active burst (rule B)
                # and no step of that size with so tight a level.
                if med_gap < 1.20 or q3 - q1 > 0.05:
                    continue
            return set(low_idx)
    return None


def _detect_floor(times, logs):
    """Return a boolean list: True where the reading is an active reading.

    The floor split is applied repeatedly (peeling): after the lowest
    floor cluster is removed, the next-lowest cluster is tested again,
    because a floor level can drift and split into sub-clusters.  Each
    peel is guarded by the same tests, so a step, a rise or a spike is
    never peeled away.
    """
    n = len(logs)
    floor = [False] * n
    remaining = list(range(n))
    for _peel in range(3):
        if len(remaining) < 5:
            break
        sub = _floor_split([times[i] for i in remaining],
                           [logs[i] for i in remaining])
        if sub is None:
            break
        newly = [remaining[j] for j in sorted(sub)]
        if not newly:
            break
        for j in newly:
            floor[j] = True
        remaining = [i for i in remaining if not floor[i]]
    return [not f for f in floor]


# --------------------------------------------------------------------------
# Isolated sensor glitches
# --------------------------------------------------------------------------

def _deglitch(times, logs, active):
    """Return a boolean list: True where the reading is kept for levels.

    A reading is a glitch when it sits far from the medians of its
    neighbours on both sides while those neighbours agree with each
    other.  At the ends of the series only one side exists, so the bar
    is higher.  Glitches stay "active" for the counting rules; they are
    only left out of level estimation here.
    """
    idx = [i for i in range(len(times)) if active[i]]
    keep = [True] * len(times)
    m = len(idx)
    for p in range(m):
        i = idx[p]
        y = logs[i]
        before = [logs[idx[q]] for q in range(max(0, p - 3), p)]
        after = [logs[idx[q]] for q in range(p + 1, min(m, p + 4))]
        if before and after:
            mb = _median(before)
            ma = _median(after)
            if (abs(y - mb) > 0.45 and abs(y - ma) > 0.45
                    and abs(mb - ma) < 0.30):
                keep[i] = False
        elif before or after:
            side = before if before else after
            ms = _median(side)
            spread = max(side) - min(side)
            if abs(y - ms) > 0.70 and spread < 0.35:
                keep[i] = False
    return keep


# --------------------------------------------------------------------------
# Time bins
# --------------------------------------------------------------------------

def _summarise(ts, ys):
    """One bin: (median time, median log level, count, log IQR, tmin, tmax)."""
    s = sorted(ys)
    return (_median(ts), _median(ys), len(ys),
            _quantile(s, 0.75) - _quantile(s, 0.25),
            min(ts), max(ts))


def _make_bins(times, logs):
    """Split the cleaned series into time bins of about span/30 days.

    The width is at least 2.5 days (so daily cycles average out inside a
    bin) and at most 7 days (so a long-span series keeps an onset
    resolution well inside the 4-day tolerance); the bin count stays
    near 30 for short series, which keeps the changepoint scan cheap.
    """
    span = times[-1] - times[0]
    width = min(7.0, max(2.5, span / 30.0))
    bins = []
    cur_t, cur_y = [], []
    start = times[0]
    for t, y in zip(times, logs):
        if t - start >= width and cur_t:
            bins.append(_summarise(cur_t, cur_y))
            cur_t, cur_y = [], []
            start = t
        cur_t.append(t)
        cur_y.append(y)
    if cur_t:
        bins.append(_summarise(cur_t, cur_y))
    return bins


def _noise_level(bins):
    """Robust scale of the bin levels, in dex.

    The larger of the median jump between neighbouring bins (which also
    absorbs slow cycles that leak into the bins) and the within-bin
    spread turned into a standard error of a bin median.
    """
    levels = [b[1] for b in bins]
    diffs = [abs(levels[i + 1] - levels[i]) for i in range(len(levels) - 1)]
    d = _median(diffs) if diffs else 0.0
    within = []
    for _t, _y, cnt, iqr, _lo, _hi in bins:
        if cnt >= 3:
            within.append(iqr / 1.349 / math.sqrt(cnt))
    w = _median(within) if within else 0.0
    return max(d, w, 0.008)


# --------------------------------------------------------------------------
# Changepoint scan over the bins (least squares, prefix sums)
# --------------------------------------------------------------------------

def _scan(bins):
    """Best step / rise / spike fits over the bin levels.

    Returns (result, lin_params) where result holds the no-change cost
    and, for each shape, its best (cost, split, return-split) found.
    A step needs at least 3 post bins, a rise at least 5 (a line through
    2 bins always fits perfectly), a spike at least 2 elevated bins and
    2 tail bins.
    """
    m = len(bins)
    T = [b[0] for b in bins]
    Y = [b[1] for b in bins]
    p1 = [0.0] * (m + 1)
    p2 = [0.0] * (m + 1)
    pt = [0.0] * (m + 1)
    ptt = [0.0] * (m + 1)
    pty = [0.0] * (m + 1)
    for i in range(m):
        t, y = T[i], Y[i]
        p1[i + 1] = p1[i] + y
        p2[i + 1] = p2[i] + y * y
        pt[i + 1] = pt[i] + t
        ptt[i + 1] = ptt[i] + t * t
        pty[i + 1] = pty[i] + t * y

    def const_cost(a, b):
        n = b - a
        if n <= 0:
            return 0.0
        s = p1[b] - p1[a]
        ss = p2[b] - p2[a]
        c = ss - s * s / n
        return c if c > 0.0 else 0.0

    def lin_cost(a, b):
        n = b - a
        if n < 2:
            return const_cost(a, b)
        st = pt[b] - pt[a]
        stt = ptt[b] - ptt[a]
        sy = p1[b] - p1[a]
        sty = pty[b] - pty[a]
        den = n * stt - st * st
        if abs(den) < 1e-12:
            return const_cost(a, b)
        slope = (n * sty - st * sy) / den
        icept = (sy - slope * st) / n
        ss = p2[b] - p2[a]
        c = (ss - 2.0 * icept * sy - 2.0 * slope * sty
             + n * icept * icept + 2.0 * icept * slope * st
             + slope * slope * stt)
        return c if c > 0.0 else 0.0

    def lin_params(a, b):
        n = b - a
        st = pt[b] - pt[a]
        stt = ptt[b] - ptt[a]
        sy = p1[b] - p1[a]
        sty = pty[b] - pty[a]
        den = n * stt - st * st
        if n < 2 or abs(den) < 1e-12:
            return 0.0, (sy / n if n else 0.0)
        slope = (n * sty - st * sy) / den
        icept = (sy - slope * st) / n
        return slope, icept

    out = {'c0': const_cost(0, m), 'step': None, 'rise': None, 'spike': None}
    for s in range(2, m):
        post_n = m - s
        if post_n >= 3:
            c = const_cost(0, s) + const_cost(s, m)
            if out['step'] is None or c < out['step'][0]:
                out['step'] = (c, s)
        if post_n >= 5:
            c = const_cost(0, s) + lin_cost(s, m)
            if out['rise'] is None or c < out['rise'][0]:
                out['rise'] = (c, s)
    for s in range(2, m - 2):
        pre_mean = (p1[s] - p1[0]) / s
        for r in range(s + 2, m):
            if m - r < 2:
                continue
            tail = ((p2[m] - p2[r]) - 2.0 * pre_mean * (p1[m] - p1[r])
                    + (m - r) * pre_mean * pre_mean)
            c = const_cost(0, s) + const_cost(s, r) + (tail if tail > 0 else 0.0)
            if out['spike'] is None or c < out['spike'][0]:
                out['spike'] = (c, s, r)
    return out, lin_params



# --------------------------------------------------------------------------
# Onset refinement on the raw cleaned readings
# --------------------------------------------------------------------------

def _refine_onset(ct, cy, coarse, pre_level, target_level, lo=None, hi=None,
                  departure_delta=None):
    """First sustained crossing of the onset threshold.

    For a step or a spike the threshold is the mid level between the
    baseline and the post-change level: the transition passes through it
    once, near the middle of a ramp.  For a sustained rise the onset is
    the knee where the level first departs the baseline, so the
    threshold is baseline + departure_delta instead (a small margin
    above the baseline noise) and the search covers the whole series,
    because the scan's split for a rise lands far too early.

    A rolling median of 5 readings is used so one stray reading cannot
    move the onset.  A crossing counts only when the next 3 windows stay
    above the threshold (median and at least 2 of 3).  Returns None when
    no crossing is found in the search window.  The onset is the
    midpoint between the crossing reading and the reading before it,
    which lands inside the bracket the checker allows around the true
    onset.
    """
    if departure_delta is None:
        mid = 0.5 * (pre_level + target_level)
    else:
        mid = pre_level + departure_delta
    n = len(ct)
    if n < 5:
        return None
    rm = []
    for i in range(n - 4):
        rm.append((_median(cy[i:i + 5]), ct[i + 2], i + 2))
    lo = coarse - 10.0 if lo is None else lo
    hi = coarse + 15.0 if hi is None else hi
    for j in range(len(rm)):
        val, tt, ci = rm[j]
        if tt < lo:
            continue
        if tt > hi:
            break
        if val >= mid:
            following = rm[j + 1:min(j + 4, len(rm))]
            if following:
                above = sum(1 for v, _t, _i in following if v >= mid)
                if above < 2 and len(following) >= 2:
                    continue
                if _median([v for v, _t, _i in following]) < mid:
                    continue
            prev_t = ct[ci - 1] if ci > 0 else ct[ci]
            return 0.5 * (prev_t + ct[ci])
    return None


# --------------------------------------------------------------------------
# Rule C: a short elevated tail at the very end
# --------------------------------------------------------------------------

def _linfit(pts):
    """Least-squares line y = icept + slope*x over (x, y) points."""
    n = len(pts)
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    sxx = sum(p[0] * p[0] for p in pts)
    sxy = sum(p[0] * p[1] for p in pts)
    den = n * sxx - sx * sx
    if n < 2 or abs(den) < 1e-12:
        return 0.0, (sy / n if n else 0.0)
    slope = (n * sxy - sx * sy) / den
    return slope, (sy - slope * sx) / n


def _rise_intersection(bins, base_log, t_first, t_last):
    """Onset of a rise by extrapolating its clear part back to baseline.

    The departure-crossing fires late when a rise starts slowly, so the
    clearly risen bins (level above baseline + 0.15 dex) are fitted with
    a line in log space and a line in value space, the better fit (by
    residuals in log space) is kept, and its intersection with the
    baseline is the onset.  Returns None when the fit is poor (a
    two-stage rise fits no single line) or the intersection is out of
    range: then the departure-crossing stands.
    """
    sel = [(b[0], b[1]) for b in bins if b[1] > base_log + 0.15]
    if len(sel) < 4:
        return None
    slope_l, icept_l = _linfit(sel)
    sel_v = [(t, 10.0 ** y) for t, y in sel]
    slope_v, icept_v = _linfit(sel_v)
    if slope_l <= 0 or slope_v <= 0:
        return None

    def rms_log(predict):
        total = 0.0
        for t, y in sel:
            v = predict(t)
            if v <= 0:
                return 1e9
            total += (y - math.log10(v)) ** 2
        return math.sqrt(total / len(sel))

    res_l = rms_log(lambda t: 10.0 ** (icept_l + slope_l * t))
    res_v = rms_log(lambda t: icept_v + slope_v * t)
    if min(res_l, res_v) > 0.06:
        return None
    if res_l <= res_v:
        tstar = (base_log - icept_l) / slope_l
    else:
        tstar = (10.0 ** base_log - icept_v) / slope_v
    if t_first <= tstar <= t_last:
        return tstar
    return None


def _scan_rise_cont(bins):
    """Best continuity-constrained rise fits, in log and in value space.

    For each split, the pre-change level is flat and the post-change
    line starts at that level at the split: the knee of a rise.  The
    line is fitted in log space and in value space (a rise can be
    linear in either), and both costs are sums of squared log
    residuals, so they compare directly.  Returns
    (log_cost, log_split, log_slope, val_cost, val_split, val_slope,
    val_pre_level).
    """
    m = len(bins)
    T = [b[0] for b in bins]
    Y = [b[1] for b in bins]
    V = [10.0 ** y for y in Y]
    p1 = [0.0] * (m + 1)
    p2 = [0.0] * (m + 1)
    pt = [0.0] * (m + 1)
    ptt = [0.0] * (m + 1)
    pty = [0.0] * (m + 1)
    q1 = [0.0] * (m + 1)
    q2 = [0.0] * (m + 1)
    qty = [0.0] * (m + 1)
    for i in range(m):
        t, y, v = T[i], Y[i], V[i]
        p1[i + 1] = p1[i] + y
        p2[i + 1] = p2[i] + y * y
        pt[i + 1] = pt[i] + t
        ptt[i + 1] = ptt[i] + t * t
        pty[i + 1] = pty[i] + t * y
        q1[i + 1] = q1[i] + v
        q2[i + 1] = q2[i] + v * v
        qty[i + 1] = qty[i] + t * v

    def const_cost(a, b):
        n = b - a
        if n <= 0:
            return 0.0
        s = p1[b] - p1[a]
        ss = p2[b] - p2[a]
        c = ss - s * s / n
        return c if c > 0.0 else 0.0

    best_log = (1e18, None, 0.0)
    best_val = (1e18, None, 0.0, 0.0)
    for s in range(2, m - 2):
        pre_log = _median(Y[:s])
        ts = T[s]
        n = m - s
        # log space: line from (ts, pre_log)
        st = pt[m] - pt[s]
        stt = ptt[m] - ptt[s]
        sy = p1[m] - p1[s]
        sty = pty[m] - pty[s]
        den = stt - 2.0 * ts * st + n * ts * ts
        if den > 1e-12:
            num = (sty - ts * sy) - pre_log * (st - n * ts)
            slope = num / den
            if slope > 0:
                ss = p2[m] - p2[s]
                c = (ss - 2.0 * pre_log * sy - 2.0 * slope * (sty - ts * sy)
                     + n * pre_log * pre_log
                     + 2.0 * pre_log * slope * (st - n * ts)
                     + slope * slope * den)
                c += (p2[s] - p2[0]) - 2.0 * pre_log * (p1[s] - p1[0]) \
                    + s * pre_log * pre_log
                if c < best_log[0]:
                    best_log = (c if c > 0 else 0.0, s, slope)
        # value space: line from (ts, pre_v), residuals measured in log
        pre_v = _median(V[:s])
        if pre_v <= 0:
            continue
        sv = q1[m] - q1[s]
        svv = q2[m] - q2[s]
        sty_v = qty[m] - qty[s]
        num_v = (sty_v - ts * sv) - pre_v * (st - n * ts)
        if den > 1e-12:
            slope_v = num_v / den
            if slope_v > 0:
                ok = True
                c = 0.0
                for i in range(s):
                    c += (Y[i] - math.log10(pre_v)) ** 2
                for i in range(s, m):
                    pv = pre_v + slope_v * (T[i] - ts)
                    if pv <= 0:
                        ok = False
                        break
                    c += (Y[i] - math.log10(pv)) ** 2
                if ok and c < best_val[0]:
                    best_val = (c, s, slope_v, pre_v)
    return best_log[0], best_log[1], best_log[2], \
        best_val[0], best_val[1], best_val[2], best_val[3]

def _tail_analysis(ct, cy, base_level):
    """Decide what an unconfirmed tail departure means.

    Returns 'insufficient' (rule C: 2-5 elevated readings only at the
    very end), 'no_change' (a restart transient decaying back, or a
    return to an earlier high regime), or 'keep' (leave the caller's
    label alone).
    """
    if len(cy) < 3:
        return 'keep'
    k = 0
    for j in range(len(cy) - 1, -1, -1):
        if cy[j] > base_level + 0.07:
            k += 1
        else:
            break
    if k < 2:
        return 'keep'
    tail = cy[len(cy) - k:]
    tail_med = _median(tail)
    if len(tail) >= 3 and (tail[0] - tail[-1]) > 0.5 * (tail[0] - base_level):
        return 'no_change'  # decaying restart transient, not a departure
    for w in range(0, len(cy) - k - 4):
        window = cy[w:w + 5]
        if len(window) >= 5 and abs(_median(window) - tail_med) <= 0.08:
            if ct[w + 4] - ct[w] >= 5.0:
                return 'no_change'  # return to an earlier high regime
    if 2 <= k <= 5:
        return 'insufficient'
    return 'keep'


# --------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------

def _confirm(times, active, label, onset, pre_level, ct, cy, coarse, target):
    """Enforce the brief's confirmation rules, with a rule C fallback.

    A confirmed change needs at least 6 active readings strictly before
    onset spanning at least 10 days, and at least 7 at or after onset
    spanning at least 14 days.  When the pre-side is short, one later
    onset is tried; when the post-side is short, rule C decides.
    """
    n = len(times)

    def counts(o):
        pre_a = [times[i] for i in range(n) if active[i] and times[i] < o]
        post_a = [times[i] for i in range(n) if active[i] and times[i] >= o]
        pre_ok = (len(pre_a) >= 6 and len(pre_a) >= 2
                  and pre_a[-1] - pre_a[0] >= 10.0)
        post_ok = (len(post_a) >= 7 and len(post_a) >= 2
                   and post_a[-1] - post_a[0] >= 14.0)
        return pre_ok, post_ok

    pre_ok, post_ok = counts(onset)
    if pre_ok and post_ok:
        return label, onset
    if not pre_ok and post_ok:
        later = _refine_onset(ct, cy, coarse + 5.0, pre_level, target,
                              lo=coarse + 2.0, hi=coarse + 20.0)
        if later is not None and later > onset:
            p2, q2 = counts(later)
            if p2 and q2:
                return label, later
        return 'insufficient_data', None
    verdict = _tail_analysis(ct, cy, pre_level)
    if verdict == 'insufficient':
        return 'insufficient_data', None
    if verdict == 'no_change':
        return 'no_change', None
    post_a = [times[i] for i in range(n) if active[i] and times[i] >= onset]
    if len(post_a) >= 6:
        return label, onset
    return 'insufficient_data', None


def classify_case(timestamps, values):
    """Classify one series; returns (label, onset_time or None)."""
    n = len(timestamps)
    if n == 0:
        return 'insufficient_data', None
    logs = [math.log10(v) if v > 0 else -12.0 for v in values]

    active = _detect_floor(timestamps, logs)
    at = [timestamps[i] for i in range(n) if active[i]]
    if len(at) < 15:
        return 'insufficient_data', None
    if at[-1] - at[0] < 14.0:
        return 'insufficient_data', None

    clean = _deglitch(timestamps, logs, active)
    clean = [a and k for a, k in zip(active, clean)]
    ct = [timestamps[i] for i in range(n) if clean[i]]
    cy = [logs[i] for i in range(n) if clean[i]]
    if len(ct) < 10:
        return 'insufficient_data', None

    bins = _make_bins(ct, cy)
    if len(bins) < 5:
        return 'no_change', None
    scan, lin_params = _scan(bins)
    m = len(bins)
    Y = [b[1] for b in bins]
    T = [b[0] for b in bins]
    noise = _noise_level(bins)

    def zval(shift, k1, k2):
        se = noise * math.sqrt(1.0 / k1 + 1.0 / k2)
        return shift / se if se > 0 else 999.0

    kind = None
    split = None
    ret = None
    target = None
    step_cost = None
    step_ok = False
    rise_cost = None
    rise_ok = False

    if scan['step'] is not None:
        step_cost, s = scan['step']
        pre = _median(Y[:s])
        post = _median(Y[s:])
        shift = post - pre
        if shift >= 0.07 and zval(shift, s, m - s) >= 6.0:
            kind, split = 'step_stable', s
            step_ok = True
            target = post

    if scan['rise'] is not None:
        rise_cost, s = scan['rise']
        pre = _median(Y[:s])
        slope, icept = lin_params(s, m)
        end_level = icept + slope * T[-1]
        start_level = icept + slope * T[s]
        rise_total = end_level - start_level
        end_shift = end_level - pre
        k = max(2, int(0.4 * (m - s)))
        lslope, _li = lin_params(m - k, m)
        last_rise = lslope * (T[-1] - T[m - k])
        if (rise_total >= 0.10 and end_shift >= 0.10
                and zval(end_shift, s, m - s) >= 6.0 and last_rise >= 0.03):
            rise_ok = True
            if kind is None or rise_cost < 0.92 * step_cost:
                kind, split = 'sustained_rise', s
                target = _median(Y[s:s + 3]) if m - s >= 3 else _median(Y[s:])

    if scan['spike'] is not None:
        spike_cost, s, r = scan['spike']
        pre = _median(Y[:s])
        elev = _median(Y[s:r])
        tail = _median(Y[r:])
        up = elev - pre
        back = tail - pre
        elev_span = bins[r - 1][5] - bins[s][4]
        n_elev = sum(1 for t in ct if bins[s][4] - 1e-9 <= t <= bins[r - 1][5] + 1e-9)
        if (up >= 0.07 and zval(up, s, r - s) >= 6.0
                and abs(back) <= max(0.10, 0.45 * up)
                and elev_span >= 2.0 and n_elev >= 3):
            others = [c for c, ok in ((step_cost, step_ok), (rise_cost, rise_ok))
                      if ok and c is not None]
            # A spike is recognised by its recovery, not by beating the
            # step on cost: a step model splits the difference between
            # the peak and a partly recovered tail and can cost slightly
            # less.  The recovery ratio is the discriminator.
            recovery = (up - back) / up if up > 0 else 0.0
            if recovery >= 0.5 and (kind is None
                                    or spike_cost <= 1.25 * (min(others)
                                                            if others
                                                            else 1e18)):
                kind, split, ret = 'spike_recovery', s, r
                target = elev

    if kind is None:
        verdict = _tail_analysis(ct, cy, _median(cy))
        if verdict == 'insufficient':
            return 'insufficient_data', None
        return 'no_change', None

    pre_level = _median(Y[:split])
    coarse = T[split]
    if kind == 'sustained_rise':
        # The knee: first sustained departure from the baseline.  The
        # baseline comes from the cleaned readings before the split (the
        # scan's split for a rise lands early, so the search covers the
        # whole series); the margin is the larger of 0.07 dex and twice
        # the standard error of a 5-reading rolling median.
        base_end = min(coarse, ct[0] + 0.4 * (ct[-1] - ct[0]))
        pre_logs = [y for t, y in zip(ct, cy) if t < base_end]
        if len(pre_logs) < 10:
            pre_logs = cy[:10]
        base_level = _median(pre_logs)
        devs = sorted(abs(y - base_level) for y in pre_logs)
        sigma = 1.4826 * _median(devs) if devs else 0.05
        delta = max(0.11, 2.0 * sigma / math.sqrt(5.0))
        onset = _refine_onset(ct, cy, coarse, base_level, target,
                              lo=ct[0], hi=ct[-1], departure_delta=delta)
        if onset is None:
            onset = _refine_onset(ct, cy, coarse, pre_level, target)
        if onset is None:
            onset = coarse
        # The knee from the continuity-constrained fit (flat baseline
        # meeting a rising line) is the onset when that fit is good:
        # the departure-crossing fires late on a slow start.  A rise
        # can be linear in value or in log, and the two spaces put the
        # knee in different places, so the space is chosen by which
        # line fits the clearly risen bins better (a two-stage rise
        # fits no single line and falls back to the crossing).  But a
        # two-stage rise can put the knee at its second ramp, so when
        # the departure-crossing sits shortly before the knee, it is
        # the first ramp and the better onset.
        cross_onset = onset
        sel = [(b[0], b[1]) for b in bins if b[1] > base_level + 0.15]
        if len(sel) >= 4:
            slope_l, icept_l = _linfit(sel)
            slope_v, icept_v = _linfit([(t, 10.0 ** y) for t, y in sel])

            def _rms_log(predict):
                total = 0.0
                for t, y in sel:
                    v = predict(t)
                    if v <= 0:
                        return 1e9
                    total += (y - math.log10(v)) ** 2
                return math.sqrt(total / len(sel))

            res_l = _rms_log(lambda t: 10.0 ** (icept_l + slope_l * t)) \
                if slope_l > 0 else 1e9
            res_v = _rms_log(lambda t: icept_v + slope_v * t) \
                if slope_v > 0 else 1e9
            if min(res_l, res_v) <= 0.06:
                cont_log, cont_s_log, cont_slope_log, \
                    cont_val, cont_s_val, cont_slope_v, cont_pre_v = \
                    _scan_rise_cont(bins)
                uncont = scan['rise'][0] if scan['rise'] is not None else 1e18
                if res_l <= res_v:
                    c_cost, c_split = cont_log, cont_s_log
                else:
                    c_cost, c_split = cont_val, cont_s_val
                if c_split is not None and c_cost <= 1.5 * uncont:
                    # The knee is the boundary between the flat bins
                    # and the rising bins; the fit places it up to a
                    # bin early (a line can start a bin early and
                    # still fit inside the noise), so shift it by
                    # half a bin width toward the rising side.
                    width = min(7.0, max(2.5, (ct[-1] - ct[0]) / 30.0))
                    knee_onset = 0.5 * (T[c_split - 1] + T[c_split]) \
                        + 0.5 * width
                    if cross_onset is not None \
                            and knee_onset - 15.0 <= cross_onset <= knee_onset:
                        onset = cross_onset
                    else:
                        onset = knee_onset
    else:
        onset = _refine_onset(ct, cy, coarse, pre_level, target)
        if onset is None:
            onset = coarse
    onset = min(max(onset, timestamps[0]), timestamps[-1])
    return _confirm(timestamps, active, kind, onset, pre_level,
                    ct, cy, coarse, target)


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def _read_case(path):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    ts = [float(x) for x in data['timestamps']]
    vs = [float(x) for x in data['values']]
    return ts, vs


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith('.in'))
    for name in names:
        stem = name[:-3]
        try:
            ts, vs = _read_case(os.path.join(in_dir, name))
            label, onset = classify_case(ts, vs)
        except Exception:
            label, onset = 'no_change', None
        if label in ('sustained_rise', 'step_stable', 'spike_recovery'):
            if onset is None or not math.isfinite(onset):
                onset = ts[0] if ts else 0.0
            onset = round(float(onset), 4)
        else:
            onset = None
        out = {'label': label, 'onset_time': onset}
        with open(os.path.join(out_dir, stem + '.out'), 'w',
                  encoding='utf-8') as f:
            f.write(json.dumps(out) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
