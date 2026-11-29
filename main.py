"""Vibration trend classification and onset estimation.

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (default /input) with
keys "timestamps" and "values", and writes one JSON line per matching .out
file in MAKEFUN_OUTPUT_DIR (default /output) with keys "label" and
"onset_time". Python 3.13 standard library only, deterministic, no network.

Method (all work in log space, where level shifts are multiplicative):
  1. Split off low "floor" readings logged while the sensor is inactive:
     the largest multiplicative gap in the lower part of the sorted values.
  2. Drop isolated one-reading glitches (high versus both neighbours).
  3. Apply the insufficient-data rules A (<15 active readings) and B
     (active span < 14 days) on the active series.
  4. Find the dominant level change from rolling window medians: a
     sustained crossing of the midpoint between the lowest and highest
     rolling median, anchored after a below-midpoint stretch (so a
     restart transient at the start is not mistaken for a change).
  5. A tail-only departure of 2-5 elevated readings with a tail span
     under 7 days is rule C insufficient_data, unless an earlier
     confirmed change exists.
  6. Classify the post-onset shape: recovered fully or mostly toward
     baseline with a clear peak -> spike_recovery; still rising after
     the transition settles -> sustained_rise (onset from a line fit
     back to the baseline, fitted in linear or in log space, whichever
     fits the binned medians better); otherwise a persistent plateau
     -> step_stable. Anything else is no_change.
  7. A step is recognised two ways: a sharp local separation, or a
     pooled two-sample split whose before/after mean difference covers
     nearly all of the end-vs-baseline gap (a smooth drift's split
     difference is only about 0.6-0.75 of it). Either way the
     end-vs-baseline gap must clear 0.12 in log space.
Onset for a step/spike is the midpoint of the bracketing readings at the
sharpest level separation, or at the pooled split location when the two
disagree by more than the onset tolerance; for a rise it is where the
fitted rising line meets the pre-change baseline.
"""
import json
import math
import os
import statistics


def med(a):
    return statistics.median(a)


def floor_threshold(t, v):
    """Split value separating inactive floor readings from active ones."""
    sv = sorted(v)
    n = len(v)
    best = (0.0, None)
    for j in range(int(0.7 * n)):
        if sv[j] > 0 and sv[j + 1] > sv[j]:
            r = sv[j + 1] / sv[j]
            if r > best[0]:
                best = (r, j)
    r, j = best
    if r <= 1.5 or j is None:
        return None
    lo = sv[:j + 1]
    hi = sv[j + 1:]
    if med(lo) > 0.45 * med(hi):
        return None
    # Do not split a genuine low plateau: tight, long, time-prefix block.
    if len(lo) >= 10 and lo[-1] / lo[0] < 1.6:
        lt = [tt for tt, vv in zip(t, v) if vv <= sv[j]]
        ht = [tt for tt, vv in zip(t, v) if vv > sv[j]]
        if lt and ht and max(lt) < min(ht) and (max(lt) - min(lt)) >= 10:
            return None
    return (sv[j] + sv[j + 1]) / 2.0


def rolling_med(y, w):
    return [med(y[i:i + w]) for i in range(len(y) - w + 1)]


def sigma_of(cy):
    if len(cy) < 2:
        return 0.1
    d = [abs(cy[i + 1] - cy[i]) for i in range(len(cy) - 1)]
    s = 1.4826 * med(d) / math.sqrt(2.0)
    return min(max(s, 0.02), 0.4)


def window_of(n):
    return 8 if n >= 40 else (6 if n >= 24 else (4 if n >= 12 else 3))


def find_cross(cy, m):
    """First sustained crossing of the rolling-median midpoint.

    Returns (cross, rmin, rmax) with cross a window index, or
    (None, rmin, rmax) when the rolling median never stays above the
    midpoint after first dropping to or below it.
    """
    r = rolling_med(cy, m)
    if not r:
        return None, 0.0, 0.0
    rmin, rmax = min(r), max(r)
    mid = (rmin + rmax) / 2.0
    anchor = next((i for i, x in enumerate(r) if x <= mid), None)
    if anchor is None:
        return None, rmin, rmax
    for i in range(anchor, len(r)):
        w = r[i:i + 8]
        if len(w) >= 3 and med(w) > mid:
            return i, rmin, rmax
    return None, rmin, rmax


def sharpest(cy):
    """Largest 6-reading before/after median separation anywhere."""
    best = 0.0
    for j in range(6, len(cy) - 5):
        d = abs(med(cy[j:j + 6]) - med(cy[j - 6:j]))
        if d > best:
            best = d
    return best


def has_change(cy, sig):
    """True when the series shows a gated, sustained level change."""
    if len(cy) < 12:
        return False
    m = window_of(len(cy))
    r = rolling_med(cy, m)
    if not r:
        return False
    if max(r) - min(r) <= max(0.20, 4 * sig) and sharpest(cy) <= max(0.10, 2.5 * sig):
        return False
    cross, _, _ = find_cross(cy, m)
    return cross is not None


def refine_sep(ct, cy, cross):
    """Index of the sharpest level separation near cross, and its size."""
    m = 6
    best = (-1.0, None)
    lo = max(m, cross - 10)
    hi = min(len(cy) - m, cross + 10)
    for j in range(lo, hi + 1):
        d = abs(med(cy[j:j + m]) - med(cy[j - m:j]))
        if d > best[0]:
            best = (d, j)
    j = best[1] if best[1] is not None else cross
    return j, (best[0] if best[0] >= 0 else 0.0)


def c_tail(ta, ct, cy, m, sig):
    """Start index of a rule-C tail departure, or None.

    A clear upward departure confined to the last 2-5 elevated active
    readings, with the tail time span under 7 days.
    """
    cn = len(cy)
    thr_e = max(0.34, 4 * sig)
    for j in range(max(6, cn - 5), cn - 1):
        if not 2 <= cn - j <= 5:
            continue
        pre = med(cy[max(0, j - m):j])
        if med(cy[j:]) - pre <= thr_e:
            continue
        tpre = max(tt for tt in ta if tt < ct[j])
        if ta[-1] - (tpre + ct[j]) / 2.0 < 7:
            return j
    return None


def _ols(pts):
    """Ordinary least squares; returns (slope, intercept, r2) or None."""
    n = len(pts)
    if n < 2:
        return None
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((a - mx) ** 2 for a, b in pts)
    if den <= 0:
        return None
    slope = sum((a - mx) * (b - my) for a, b in pts) / den
    inter = my - slope * mx
    ss_tot = sum((b - my) ** 2 for a, b in pts)
    ss_res = sum((b - (slope * a + inter)) ** 2 for a, b in pts)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return slope, inter, r2


def rise_onset(ct, cy, cross, base_v, end_v):
    """Onset where the fitted rising line meets the baseline level.

    Fits the post-crossing binned medians in linear space and in log
    space and keeps the better fit: a linear rise extrapolates correctly
    in linear space, an accelerating (exponential-like) or ratio-doubling
    two-stage rise in log space. (Curvature of the log-values was tried
    as the selector and rejected: with 8-10 noisy binned points its
    noise band swallows the signal, and it misclassified a true linear
    rise; R-squared selection keeps every dev case and most synthetic
    rises right.)
    """
    vals = [math.exp(x) for x in cy]
    t0 = ct[cross]
    t1 = ct[-1]
    if t1 <= t0:
        return ct[cross]
    nb = 12
    bins = [[] for _ in range(nb)]
    for tt, vv in zip(ct[cross:], vals[cross:]):
        b = min(nb - 1, int((tt - t0) / (t1 - t0) * nb))
        bins[b].append(vv)
    pts = []
    for b in range(nb):
        if bins[b]:
            pts.append((t0 + (b + 0.5) * (t1 - t0) / nb, med(bins[b])))
    lo_v = base_v * 1.15
    hi_v = base_v + 0.8 * (end_v - base_v)
    fit = [p for p in pts if lo_v <= p[1] <= hi_v]
    if len(fit) < 3:
        fit = pts
    if len(fit) < 2:
        return (ct[cross - 1] + ct[cross]) / 2.0 if cross > 0 else ct[0]
    lin = _ols(fit)
    lpts = [(a, math.log(b)) for a, b in fit if b > 0]
    lg = _ols(lpts) if len(lpts) >= 2 else None
    if lg is not None and lg[0] > 0 and (lin is None or lg[2] > lin[2]):
        onset = (math.log(base_v) - lg[1]) / lg[0]
    elif lin is not None and lin[0] > 0:
        onset = (base_v - lin[1]) / lin[0]
    else:
        return (ct[cross - 1] + ct[cross]) / 2.0 if cross > 0 else ct[0]
    return min(max(onset, ct[0]), ct[cross])


def split_stat(cy, sig):
    """Strongest two-sample level split: (t, index, mean difference).

    t is the difference of the before/after means over its standard
    error under per-reading noise sig. A genuine level change scores
    far above the ~3.5 ceiling of pure noise, even when the change is
    small next to sig, because the test pools every reading. A smooth
    drift also scores high, so this is only evidence of a change, never
    on its own proof of a sharp step: the caller also checks that the
    split difference covers most of the end-vs-baseline gap.
    """
    n = len(cy)
    if n < 16 or sig <= 0:
        return 0.0, 0, 0.0
    tot = sum(cy)
    pre = sum(cy[:8])
    best = (0.0, 0, 0.0)
    for j in range(8, n - 7):
        if j > 8:
            pre += cy[j - 1]
        m1 = pre / j
        m2 = (tot - pre) / (n - j)
        se = sig * math.sqrt(1.0 / j + 1.0 / (n - j))
        if se <= 0:
            continue
        tt = abs(m2 - m1) / se
        if tt > best[0]:
            best = (tt, j, m2 - m1)
    return best


def classify(t, v):
    thr = floor_threshold(t, v)
    act = [(tt, vv) for tt, vv in zip(t, v) if thr is None or vv > thr]
    ta = [a[0] for a in act]
    n = len(act)
    if n < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14:
        return "insufficient_data", None
    y = [math.log(max(vv, 1e-12)) for _, vv in act]
    keep = [True] * n
    for i in range(n):
        lm = med(y[max(0, i - 4):i]) if i > 0 else None
        rm = med(y[i + 1:i + 5]) if i < n - 1 else None
        if (lm is not None and rm is not None and abs(lm - rm) < 0.35
                and y[i] - max(lm, rm) > 0.7):
            keep[i] = False
    ct = [ta[i] for i in range(n) if keep[i]]
    cy = [y[i] for i in range(n) if keep[i]]
    cn = len(ct)
    if cn < 6:
        return "no_change", None
    sig = sigma_of(cy)
    m = window_of(cn)
    # Rule C tail: insufficient unless an earlier confirmed change exists.
    tj = c_tail(ta, ct, cy, m, sig)
    if tj is not None and not has_change(cy[:tj], sigma_of(cy[:tj])):
        return "insufficient_data", None
    if tj is not None:
        ct, cy, cn = ct[:tj], cy[:tj], tj
        sig = sigma_of(cy)
        m = window_of(cn)
    cross, rmin, rmax = find_cross(cy, m)
    gate = max(0.20, 4 * sig)
    tsp, _, dsp = split_stat(cy, sig)
    if cross is None or (rmax - rmin <= gate
                         and sharpest(cy) <= max(0.10, 2.5 * sig)
                         and tsp <= 4.5):
        if tj is not None:
            return "insufficient_data", None
        return "no_change", None
    start = med(cy[:m])
    end = med(cy[-m:])
    if rmax - start < 0.10 and start - rmin > 0.25 \
            and abs(end - start) < max(0.15, 3 * sig):
        return "no_change", None
    base = med(cy[:max(6, cross // 2)]) if cross >= 6 else med(cy[:cross + 1])
    base_v = math.exp(base)
    end_v = math.exp(end)
    if rmax - base > max(0.25, 4 * sig) and end - base < 0.5 * (rmax - base):
        lvl = (base + rmax) / 2.0
        el = [ct[i] for i in range(cn) if cy[i] > lvl]
        if el and len(el) >= 4 and (max(el) - min(el)) >= 3:
            j, _ = refine_sep(ct, cy, cross)
            return "spike_recovery", (ct[j - 1] + ct[j]) / 2.0
        # Not a spike after all: fall through to step/rise logic.
    q1 = med(cy[cross + m:cross + 2 * m]) if cn - cross >= 2 * m \
        else med(cy[cross:cross + m])
    q4 = med(cy[-m:])
    rising = (q4 - q1) > max(0.15, 3 * sig)
    seg = cy[cross + m:]
    tseg = ct[cross + m:]
    sl_change = 0.0
    if len(seg) >= 8:
        h0 = len(seg) // 2
        half, th = seg[h0:], tseg[h0:]
        nb = 6
        bins = [[] for _ in range(nb)]
        for tt, vv in zip(th, half):
            b = min(nb - 1, int((tt - th[0]) / max(1e-9, th[-1] - th[0]) * nb))
            bins[b].append(vv)
        pts = [(th[0] + (b + 0.5) * (th[-1] - th[0]) / nb, med(bins[b]))
               for b in range(nb) if bins[b]]
        if len(pts) >= 3:
            nn = len(pts)
            mx = sum(p[0] for p in pts) / nn
            my = sum(p[1] for p in pts) / nn
            den = sum((a - mx) ** 2 for a, b in pts)
            if den > 0:
                slope = sum((a - mx) * (b - my) for a, b in pts) / den
                sl_change = slope * (th[-1] - th[0])
    if rising or sl_change > 0.35:
        return "sustained_rise", rise_onset(ct, cy, cross, base_v, end_v)
    j, sh = refine_sep(ct, cy, cross)
    # A sharp jump is a step even when the end-vs-baseline gap is small
    # next to the per-reading noise: sh compares two 6-reading medians,
    # so its own noise is far below sig, and the old end-base gate
    # (3 * sig) rejected genuine small steps at moderate noise. The
    # split test is the same evidence pooled over all readings: a real
    # step's split difference covers nearly all of the end-vs-baseline
    # gap, while a smooth drift's split difference is only about 0.6-0.75
    # of it: the drift keeps moving after the split, so its before/after
    # means differ by less than the full end-to-end change.
    # Either kind of sharpness needs a real end-vs-baseline gap first:
    # without it the ratio test is vacuous (dev-5, whose end sits below
    # its baseline, was called a step by the bare ratio test), and a
    # 0.12 floor sits between the largest negligible drift in the dev
    # set (dev-2, 0.10) and the smallest real step (dev-4, 0.17).
    sharp_sh = (sh >= 0.4 * (end - base) and sh > max(0.10, 2.5 * sig))
    sharp_sp = tsp > 4.5 and abs(dsp) >= 0.85 * (end - base)
    if end - base > 0.12 and (sharp_sh or sharp_sp):
        onset = (ct[j - 1] + ct[j]) / 2.0
        # The local separation is a 6-reading median difference, so at
        # high noise it can peak at a stray excursion far from the step.
        # The split location pools every reading, so when the two
        # disagree by more than the onset tolerance the split is the
        # trustworthy one.
        _, jsp, _ = split_stat(cy, sig)
        if sharp_sp and jsp > 0:
            onset_sp = (ct[jsp - 1] + ct[jsp]) / 2.0
            if abs(onset_sp - onset) > 4:
                onset = onset_sp
        return "step_stable", onset
    if end - base < max(0.10, 3 * sig):
        return "no_change", None
    if end - base > max(0.30, 6 * sig):
        return "sustained_rise", rise_onset(ct, cy, cross, base_v, end_v)
    return "no_change", None


def solve_case(data):
    t = data["timestamps"]
    v = data["values"]
    label, onset = classify(t, v)
    if onset is not None:
        onset = round(min(max(onset, t[0]), t[-1]), 4)
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    # Clean only the contents of the output directory, never the
    # directory itself (it may be a separately mounted volume).
    for name in os.listdir(out_dir):
        path = os.path.join(out_dir, name)
        try:
            if os.path.isdir(path) and not os.path.islink(path):
                import shutil
                shutil.rmtree(path)
            else:
                os.remove(path)
        except OSError:
            pass
    try:
        names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    except OSError:
        return 0
    for name in names:
        stem = name[:-3]
        out_path = os.path.join(out_dir, stem + ".out")
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                data = json.loads(fh.read())
            result = solve_case(data)
        except Exception:
            result = {"label": "no_change", "onset_time": None}
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(result) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
