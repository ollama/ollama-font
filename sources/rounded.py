"""Ollama Rounded: the letters of Ollama with round stroke ends and corners.

Each stroke ends in a half circle that touches both of its sides. A round end looks short, so it reaches slightly past the line,
as the top of an o does. Outer corners are rounded by half a stroke; inner corners stay sharp, which keeps counters open.
Widths, spacing and kerning are Ollama's, so one font can replace the other without moving anything.
"""
import math
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables.TupleVariation import TupleVariation
from fontTools.ttLib.tables._g_l_y_f import GlyphCoordinates
import inter, ollama
from inter import M, P

# Inter has three weights at each of two sizes. Round ends do not blend in a straight line between them, so they are drawn at
# more, and what differs from Inter's straight blend is stored as a correction. Widths, and letters that need none, stay exactly Inter's.
WEIGHTS = [0, -1, 1, -.5, .25, .5, .75]
PLACES = [(o, w) for o in (0, 1) for w in WEIGHTS]
REACHES = {-.5: (-1, -.5, 0), .25: (0, .25, .5), .5: (.25, .5, .75), .75: (.5, .75, 1)}
def write(font, name, full):
    at = dict(zip(PLACES, full)); out = []
    def add(d, where):
        d = [tuple(int(round(v)) for v in q) for q in d]
        if any(max(map(abs, q)) > 1 for q in d): out.append(TupleVariation(where, d))
    masters = [np.round(at[p]) for p in M]
    for d, where in list(zip(inter.MODEL.getDeltas([m.copy() for m in masters]), inter.SUPPORTS))[1:]:
        d = [tuple(int(round(v)) for v in q) for q in d]
        if any(v != (0, 0) for v in d): out.append(TupleVariation(where, d))
    blend = dict(zip(PLACES, between(masters)))
    for w, reach in REACHES.items():
        small, large = at[0, w] - blend[0, w], at[1, w] - blend[1, w]; add(small, {"wght": reach}); add(large - small, {"wght": reach, "opsz": (0, 1, 1)})
    font["gvar"].variations[name] = out
def between(ms):
    """Inter's six masters, blended to each of ours."""
    at = dict(zip(M, ms)); return [at[o, 0] * (1 - abs(w)) + at[o, math.copysign(1, w) if w else 0] * abs(w) for o, w in PLACES]

CORNER = math.radians(22)      # a sharper turn than this is a corner
INNER = math.radians(30)      # a turn this sharp ends the side of a stroke
END = 1.8                      # an edge up to this many stems long, between two corners, is the end of a stroke
REACH = lambda stem: 12 + .035 * stem        # how far an end reaches past the line, in font units
RADIUS = .5                    # of an outer corner, in stems
KNOWN = {"y.sups", "uni04BE"}      # a sliver at the foot of the raised y in Thin, and the tail of Ҿ, which laps over the letter; neither shows
def unfinished(name, what):
    """Stop the build when a letter cannot be drawn round, rather than let a torn one through."""
    if name not in KNOWN: raise ValueError(f"{name}: {what}")
# ---- Outlines as quadratic segments: (start, control or None, end) -----------------------------------------------
def unit(v): return v / (math.hypot(*v) or 1)
def turn(a, b): return math.atan2(a[0] * b[1] - a[1] * b[0], a @ b)
def leaving(s): return unit((s[1] if s[1] is not None and math.hypot(*(s[1] - s[0])) > .5 else s[2]) - s[0])
def arriving(s): return unit(s[2] - (s[1] if s[1] is not None and math.hypot(*(s[2] - s[1])) > .5 else s[0]))

def explicit(pts, flags):
    n = len(pts); P, F = [], []
    for i in range(n):
        P.append(pts[i]); F.append(flags[i])
        if not flags[i] and not flags[(i + 1) % n]: P.append((pts[i] + pts[(i + 1) % n]) / 2); F.append(1)
    k = F.index(1); P, F = P[k:] + P[:k], F[k:] + F[:k]; segs = []; i = 0; m = len(P)
    while i < m:
        if F[(i + 1) % m]: segs.append((P[i], None, P[(i + 1) % m])); i += 1
        else: segs.append((P[i], P[(i + 1) % m], P[(i + 2) % m])); i += 2
    return segs

STEPS = np.linspace(0, 1, 25)[:-1, None]
def sample(segs, n=24):
    t = STEPS if n == 24 else np.linspace(0, 1, n + 1)[:-1, None]
    return np.vstack([a * (1 - t) + b * t if c is None else (1 - t) ** 2 * a + 2 * t * (1 - t) * c + t * t * b for a, c, b in segs])
def length(s):
    a, c, b = s; t = STEPS; p = a * (1 - t) + b * t if c is None else (1 - t) ** 2 * a + 2 * t * (1 - t) * c + t * t * b
    p = np.concatenate([p, b[None]]); d = p[1:] - p[:-1]; return float(np.hypot(d[:, 0], d[:, 1]).sum())
def backwards(segs): return [(b, c, a) for a, c, b in reversed(segs)]
def split(s, t):
    a, c, b = s
    if c is None: m = a + (b - a) * t; return (a, None, m), (m, None, b)
    p, q = a + (c - a) * t, c + (b - c) * t; m = p + (q - p) * t; return (a, p, m), (m, q, b)

def position(run, d):
    """Which segment this length along a run falls in, and how far into it."""
    for i, s in enumerate(run):
        L = length(s)
        if d < L or i == len(run) - 1: break
        d -= L
    lo, hi = 0, 1
    for _ in range(30):
        mid = (lo + hi) / 2
        if length(split(s, mid)[0]) < d: lo = mid
        else: hi = mid
    return i, min(hi, .999) if d > 1e-6 else 0

def piece(run, frm, to):
    """The part of a run between two positions."""
    (i, t), (j, u) = frm, to
    if i == j: s = split(run[i], t)[1] if t else run[i]; return [split(s, (u - t) / (1 - t))[0] if u < 1 else s]
    return [split(run[i], t)[1] if t else run[i], *run[i + 1:j], split(run[j], u)[0] if u < 1 else run[j]]

def smooth(segs):
    """One cubic through a stretch of curve, as the two control points of a pair of quadratics, and how far it strays."""
    p = np.vstack([sample(segs), segs[-1][2]]); a, b = p[0], p[-1]; t0, t1 = leaving(segs[0]), arriving(segs[-1]); L = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; h = k = L[-1] / 3
    chord = unit(b - a); bow = np.abs((p - a) @ np.array([-chord[1], chord[0]])).max()
    if bow > .3 and L[-1] > 1:
        u = L / L[-1]
        for _ in range(8):
            B0, B1, B2, B3 = (1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u * u * (1 - u), u ** 3
            m = np.c_[np.r_[B1 * t0[0], B1 * t0[1]], np.r_[-B2 * t1[0], -B2 * t1[1]]]; r = p - np.outer(B0 + B1, a) - np.outer(B2 + B3, b)
            h, k = np.clip(np.linalg.lstsq(m, np.r_[r[:, 0], r[:, 1]], rcond=None)[0], L[-1] * .15, L[-1] * .6)
            q = np.outer(B0, a) + np.outer(B1, a + t0 * h) + np.outer(B2, b - t1 * k) + np.outer(B3, b); w = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; u = np.interp(L / L[-1], w / w[-1], u)
    offs = [a + t0 * h * .75, b - t1 * k * .75]; m = (offs[0] + offs[1]) / 2; t = np.linspace(0, 1, 12)[:, None]      # how far the pair strays from the curve
    q = np.vstack([(1 - t) ** 2 * u + 2 * t * (1 - t) * c + t * t * v for u, c, v in ((a, offs[0], m), (m, offs[1], b))])
    d = np.diff(q, axis=0); n = np.maximum(np.hypot(*d.T), 1e-9); at = p[::max(1, len(p) // 40)]; w = at[:, None] - q[None, :-1]; along = np.clip((w * d).sum(2) / n ** 2, 0, 1)
    return offs, float(np.hypot(*(w - along[..., None] * d).transpose(2, 0, 1)).min(1).max())

def redrawn(parts, name):
    """The same stretch of curve at every master, redrawn with the same number of points at each: as few as follow it closely."""
    for pieces in PIECES:
        out, worst = [], 0
        for segs in parts:
            L = sum(map(length, segs)); at = [(0, 0), *(position(segs, L * k / pieces) for k in range(1, pieces)), (len(segs) - 1, 1)]; pts = []
            for f, t in zip(at, at[1:]): x = piece(segs, f, t); offs, miss = smooth(x); worst = max(worst, miss); pts += [(x[0][0], True), *((q, False) for q in offs)]
            out.append(pts)
        if worst < CLOSE: break
    MISS.append((worst, name)); return out

MISS, PIECES, CLOSE = [], (2, 3, 4, 6, 8, 10), .5
def side(runs, cuts, left, right, name):
    """One side of a stroke at every master, from the middle of one round end to the middle of the next.
    left and right: for each master, where that middle is, which way the outline runs there, and the control points between it and the side."""
    n, all_ = len(runs[0]), range(len(runs)); whole = [sum(map(length, r)) for r in runs]
    start = [position(r, c[0]) for r, c in zip(runs, cuts)]; stop = [position(r, w - c[1]) if c[1] > 1e-6 else (n - 1, 1) for r, c, w in zip(runs, cuts, whole)]
    line = lambda k: all(r[k][1] is None for r in runs)
    if n == 1 and line(0): return [[*((q, False) for q in l[2]), (q[0], True), (q[2], True), *((q, False) for q in r[2]), (r[0], True)] for x, f, t, l, r in zip(runs, start, stop, left, right) for q in piece(x, f, t)]
    joint = [k for k in range(1, n) if any(abs(turn(arriving(r[k - 1]), leaving(r[k]))) > INNER for r in runs)]       # other strokes join here
    i, j = max(i for i, _ in start), min(j for j, _ in stop); least, most = (joint[0] - 1, joint[-1]) if joint else (n - 1, 0); radius = lambda e: math.hypot(*(e[0] - e[3]))
    if not (i == 0 and line(0)):
        while i < least and any(sum(map(length, piece(runs[m], start[m], (i, 1)))) < radius(left[m]) for m in all_): i += 1
    if not (j == n - 1 and line(n - 1)):
        while j > most and any(sum(map(length, piece(runs[m], (j, 0), stop[m]))) < radius(right[m]) for m in all_): j -= 1
    if i >= j: whole_ = [piece(r, f, t) for r, f, t in zip(runs, start, stop)]; body = [x + [(w[-1][2], True)] for x, w in zip(redrawn(whole_, name), whole_)]
    else:
        heads, tails = [piece(r, f, (i, 1)) for r, f in zip(runs, start)], [piece(r, (j, 0), t) for r, t in zip(runs, stop)]
        one = [[(h[0][0], True)] for h in heads] if i == 0 and line(0) else redrawn(heads, name)
        two = [[(h[0][0], True)] for h in tails] if j == n - 1 and line(n - 1) else redrawn(tails, name)
        body = [x + [(q, on) for a, c, b in r[i + 1:j] for q, on in ((a, True), (c, False)) if q is not None] + y + [(h[-1][2], True)] for r, x, y, h in zip(runs, one, two, tails)]
    return [[*((q, False) for q in l[2]), *b, *((q, False) for q in r[2]), (r[0], True)] for l, b, r in zip(left, body, right)]

# ---- Finding ends and corners, on the Regular text master ---------------------------------------------------------
def winding(poly, q):
    a = poly - q; b = np.roll(a, -1, 0); return round(float(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)).sum() / (2 * math.pi)))

def pair(segs, corners, turns, stem):
    K = len(corners); out = []
    for k in range(K):
        i, j = corners[k], corners[(k + 1) % K]
        if K > 1 and (i + 1) % len(segs) == j and segs[i][1] is None and turns[k] * turns[(k + 1) % K] > 0 and length(segs[i]) < END * stem \
           and math.radians(109) < abs(turns[k] + turns[(k + 1) % K]) < math.radians(240): out.append((length(segs[i]), k))
    return out

def plan(contours, stem):
    """For each contour: the outward corners in plain sight, and which neighbouring pairs of them make the end of a stroke."""
    polys = [sample(s, 10) for s in contours]; out = []
    def ink(q): return sum(winding(p, q) for p in polys) != 0
    for segs in contours:
        corners, turns = [], []
        for i, s in enumerate(segs):
            th = turn(arriving(segs[i - 1]), leaving(s))
            if abs(th) < CORNER: continue
            ring = np.mean([ink(s[0] + 9 * np.array([math.cos(a), math.sin(a)])) for a in np.linspace(0, 2 * math.pi, 48, endpoint=False)])
            if abs(ring - (math.pi - abs(th)) / (2 * math.pi)) < .08: corners.append(i); turns.append(th)
        K = len(corners); pairs = pair(segs, corners, turns, stem)
        tiny = {i for k in range(K) if K > 1 and (corners[k] + 1) % len(segs) == corners[(k + 1) % K] and length(segs[corners[k]]) < .2 * stem for i in (k, (k + 1) % K)}
        if tiny:       # a sliver left where two strokes meet, not an end
            corners, turns = [c for k, c in enumerate(corners) if k not in tiny], [t for k, t in enumerate(turns) if k not in tiny]; K = len(corners); pairs = pair(segs, corners, turns, stem)
        ends, used = {}, set()
        for _, k in sorted(pairs):
            if {k, (k + 1) % K} & used: continue
            used |= {k, (k + 1) % K}; ends[k] = True
        out.append((corners, ends, 1 if sum(turns) > 0 else -1))
    return out

# ---- Drawing them --------------------------------------------------------------------------------------------------
class Side:
    """One side of a stroke, walked away from its end: where it is, how far along, and the way into the stroke."""
    def __init__(self, run, out, inward, reach):
        # Stop where another stroke joins.
        stop = next((i for i in range(1, len(run)) if abs(turn(arriving(run[i - 1]), leaving(run[i]))) > INNER), len(run)); run = run[:stop]
        p = np.vstack([sample(run), run[-1][2]]); keep = np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 1e-3]; p = p[keep]
        self.long = sum(map(length, run)); self.reach = reach
        if reach: p = np.vstack([p[0] - out * reach, p])
        last = unit(p[-1] - p[-2]); p = np.vstack([p, p[-1] + last * 6000])
        d = np.diff(p, axis=0); n = np.hypot(*d.T); d = d / n[:, None]; self.p = p; self.s = np.r_[0, np.cumsum(n)]
        v = np.vstack([d[:1], (d[1:] + d[:-1]) / 2, d[-1:]]); v /= np.hypot(*v.T)[:, None]
        self.n = np.c_[-v[:, 1], v[:, 0]] * inward      # into the stroke

def first(x, v):
    """Where x first rises through zero, as an index and a fraction."""
    k = int(np.argmax(x >= 0)); return (None if x[k] < 0 else 0.0 if k == 0 else k - 1 + x[k - 1] / (x[k - 1] - x[k])) if len(x) else v
def at(a, u): k = min(int(u), len(a) - 2); return a[k] + (a[k + 1] - a[k]) * (u - k)

def arc(c, a, b, way, n):
    """Control points of n quadratics round c from a to b; the points between them are implied."""
    u, v = math.atan2(*(a - c)[::-1]), math.atan2(*(b - c)[::-1]); t = (v - u) * way % (2 * math.pi); t = t if t < 6.1 else 0; r = math.hypot(*(a - c)) / math.cos(t / n / 2)
    return [c + r * np.array([math.cos(u + way * t * (i + .5) / n), math.sin(u + way * t * (i + .5) / n)]) for i in range(n)]

def cap(A, B, way):
    """The circle that touches both sides of a stroke and the line across its end."""
    p, q = A.p[0], B.p[0]; e = unit(q - p); inn = np.array([-e[1], e[0]]) * way
    def centre(S, r): m = S.p + S.n * r; u = first((m - p) @ inn - r, None); return None if u is None else (at(m, u), u)
    def fits(r): a, b = centre(A, r), centre(B, r); return bool(a and b and (b[0] - a[0]) @ e > 0)
    steps = np.linspace(.02, 1.2, 60) * math.hypot(*(q - p)); k = next((k for k, r in enumerate(steps) if not fits(r)), len(steps) - 1)   # the first that is too big
    lo, hi = steps[k - 1] if k else 0, steps[k]
    for _ in range(30):
        r = (lo + hi) / 2
        if fits(r): lo = r
        else: hi = r
    a, b = centre(A, lo), centre(B, lo)
    if not (a and b and lo > 0): return None
    c = (a[0] + b[0]) / 2; return c, c - inn * lo, at(A.p, a[1]), at(B.p, b[1]), at(A.s, a[1]), at(B.s, b[1])

def fillet(A, B, r):
    """The circle of this radius that touches both sides of a corner."""
    a, b = A.p + A.n * r, B.p + B.n * r; d1, d2 = np.diff(a, axis=0), np.diff(b, axis=0)
    den = d1[:, None, 0] * d2[None, :, 1] - d1[:, None, 1] * d2[None, :, 0]; w = b[None, :-1] - a[:-1, None]
    with np.errstate(divide="ignore", invalid="ignore"): t = (w[..., 0] * d2[None, :, 1] - w[..., 1] * d2[None, :, 0]) / den; u = (w[..., 0] * d1[:, None, 1] - w[..., 1] * d1[:, None, 0]) / den
    hit = np.argwhere((t >= 0) & (t <= 1) & (u >= 0) & (u <= 1))
    if not len(hit): return None
    i, j = min(map(tuple, hit), key=lambda h: h[0] + h[1]); ua, ub = i + t[i, j], j + u[i, j]
    return at(a, ua), at(A.p, ua), at(B.p, ub), at(A.s, ua), at(B.s, ub)

def rounded(masters, found, stems, name):
    """One contour, at every master, with its ends and corners drawn round."""
    corners, ends, way = found; n, K = len(masters[0]), len(corners)
    if not K: return [[(q, on) for a, c, b in segs for q, on in ((a, True), (c, False)) if q is not None] for segs in masters]
    span = [(corners[k], corners[(k + 1) % K] if corners[(k + 1) % K] > corners[k] else corners[(k + 1) % K] + n) for k in range(K)]
    runs = [[[segs[j % n] for j in range(*ab)] for ab in span] for segs in masters]; features = [k for k in range(K) if (k - 1) % K not in ends]
    cuts = [[[0, 0] for _ in range(K)] for _ in masters]; circles = [{} for _ in masters]
    for m, stem in enumerate(stems):
        for k in features:
            end = k in ends; ia, ib = (k - 1) % K, (k + 1) % K if end else k; back, after = backwards(runs[m][ia]), runs[m][ib]; r = REACH(stem) if end else 0
            A = Side(back, leaving(back[0]), -way, r); B = Side(after, leaving(after[0]), way, r)
            if end:
                got = cap(A, B, way)
                if got is None: got = ((A.p[0] + B.p[0]) / 2, (A.p[0] + B.p[0]) / 2, A.p[0], B.p[0], 0, 0); unfinished(name, "an end stayed flat")
                c, tip, pa, pb, sa, sb = got
            else:
                rad = RADIUS * stem; rad = min(rad, .48 * length(back[0]), .48 * length(after[0])) if name in ("uni0414", "uni0434") else rad; got = fillet(A, B, rad)      # both feet of д alike
                while (got is None or got[3] > .48 * A.long or got[4] > .48 * B.long) and rad > 1: rad *= .9; got = fillet(A, B, rad)
                c, pa, pb, sa, sb = got or (A.p[0], A.p[0], B.p[0], 0, 0); tip = None
            cuts[m][ia][1], cuts[m][ib][0] = min(max(0, sa - r), .97 * A.long), min(max(0, sb - r), .97 * B.long); circles[m][k] = (c, tip, pa, pb, ia, ib)
        for i, c in enumerate(cuts[m]):
            room = .97 * sum(map(length, runs[m][i]))
            if sum(c) > room: f = room / sum(c); c[0] *= f; c[1] *= f
    sides = {i: [None, None] for i in range(K) if i not in ends}
    for m in range(len(masters)):
        for k in features:
            c, tip, pa, pb, ia, ib = circles[m][k]; A, B = backwards(runs[m][ia]), runs[m][ib]; (i, t), (j, u) = position(A, cuts[m][ia][1]), position(B, cuts[m][ib][0])
            a, b = split(A[i], t)[1][0] if t else A[i][0], split(B[j], u)[1][0] if u else B[j][0]
            if tip is None:                             # a corner: the middle of its arc
                off = arc(c, pa, pb, way, 2); move = (a - pa + b - pb) / 2; tip = (off[0] + off[1]) / 2
                if math.hypot(*(pa - pb)) < 1e-6: tip = pa
                else: tip = c + (tip - c); c, tip, pa, pb = c + move, tip + move, pa + move, pb + move
            v = tip - c; along = unit(np.array([-v[1], v[0]]) * way) if math.hypot(*v) > 1e-6 else unit(b - a if math.hypot(*(b - a)) > 1e-6 else leaving(B[0]))
            first, second = squeeze(arc(c, pa, tip, way, 2), c, pa, tip, a), squeeze(arc(c, tip, pb, way, 2), c, pb, tip, b)
            for i, e, x in ((ia, 1, first), (ib, 0, second)):
                if sides[i][e] is None: sides[i][e] = []
                sides[i][e].append((tip, along, x, c))
    done = {i: side([r[i] for r in runs], [c[i] for c in cuts], *sides[i], name) for i in sides}
    return [[q for k in features for q in done[circles[m][k][5]][m]] for m in range(len(masters))]

def squeeze(pts, c, side, tip, meets):
    """Where a side is too short for its half of the circle, the curve meets it early."""
    if math.hypot(*(side - meets)) < .01: return pts
    v = c - tip; across = unit(np.array([-v[1], v[0]])); basis = np.c_[across, side - tip]
    if abs(np.linalg.det(basis)) < 1e-6: return pts
    move = np.c_[across, meets - tip] @ np.linalg.inv(basis); return [tip + move @ (q - tip) for q in pts]

TAILS = {f"uni{ord(c):04X}" for c in "ЦЏҢӉӍЩҶҊӋӅҚҖҲҬҾӶцщџңӊҷӌӷҭӎӆԯҋқҗҳ"}      # the tail is drawn last

# ---- Overlaps -------------------------------------------------------------------------------------------------------
MERGE = {"four", "four.tf", "uni0490", "uni0491", "uni0459"}      # strokes drawn separately that share a corner

def merged(shapes, name):
    """The strokes of a letter joined into one outline, if that comes out the same way at every master."""
    import pathops
    def join(shape):
        path = pathops.Path(); pen = path.getPen()
        for segs in shape:
            pen.moveTo(tuple(segs[0][0]))
            for a, c, b in segs: pen.lineTo(tuple(b)) if c is None else pen.qCurveTo(tuple(c), tuple(b))
            pen.closePath()
        path.simplify(fix_winding=True, keep_starting_points=True); out = []
        for verb, pts in path.segments:
            pts = [np.array(q, float) for q in pts]
            if verb == "moveTo": out.append([]); here = pts[0]
            elif verb == "lineTo":
                if math.hypot(*(pts[0] - here)) > .5: out[-1].append((here, None, pts[0])); here = pts[0]
            elif verb == "qCurveTo":
                for k, c in enumerate(pts[:-1]): to = pts[-1] if k == len(pts) - 2 else (c + pts[k + 1]) / 2; out[-1].append((here, c, to)); here = to
            elif verb == "closePath" and math.hypot(*(out[-1][0][0] - here)) > .5: out[-1].append((here, None, out[-1][0][0]))
        for c in out:                                   # steps of a few units where the strokes met differ from master to master
            for i in reversed(range(len(c))):
                if length(c[i]) < 15: c[(i + 1) % len(c)] = (c[i][0], *c[(i + 1) % len(c)][1:]); del c[i]
        return out
    all_ = [join(s) for s in shapes]; first = all_[0]; kinds = [[x[1] is None for x in c] for c in first]; done = []
    for shape in all_:
        fit = []
        for c, kind in zip(first, kinds):
            best = [(sum(math.hypot(*(a[0] - b[0])) for a, b in zip(c, o[r:] + o[:r])), j, r) for j, o in enumerate(shape) if len(o) == len(c) for r in range(len(o)) if [x[1] is None for x in o[r:] + o[:r]] == kind]
            if not best: return traced(shapes, first, name)
            _, j, r = min(best); fit.append(shape[j][r:] + shape[j][:r])
        done.append(fit)
    return done

def tailed(shapes, name):
    """A letter and its tail in one outline, which passes from the letter to the tail and back where the two cross."""
    def cross(a, b):
        """Where two straight edges cross, as how far along each, and whether the first runs into the second's stroke."""
        u, v = a[2] - a[0], b[2] - b[0]; det = u[0] * v[1] - u[1] * v[0]
        return None if a[1] is not None or b[1] is not None or abs(det) < 1e-6 else (*np.linalg.solve(np.c_[u, -v], b[0] - a[0]), det)
    for shape in shapes:                                 # the tail starts on the line the letter stands on: start it a little inside the letter instead
        up = lambda q: q + np.array([0, 20]) if abs(q[1]) < 3 else q; shape[-1] = [(up(a), c, up(b)) for a, c, b in shape[-1]]
    way = 1 if sum(turn(arriving(a), leaving(b)) for a, b in zip(shapes[0][-1], shapes[0][-1][1:] + shapes[0][-1][:1])) > 0 else -1
    for k, letter in enumerate(shapes[0][:-1]):
        met = [(i, j, x) for i, a in enumerate(letter) for j, b in enumerate(shapes[0][-1]) if (x := cross(a, b)) and 0 < x[0] < 1 and 0 < x[1] < 1]
        if len(met) == 2 and met[0][2][2] * met[1][2][2] < 0: break
    else: unfinished(name, "its tail stayed apart"); return shapes
    (i, j, _), (m, n, _) = sorted(met, key=lambda x: x[2][2] * way)      # into the tail, and out again
    def walk(segs, frm, to, p, q):
        """The outline from a place on one edge to a place on another."""
        if frm == to and (q - p) @ (segs[frm][2] - segs[frm][0]) > 0: return [(p, None, q)]
        N = len(segs); return [(p, None, segs[frm][2]), *(segs[(frm + s) % N] for s in range(1, (to - frm - 1) % N + 1)), (segs[to][0], None, q)]
    out = []
    for shape in shapes:
        letter, tail = shape[k], shape[-1]; p, q = (a[0] + (a[2] - a[0]) * cross(a, b)[0] for a, b in ((letter[i], tail[j]), (letter[m], tail[n])))
        out.append([*shape[:k], walk(tail, j, n, p, q) + walk(letter, m, i, q, p), *shape[k + 1:-1]])
    return out

def tucked(shape):
    """The curl at the foot of £, drawn in from the left until it no longer pokes out past the round end of the foot."""
    curl, foot = shape[0], np.vstack([a for a, _, _ in shape[1]]); left, high = foot.min(0)[0], np.ptp(foot[:, 1]); at = curl[3][0]      # where it meets the left side of the stem
    k = max(at[0] - left - high / 2, 25) / (at[0] - left)
    move = lambda q: q if q is None or q[0] >= at[0] or q[1] >= at[1] else np.array([at[0] - (at[0] - q[0]) * k, q[1]]); return [[tuple(map(move, s)) for s in curl], *shape[1:]]

def traced(shapes, first, name):
    """The same join, worked out once and repeated at every master: each point of the joined outline is a point of one stroke, or the place where two straight edges cross."""
    flat = lambda shape: [s for c in shape for s in c]; base = flat(shapes[0]); every = [flat(s) for s in shapes]
    off = lambda q, s: abs(float((q - s[0]) @ np.array([-(v := unit(s[2] - s[0]))[1], v[0]]))) if -2 < (q - s[0]) @ unit(s[2] - s[0]) < math.hypot(*(s[2] - s[0])) + 2 else 1e9
    def source(q):
        near = min(range(len(base)), key=lambda i: math.hypot(*(base[i][0] - q)))
        if math.hypot(*(base[near][0] - q)) < 2.5: return near, None
        on = sorted((off(q, s), i) for i, s in enumerate(base) if s[1] is None); on = [i for d, i in on if d < 2.5]
        pairs = [(a, b) for k, a in enumerate(on) for b in on[k + 1:] if abs(turn(leaving(base[a]), leaving(base[b])) % math.pi - math.pi / 2) < 1.3]
        return pairs[0] if pairs else None
    def place(segs, how):
        a, b = how
        if b is None: return segs[a][0]
        p, u, q, v = segs[a][0], segs[a][2] - segs[a][0], segs[b][0], segs[b][2] - segs[b][0]; t = np.linalg.solve(np.c_[u, -v], q - p); return p + u * t[0]
    out = [[] for _ in shapes]
    for c in first:
        hows = [source(s[0]) for s in c]; curves = [None if s[1] is None else next((i for i, b in enumerate(base) if b[1] is not None and math.hypot(*(b[1] - s[1])) < 2.5 and min(math.hypot(*(b[0] - s[0])) + math.hypot(*(b[2] - s[2])), math.hypot(*(b[2] - s[0])) + math.hypot(*(b[0] - s[2]))) < 5), -1) for s in c]
        if None in hows or -1 in curves: unfinished(name, "its strokes stayed apart"); return shapes
        for o, segs in zip(out, every): pts = [place(segs, h) for h in hows]; o.append([(p, None if k is None else segs[k][1], q) for p, k, q in zip(pts, curves, pts[1:] + pts[:1])])
    return out

# ---- Assembly -------------------------------------------------------------------------------------------------------
def draw(job):
    """One letter with round ends, at every master; None if it has nothing to round."""
    name, ms, flags, ends, stems = job
    shapes = [[explicit(list(m[a:b]), flags[a:b]) for a, b in zip(ends, ends[1:])] for m in ms]; unfold(shapes)
    if name in MERGE: shapes = merged(shapes, name)
    if name in TAILS: shapes = tailed(shapes, name)
    if name == "sterling": shapes = [tucked(s) for s in shapes]
    found = plan(shapes[0], stems[0])
    if not any(f[0] for f in found): return None
    drawn = [rounded([sh[c] for sh in shapes], f, stems, name) for c, f in enumerate(found)]       # by contour, then master
    full = [np.vstack([*(q for contour in drawn for q, _ in contour[i]), m[-4:]]) for i, m in enumerate(ms)]; flat = [on for contour in drawn for _, on in contour[0]]
    assert all([on for contour in drawn for _, on in contour[i]] == flat for i in range(len(ms))), name
    return name, full, flat, [len(contour[0]) for contour in drawn]

def hook_below(name, src):
    """The hook of ę grows out of the very tip of the e. Once that tip is round, the corner of the hook would stand out beside it like a thorn, so the hook starts inside the tip and slides out from under it."""
    ms, ctrl = src.masters(name)
    if name != "eogonek": return ms
    k = ctrl.endPts[0] + 1; near = lambda i: np.abs(ms[0][:k] - ms[0][i]).sum(1); t = next(i for i in range(k, len(ms[0]) - 4) if near(i).min() < 3 and ms[0][i][1] > 100); j = int(near(t).argmin()); out = []
    assert [f & 1 for f in ctrl.flags[t:t + 5]] == [1, 0, 1, 0, 1] and ctrl.flags[j - 1] & 1
    for m in ms:
        m = m.copy(); inner, outer, end = m[j - 1], m[j], m[t + 4].copy(); half = np.hypot(*(outer - inner)) / 2; ahead = inter.unit(P(inner[1] - outer[1], outer[0] - inner[0])); middle = (inner + outer) / 2 - ahead * .68 * half      # of the round tip
        start = middle + (outer - inner) * .18; far = np.hypot(*(end - start)); a, b = start + (outer - inner) * .12 - ahead * far * .165, end + inter.unit(m[t + 3] - end) * far * .315
        m[t], m[t + 1], m[t + 2], m[t + 3] = start, a, (a + b) / 2, b; out.append(m)
    return out

def build(path):
    """Ollama, with round ends. Widths, spacing and kerning are not touched."""
    font = TTFont(path, recalcTimestamp=False); glyf = font["glyf"]; src = inter.Source(font)
    for n in font.getGlyphOrder(): font["gvar"].variations.get(n)
    stems = [float(np.ptp(m[:-4, 0])) for m in between(src.masters("l")[0])]
    jobs = [(name, between(hook_below(name, src)), [f & 1 for f in glyf[name].flags], [0, *(e + 1 for e in glyf[name].endPtsOfContours)], stems)
            for name in font.getGlyphOrder() if glyf[name].numberOfContours > 0 and name != ".notdef"]
    with ProcessPoolExecutor() as pool:                  # each letter is drawn on its own, so all of them at once
        done = list(pool.map(draw, jobs, chunksize=8))
    for name, full, flat, drawn in filter(None, done):
        g = glyf[name]; g.flags = bytearray(map(int, flat)); g.endPtsOfContours = [int(v) - 1 for v in np.cumsum(drawn)]; g.numberOfContours = len(drawn)
        g.flags[0] |= 0x40; g.coordinates = GlyphCoordinates([tuple(map(round, p)) for p in full[0][:-4]]); g.recalcBounds(glyf)
        font["hmtx"][name] = (font["hmtx"][name][0], g.xMin); write(font, name, full)
    for n in font.getGlyphOrder():                       # accented letters start where their rounded parts do
        if glyf[n].isComposite(): glyf[n].recalcBounds(glyf); font["hmtx"][n] = (font["hmtx"][n][0], glyf[n].xMin)
    for n, vs in font["gvar"].variations.items():       # leave out what can be worked out from neighbouring points
        pts, ctrl = glyf._getCoordinatesAndControls(n, font["hmtx"].metrics)
        for v in vs: v.optimize(list(pts), list(ctrl.endPts), tolerance=.5)
    ollama.finish(font, "Ollama Rounded"); return font

def unfold(shapes):
    """Drop a step of a few units that doubles back on itself, which would hide the corner beside it."""
    for k in range(len(shapes[0])):
        seg = shapes[0][k]
        for i in reversed(range(1, len(seg))):
            if length(seg[i]) < 12 and abs(turn(leaving(seg[i]), leaving(seg[(i + 1) % len(seg)]))) > 2.6:
                for s in shapes: s[k][i - 1] = (*s[k][i - 1][:2], s[k][i][2]); del s[k][i]
