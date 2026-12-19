"""Characters that terminals draw with: boxes, blocks, braille and small triangles. Ollama has none, so they are made here.

They fill the cell from edge to edge and the line from top to bottom, and reach a little past both, because a terminal rounds its
cells to whole points and would otherwise leave gaps. They are the same at every weight, so a bold word does not break a box.
"""
import math, unicodedata
import numpy as np
import pathops
LIGHT, HEAVY, GAP = 150, 290, 120                        # thickness of a light and a heavy line, and half the space between double lines
REACH = 56, 96                                           # how far lines and blocks go past the cell, across and up and down

def rect(l, b, r, t): return [((l, b), 1), ((l, t), 1), ((r, t), 1), ((r, b), 1)]
def circle(x, y, r):
    """Eight quadratics round a centre, clockwise."""
    k = r / math.cos(math.pi / 8); return [((x + k * math.cos(-a), y + k * math.sin(-a)), 0) for a in (math.pi / 8 + i * math.pi / 4 for i in range(8))]

def combine(add, cut=()):
    """Joined rectangles, less others, as contours."""
    def path(shapes):
        p = pathops.Path(); pen = p.getPen()
        for s in shapes: pen.moveTo(s[0][0]); [pen.lineTo(q) for q, _ in s[1:]]; pen.closePath()
        return p
    p = pathops.op(path(add), path(cut), pathops.PathOp.DIFFERENCE) if cut else path(add); p.simplify(fix_winding=True, clockwise=True); out = []
    for c in p.contours:
        pts = [tuple(map(round, a[0])) for v, a in c.segments if v in ("moveTo", "lineTo")]; pts = pts[:-1] if pts[0] == pts[-1] else pts; out.append([(q, 1) for q in pts])
    return out

def lines(name):
    """How thick each arm of a box character is, read from its Unicode name: light, heavy, double or nothing."""
    ways = dict(HORIZONTAL="LR", VERTICAL="UD", LEFT="L", RIGHT="R", UP="U", DOWN="D"); styles = dict(LIGHT="l", SINGLE="l", HEAVY="h", DOUBLE="d"); arms, loose, last = {}, [], None
    for phrase in name.split(" AND "):
        words = phrase.split(); style = next((styles[w] for w in words if w in styles), None); own = [a for w in words for a in ways.get(w, "")]
        if style: last = last or style; arms.update({a: style for a in own})
        else: loose += own
    return {**arms, **{a: last for a in loose}}

def box(u, cell, low, high):
    """One box character. low and high: the bottom and top of the line."""
    name = unicodedata.name(chr(u)).removeprefix("BOX DRAWINGS "); cx, cy = cell / 2, (low + high) / 2; X, Y = REACH; L, R, B, T = -X, cell + X, low - Y, high + Y; half = dict(l=LIGHT / 2, h=HEAVY / 2, d=GAP + LIGHT)
    if "DIAGONAL" in name:
        w = LIGHT * math.hypot(cell, high - low) / (high - low) / 2; up = [((-w, low), 1), ((cell - w, high), 1), ((cell + w, high), 1), ((w, low), 1)]; down = [((-w, high), 1), ((w, high), 1), ((cell + w, low), 1), ((cell - w, low), 1)]
        return combine([up, down]) if "CROSS" in name else [up] if "UPPER RIGHT" in name else [down]
    if "ARC" in name:
        h, r = LIGHT / 2, cell / 2; sx, sy = 1 if "RIGHT" in name else -1, 1 if "UP" in name else -1; n = 4; X = R if sx > 0 else L; Y = T if sy > 0 else B; ox, oy = cx + sx * r, cy + sy * r
        def bend(rad): return [((ox - sx * rad * math.cos(a) / math.cos(math.pi / 4 / n), oy - sy * rad * math.sin(a) / math.cos(math.pi / 4 / n)), 0) for a in ((i + .5) * math.pi / 2 / n for i in range(n))]
        out = [((cx - sx * h, Y), 1), ((cx - sx * h, oy), 1), *bend(r + h), ((ox, cy - sy * h), 1), ((X, cy - sy * h), 1), ((X, cy + sy * h), 1), ((ox, cy + sy * h), 1), *reversed(bend(r - h)), ((cx + sx * h, oy), 1), ((cx + sx * h, Y), 1)]
        return [out if sx * sy < 0 else out[::-1]]
    if "DASH" in name:
        n = 2 if "DOUBLE" in name else 3 if "TRIPLE" in name else 4; h = HEAVY / 2 if "HEAVY" in name else LIGHT / 2; a, b = (0, cell) if "HORIZONTAL" in name else (low, high); step = (b - a) / n; d = step * .6
        return [rect(a + step * (i + .5) - d / 2, cy - h, a + step * (i + .5) + d / 2, cy + h) if "HORIZONTAL" in name else rect(cx - h, a + step * (i + .5) - d / 2, cx + h, a + step * (i + .5) + d / 2) for i in range(n)]
    arm = lines(name); add, cut = [], []
    for way, style in arm.items():
        side = "UD" if way in "LR" else "LR"; cross = [arm[s] for s in side if s in arm]; t = half[style]; inner = GAP
        reach = max([half[s] for s in cross], default=0)                                      # how far past the middle, to fill the corner
        if style != "d" and "d" in cross and len(cross) == 2 and dict(L="R", R="L", U="D", D="U")[way] not in arm: reach = -GAP      # a single line stops at a double one
        def strip(half_, frm):
            return {"L": rect(L, cy - half_, cx + frm, cy + half_), "R": rect(cx - frm, cy - half_, R, cy + half_), "U": rect(cx - half_, cy - frm, cx + half_, T), "D": rect(cx - half_, B, cx + half_, cy + frm)}[way]
        add.append(strip(t, reach))
        if style == "d": cut.append(strip(inner, (-half["l"] if "l" in cross else GAP if "d" in cross else 0) if not (cross and len(cross) == 2 and "l" in cross) else 0))
    single = [s for s, (w, st) in zip(add, arm.items()) if st != "d"]
    return combine([*combine(add, cut), *single]) if cut and single else combine(add, cut)

def block(u, cell, low, high):
    """Blocks: halves, eighths, quarters and shades."""
    X, Y = REACH; L, R, B, T = -X, cell + X, low - Y, high + Y; H = high - low; x, y = (lambda k: cell * k / 8), (lambda k: low + H * k / 8); k = u - 0x2580
    if u == 0x2580: return [rect(L, y(4), R, T)]
    if 0x2581 <= u <= 0x2588: return [rect(L, B, R, y(k) if k < 8 else T)]
    if 0x2589 <= u <= 0x258F: return [rect(L, B, x(8 - (k - 8)), T)]
    if u == 0x2590: return [rect(x(4), B, R, T)]
    if u == 0x2594: return [rect(L, y(7), R, T)]
    if u == 0x2595: return [rect(x(7), B, R, T)]
    if u <= 0x2593:                                      # light, medium and dark: small squares on an even grid
        nx, ny = 6, 12; w, h = cell / nx, H / ny; s = math.sqrt({0x2591: .25, 0x2592: .5, 0x2593: .75}[u]); return [rect(i * w + w * (1 - s) / 2, low + j * h + h * (1 - s) / 2, i * w + w * (1 + s) / 2, low + j * h + h * (1 + s) / 2) for i in range(nx) for j in range(ny)]
    q = dict(a=rect(L, y(4), x(4), T), b=rect(x(4), y(4), R, T), c=rect(L, B, x(4), y(4)), d=rect(x(4), B, R, y(4)))
    return combine([q[c] for c in {0x2596: "c", 0x2597: "d", 0x2598: "a", 0x2599: "acd", 0x259A: "ad", 0x259B: "abc", 0x259C: "abd", 0x259D: "b", 0x259E: "bc", 0x259F: "bcd"}[u]])

def braille(u, cell, cap):
    """Two by four dots."""
    at = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (0, 3), (1, 3)]; r = 118; return [circle(cell * (.31 + .38 * c), cap - r - (cap - 2 * r) * row / 3, r) for i, (c, row) in enumerate(at) if u - 0x2800 >> i & 1]

def triangle(way, cell, middle):
    s = 330; p = {"r": [(-s * .8, -s), (-s * .8, s), (s * .9, 0)], "l": [(s * .8, s), (s * .8, -s), (-s * .9, 0)], "u": [(-s, -s * .8), (0, s * .9), (s, -s * .8)], "d": [(s, s * .8), (0, -s * .9), (-s, s * .8)]}[way]
    return [[((cell / 2 + x, middle + y), 1) for x, y in p]]

def signs(cell, cap, middle, low, high):
    """Every character made here, by its code."""
    out = {u: box(u, cell, low, high) for u in range(0x2500, 0x2580)}; out.update({u: block(u, cell, low, high) for u in range(0x2580, 0x25A0)}); out.update({u: braille(u, cell, cap) for u in range(0x2800, 0x2900)})
    out.update({0x25B8: triangle("r", cell, middle), 0x25C2: triangle("l", cell, middle), 0x25B4: triangle("u", cell, middle), 0x25BE: triangle("d", cell, middle)})
    return out
