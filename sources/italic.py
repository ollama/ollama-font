"""Ollama Italic and Ollama Rounded Italic: the upright letters, leaning 9.4 degrees, the angle of Inter's italic.

Slanting alone makes strokes heavier on one diagonal and lighter on the other, so round letters look lopsided and dots turn into
ovals. Here every edge is moved back by part of what its stroke gained or lost, equally on both sides of the stroke. Inter's italic,
which is drawn by hand, does the same to its letters, by about three quarters, and so does this one, to figures and signs as well.

The letters keep their upright forms: a two-story a, and an f that stands on the line. Widths are those of the upright, so a word
can turn italic without moving the rest of a line, and kerning is the same too: a slant keeps the gap between two letters.
"""
import math
import numpy as np
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables._g_l_y_f import GlyphCoordinates
from fontTools.varLib.iup import iup_delta
from fontTools.varLib.models import supportScalar
import inter, ollama, rounded
CORRECTION = .75
ANGLE = 9.4; K = math.tan(math.radians(ANGLE))
SYMBOLS = [0xB0, *range(0x2190, 0x2200), *range(0x2300, 0x2400), *range(0x25A0, 0x27C0)]       # degree, arrows, keys, shapes: these stay upright

def read(font, name, places):
    """A glyph's points at each (opsz, wght)."""
    coords, ctrl = font["glyf"]._getCoordinatesAndControls(name, font["hmtx"].metrics); base = np.array(coords, float); out = [base.copy() for _ in places]
    for v in font["gvar"].variations.get(name, []):
        d = iup_delta(v.coordinates, [tuple(p) for p in coords], list(ctrl.endPts)) if None in v.coordinates else v.coordinates; d = np.array(d, float)
        for a, (o, w) in zip(out, places): a += supportScalar({"opsz": o, "wght": w}, v.axes) * d
    return out

def gain(n):
    """How much heavier a stroke gets when it is slanted, by the direction across it. Upright and level strokes count as unchanged."""
    return 1 / math.hypot(n[0], n[1] - K * n[0]) - 1 + (1 - 1 / math.sqrt(1 + K * K)) * n[0] ** 2

def lean(masters, strokes, shift):
    """One contour at every master. strokes: for each master, the thickness of an upright and of a level stroke."""
    N = len(masters[0]); out = []
    def edges(p):
        """The direction of the outline into and out of each point, skipping points that coincide."""
        into, onto = [], []
        for i in range(N):
            j = next((j for j in range(1, N) if np.hypot(*(p[i] - p[i - j])) > .5), 1); k = next((k for k in range(1, N) if np.hypot(*(p[(i + k) % N] - p[i])) > .5), 1)
            into.append(inter.unit(p[i] - p[i - j])); onto.append(inter.unit(p[(i + k) % N] - p[i]))
        return into, onto
    turns = [abs(math.atan2(inter.cross(a, b), a @ b)) for a, b in zip(*edges(masters[0]))]        # decided once, so that masters stay alike
    for p, (stem, bar), dx in zip(masters, strokes, shift):
        size = np.ptp(p, 0); dot = abs(size[0] - size[1]) < .12 * size.max() and size.max() < 2.4 * stem and N > 5
        def moved(d):
            """Across an edge that ran along d: which way is out once it leans, and how far to move."""
            n = np.array([-d[1], d[0]]); t = size.mean() if dot else math.hypot(stem * n[0], bar * n[1]); return inter.unit(np.array([n[0], n[1] - K * n[0]])), -t / 2 * gain(n) * CORRECTION
        q = np.c_[p[:, 0] + K * p[:, 1] + dx, p[:, 1]]
        for i, (a, b) in enumerate(zip(*edges(p))):
            if turns[i] < .3 and a @ b > 0:                       # along a curve, a point and its handles have to slide together, or the curve turns lumpy
                d = inter.unit(a + b); a, b = (np.array([d[0] * c - d[1] * t, d[0] * t + d[1] * c]) for c, t in ((math.cos(.15), -math.sin(.15)), (math.cos(.15), math.sin(.15))))
            (n, s), (m, r) = moved(a), moved(b); det = inter.cross(n, m)
            if abs(det) > .15: q[i] += np.array([s * m[1] - r * n[1], r * n[0] - s * m[0]]) / det      # where the two moved edges meet
            else: q[i] += inter.unit(n + m) * (s + r) / 2 if np.hypot(*(n + m)) > .2 else 0
        out.append(q)
    return out

def build(path, family):
    font = TTFont(path, recalcTimestamp=False); glyf = font["glyf"]; order = font.getGlyphOrder(); soft = family != ollama.FAMILY
    places = rounded.PLACES if soft else inter.M; write = rounded.write if soft else lambda font, n, full: inter.write_deltas(font, n, full, [], full[0][-3, 0], getattr(glyf[n], "xMin", 0))
    sharp = inter.Source(font); all_ = {n: read(font, n, places) for n in order}
    thick = [(float(np.ptp(m[:-4, 0])), sharp.bar(*place)) for m, place in zip(all_["l"], places)]
    if soft: thick = [(t, float(np.ptp(m[:-4, 1]))) for (t, _), m in zip(thick, all_["hyphen"])]
    shift = [-K * np.ptp(m[:-4, 1]) / 2 for m in all_["x"]]
    cm = font.getBestCmap(); parts = lambda n: {c.glyphName for c in glyf[n].components} if glyf[n].isComposite() else set()
    leaning = {g for u, g in cm.items() if u not in SYMBOLS}; leaning |= {g for g in order if g.split(".")[0] in leaning}
    still = {g for u, g in cm.items() if u in SYMBOLS and not parts(g) & leaning}; still |= {c for n in still for c in parts(n)}      # a figure in a circle leans
    middle = {n: (getattr(glyf[n], "yMin", 0) + getattr(glyf[n], "yMax", 0)) / 2 for n in order}
    for n, ms in all_.items():
        g = glyf[n]
        if g.isComposite():
            for m in ms: m[:-4, 0] += K * (np.array([middle[n] - middle[c.glyphName] for c in g.components]) if n in still else m[:-4, 1])
            for c, (x, y) in zip(g.components, np.round(ms[0])): c.x, c.y = int(x), int(y)
        elif g.numberOfContours > 0:
            for a, b in zip([0, *(e + 1 for e in g.endPtsOfContours)], [e + 1 for e in g.endPtsOfContours]):
                for m, d, q in zip(ms, shift, lean([m[a:b].copy() for m in ms], thick, shift)): m[a:b] = m[a:b] + [K * middle[n] + d, 0] if n in still else q
            g.coordinates = GlyphCoordinates([tuple(map(round, p)) for p in ms[0][:-4]])
    for n in sorted(order, key=lambda n: glyf[n].isComposite()):
        if hasattr(glyf[n], "data") or glyf[n].numberOfContours: glyf[n].recalcBounds(glyf)
        font["hmtx"][n] = (font["hmtx"][n][0], getattr(glyf[n], "xMin", 0))
        if any(abs(m - all_[n][0]).max() > .5 for m in all_[n]): write(font, n, all_[n])
        else: font["gvar"].variations[n] = []
    anchors(font); names(font, family); inter.close(font); return font

def anchors(font):
    """Accents sit where the slant carries them."""
    def move(a):
        if a: a.XCoordinate += round(K * a.YCoordinate)
    for lk in font["GPOS"].table.LookupList.Lookup:
        for st in lk.SubTable:
            st = getattr(st, "ExtSubTable", st); kind = st.__class__.__name__
            if kind == "MarkBasePos": rows = [st.BaseArray.BaseRecord, "BaseAnchor", st.Mark1Array if hasattr(st, "Mark1Array") else st.MarkArray]
            elif kind == "MarkMarkPos": rows = [st.Mark2Array.Mark2Record, "Mark2Anchor", st.Mark1Array]
            else: continue
            for r in rows[0]:
                for a in getattr(r, rows[1]): move(a)
            for r in rows[2].MarkRecord: move(r.MarkAnchor)

def names(font, family):
    nm = font["name"]; ps = family.replace(" ", "")
    for i, v in {2: "Italic", 3: f"{ps}-Italic-{ollama.VERSION}", 4: f"{family} Italic", 6: f"{ps}-Italic", 17: "Italic", 25: f"{ps}Italic"}.items(): nm.removeNames(nameID=i); nm.setName(v, i, 3, 1, 0x409)
    for k in font["fvar"].instances:                     # the named weights
        style = nm.getDebugName(k.subfamilyNameID); style = "Italic" if style == "Regular" else f"{style} Italic"
        k.subfamilyNameID = nm.addMultilingualName({"en": style}, minNameID=255, mac=False); k.postscriptNameID = nm.addMultilingualName({"en": f"{ps}-{style.replace(' ', '')}"}, minNameID=255, mac=False)
    stat = font["STAT"].table; axis = next(i for i, a in enumerate(stat.DesignAxisRecord.Axis) if a.AxisTag == "ital")
    for v in stat.AxisValueArray.AxisValue:
        if getattr(v, "AxisIndex", None) == axis: v.Format, v.Value, v.Flags, v.ValueNameID = 1, 1, 0, nm.addMultilingualName({"en": "Italic"}, minNameID=255, mac=False); v.__dict__.pop("LinkedValue", None)
    font["OS/2"].fsSelection = font["OS/2"].fsSelection & ~(1 << 6) | 1; font["head"].macStyle |= 2; font["post"].italicAngle = -ANGLE
    font["hhea"].caretSlopeRise, font["hhea"].caretSlopeRun = 2048, round(2048 * K)
