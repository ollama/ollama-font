"""Ollama: Inter 4.1, drawn friendlier.

Weights, capital height, x-height and level or upright stroke ends are Inter's, and corners stay sharp. What changes:

  1. Curved ends. In text Inter bends the ends of t, f, r and y; in headlines it flattens and shortens them. Here they bend,
     a little more than in Inter's text, at every size, and j joins them.
  2. Wider letters and open spacing. Letters open by about 4% in headlines and 1 to 2% in text, t and r by 10% or more.
     Headlines have more space between letters than in Inter, and word spaces are a little narrower.
  3. Taller ascenders. b, d, f, h, k and l stand 4% above the capitals, which tells l from I.
  4. The bowl of a meets the stem closer to level.
  5. Inter's alternates as the default: the open 6 and 9, and round commas and quotes. The features that turn them on in Inter
     (cv03, cv04, ss03) turn them off here. The 1 in tables has no foot, and figures in tables sit closer together.
  6. Rounder curves. Inter's bowls are slightly square. Here they move about 60% of the way to an ellipse, figures half as far.
  7. Dots are 9% larger, and round commas and quotes 5%.
  8. Text sits a little closer: letters lose 5 font units on each side below headline size, which reads like the other friendly
     grotesks and holds long paragraphs together better. Headlines are unchanged.
"""
import numpy as np
from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables._g_l_y_f import GlyphCoordinates
import inter
from inter import M, P, FLAT, contour
FAMILY, VERSION = "Ollama", "1.300"

# ---- The design, in numbers: (text, headlines) --------------------------------------------------------------------
ASC = 1550                                               # Inter: 1490, level with the capitals
WIDE = {**dict.fromkeys("oceOQ", (1.020, 1.052)), **dict.fromkeys("bdpqgCGD", (1.015, 1.045)), **dict.fromkeys("nhumas", (1.012, 1.042)),
        **dict.fromkeys("vwxyzkVWXYZK", (1.008, 1.030)), **dict.fromkeys("HNUMEFLT", (1.015, 1.032)), "t": (1.10, 1.13), "r": (1.10, 1.13), "f": (1.05, 1.07), "i": (1, 1), "l": (1, 1), "j": (1, 1), "I": (1, 1)}
LOWER, UPPER, FIGURES = (1.012, 1.035), (1.015, 1.035), (1.0, 1.020)     # letters not listed
LETTERS = (-10, 20)                                      # added to each letter's width, half on each side; text is a little tighter than Inter
DIAGONALS, LESS = set("vwxyzkAVWXYKj&"), .3              # letters that sit close already take this much of it
WORDS = (-34, -20)                                       # added to the word space, on top of that
BLACK = .55                                              # how much of that is left at Black, whose spaces are already narrow
TEXT_SHAPE = .2                                          # how far t, f, r, y and j move from Inter's text shape to its headline shape
BEND, LONGER = .15, 8                                    # how far their ends rise, as a share of their length, and how much further they reach
TABLES = (1262, 1226)                                    # the width of a figure in tables (Inter: 1328, 1320)
DEFAULTS = ("cv03", "cv04", "ss03")                      # Inter's alternates that trade places with the regular forms
LEVEL = .6                                               # how far the bowl of a moves from Inter's slope toward level
ROUNDER = .62                                            # how far a bowl moves from Inter's curve toward an ellipse
PIECES = 4                                               # how many curves draw a quarter of a bowl; with two, the bend comes and goes, and O looks flat on the diagonals
BOWLS = {*"oceOQCGDbdpqgnmhuRPBSsa", "oslash", "Oslash", "ohorn", "Ohorn", "uhorn", "oe", "OE", "ae", "eth", "thorn", "Thorn", "Eth", "dcroat", "Dcroat", "hbar", "eng", *FLAT}
BOWLS_FIGURES = {"zero", "two", "three", "five", "six", "eight", "nine"}        # half as far, or a narrow 0 comes to a point
DOTS, COMMAS = 1.09, 1.05                                # their size, next to Inter's
CROSSBARS = {("f", "f"): 36, ("f", "t"): 36, ("t", "f"): 16, ("t", "t"): 38, ("parenleft", "j"): 30}       # kerning added where strokes would meet, round ends included

mix = lambda pair, o: pair[0] + (pair[1] - pair[0]) * o

class Pen:
    """Inter at one master, widened and raised to our proportions."""
    def __init__(self, src, o, w, low, cap, rigid):
        self.src, self.o, self.w, self.low, self.cap, self.rigid, self.xh = src, o, w, low, cap, rigid, 1118 - 62 * o
        cm = src.font.getBestCmap(); self.figures = {g for g in cap if g.split(".")[0] in inter.DIGITS} | {cm[ord(c)] for c in inter.SYMBOLS if ord(c) in cm}

    def by(self, thin, regular, black): return regular + (black - regular) * self.w if self.w >= 0 else regular + (regular - thin) * self.w

    def width(self, name):
        key = FLAT.get(name, name.split(".")[0])
        if key in WIDE: return mix(WIDE[key], self.o)
        return mix(FIGURES if name in self.figures else LOWER if name in self.low else UPPER, self.o)

    def read(self, name, kx=1.0, ky=1.0, o=None):
        """Inter's points at opsz o, widened by kx, with the strokes of the size being drawn."""
        s, w = self.src, self.w; o = self.o if o is None else o
        wx = inter.solve(lambda q: s.stem(o, q) * kx, s.stem(self.o, w), w); wy = inter.solve(lambda q: s.bar(o, q), s.bar(self.o, w), w) if o != self.o else w
        return np.c_[s.at(name, o, wx)[:, 0] * kx, s.at(name, o, wy)[:, 1]]

    def lower(self, name, kx=None, o=None):
        o = self.o if o is None else o; kx = self.width(name) if kx is None else kx; xin = 1118 - 62 * o
        p = self.read(name, kx, o=o); y = p[:-4, 1]; top = y.max()
        if name in HOOKS: f = np.interp(y, [-2000, 0, xin, 1200, 3000], [-2000, 0, self.xh, 1200 + ASC + 10 - top, 3000 + ASC + 10 - top])      # the hook moves as one piece
        elif name in self.rigid: f = y + (self.xh - xin) * (y > xin / 2)
        else: f = np.interp(y, [-2000, 0, xin, 1490, 2500], [-2000, 0, self.xh, ASC, 2500 + ASC - 1490])
        p[:-4, 1] = f
        if o != self.o:                                  # the shape from part-way along opsz, the spacing from here
            full = self.read(name, kx); L, R = full[:-4, 0].min(), full[-3, 0] - full[:-4, 0].max()
            p[:, 0] += L - p[:-4, 0].min(); p[-4, 0] = 0; p[-3, 0] = p[:-4, 0].max() + R
        return p

    def upper(self, name, kx=None, o=None): return self.read(name, self.width(name) if kx is None else kx, o=o)

    def split(self, name, p):
        """Per contour, its points and flags."""
        _, ctrl = self.src.masters(name); out, s = [], 0
        for e in ctrl.endPts: out.append((list(p[s:e + 1]), [bool(f & 1) for f in ctrl.flags[s:e + 1]])); s = e + 1
        return out

    def keep(self, name, p): return [contour(*c) for c in self.split(name, p)], p[-3, 0]

HOOKS = {"f", "f.1", "f.i", "f.i.1", "longs", "germandbls", "germandbls.1"}

# ---- Letters ---------------------------------------------------------------------------------------------------------
def text_shape(pen, name): return pen.lower(name, o=pen.o * TEXT_SHAPE)

def ending(before, first, last, after, edge, up, way=1, back=0, room=0, ready=lambda pen, p: None):
    """A letter whose last stroke is one curve on each side, running from where it is level to an upright end.

    before, after: the points of Inter's that stay. first, last: where each side of the stroke runs level, in the order of the
    outline. edge: a point at the end in Inter. up: 1 if the stroke rises to its end, -1 if it falls. way: 1 to the right, -1 to the left.
    room: added to the width of the letter."""
    def draw(pen, name, shift=0):
        p = text_shape(pen, name); flags = [bool(f & 1) for f in pen.src.masters(name)[1].flags]; ready(pen, p); x = p[edge + shift, 0] + LONGER * way
        def side(i): turn = p[i + shift] - P(back * way * pen.by(.6, 1, 1.2), 0); run = x - turn[0]; return turn, P(turn[0] + run * .5, turn[1]), P(x, turn[1] + abs(run) * BEND * up)
        one, two = side(first), side(last); keep = lambda run: [(p[i + shift], flags[i + shift]) for i in run]
        out = keep(before) + [(one[0], True), (one[1], False), (one[2], True), (two[2], True), (two[1], False), (two[0], True)] + keep(after)
        ends = pen.src.masters(name)[1].endPts; mine = next(k for k, e in enumerate(ends) if first + shift <= e); whole = [contour(*c) for c in pen.split(name, p)]
        whole[mine] = contour(*zip(*out)); return whole, p[-3, 0] + room
    return draw

draw_t = ending(range(4, 9), 9, 16, range(17, 20), edge=13, up=1, back=14, room=LONGER)
draw_f = ending(range(4, 9), 9, 16, range(17, 21), edge=12, up=-1, back=14, room=LONGER)
draw_r = ending(range(0, 7), 7, 14, range(15, 20), edge=10, up=-1, back=26, room=LONGER + 14)
def level_y(pen, p):
    """The inside of the tail, as one even curve up to the stroke."""
    turn, join = p[3], p[6]; far = float(np.hypot(*(join - turn))); p[4] = turn + P(.32 * far, 0); p[5] = join - inter.unit(join - p[5]) * .27 * far
draw_y = ending(range(4, 24), 24, 3, (), edge=0, up=1, way=-1, back=-6, ready=level_y)
def round_j(pen, p):
    """Inter's j turns late and stops short, so it turns a little sooner here."""
    k = pen.by(.7, 1, 1.1)
    for i, dx in ((6, 44), (9, 36), (5, 14), (10, 12)): p[i, 0] += dx * k
draw_j = ending(range(0, 6), 6, 9, range(10, 13), edge=7, up=1, way=-1, ready=round_j)

def draw_a(pen, name):
    p = pen.lower(name); top, low = p[9].copy(), p[50].copy()
    for run, at, join in (((10, 11, 12, 13), top, p[13, 0]), ((49, 48, 47, 46, 45), low, p[45, 0])):
        for i in run: p[i, 1] += (at[1] + 26 * (p[i, 0] - at[0]) / (join - at[0]) - p[i, 1]) * LEVEL
    return pen.keep(name, p)

def draw_one(pen, name):
    """In tables, the plain 1 in the middle of its space, without Inter's foot."""
    p, wide = pen.upper("one"), pen.upper(name)[-3, 0]; p[:-4, 0] += (wide - p[:-4, 0].min() - p[:-4, 0].max()) / 2
    return [contour(*c) for c in pen.split("one", p)], wide

DRAW = {"t": draw_t, "f": draw_f, "r": draw_r, "y": draw_y, "uni0237": draw_j, "a": draw_a, "aogonek": draw_a, "one.tf": draw_one, "f.1": draw_f,
        "f.i": lambda pen, name: draw_f(pen, name, -4), "f.i.1": lambda pen, name: draw_f(pen, name, -4),
        **dict.fromkeys(("longs", "germandbls", "germandbls.1"), lambda pen, name: pen.keep(name, text_shape(pen, name)))}

# ---- Curves and dots -------------------------------------------------------------------------------------------------
def rounder(name, masters):
    """Redraw each quarter of a bowl, from where it runs level to where it runs upright, closer to an ellipse."""
    stem = name.split(".")[0]; much = ROUNDER if stem in BOWLS else ROUNDER / 2 if stem in BOWLS_FIGURES else 0
    if not much: return masters
    return [(list(cs), adv) for cs, (_, adv) in zip(zip(*(quarters(c, much) for c in zip(*(m[0] for m in masters)))), masters)]

def quarters(masters, much):
    def explicit(pts, flags):
        out, n = [], len(pts)
        for i in range(n):
            out.append((pts[i], flags[i]))
            if not flags[i] and not flags[(i + 1) % n]: out.append(((pts[i] + pts[(i + 1) % n]) / 2, True))
        return out
    ns = [explicit(*c) for c in masters]; first = ns[0]; N = len(first); flat = {}
    for i, (p, on) in enumerate(first):
        a, b = first[i - 1], first[(i + 1) % N]
        if not on or a[1] and b[1]: continue
        d = [inter.unit(v) for v in (p - a[0], b[0] - p) if np.hypot(*v) > 1]
        for axis in (0, 1):
            if all(abs(v[1 - axis]) < .03 for v in d): flat[i] = axis              # 0: runs level here, 1: upright
    marks, arcs = sorted(flat), {}
    for a, b in zip(marks, marks[1:] + [m + N for m in marks[:1]]):
        between = [first[j % N][1] for j in range(a + 1, b)]
        if flat[a] != flat[b % N] and min(np.abs(first[b % N][0] - first[a][0])) > 150 and len(between) >= 3 and between == [bool(j % 2) for j in range(len(between))]: arcs[a] = b - a
    if not arcs: return masters
    out = []
    for n in ns:
        i = start = next(iter(arcs)); c = []
        while i < start + N:
            j = i % N; c.append(n[j])
            if j not in arcs: i += 1; continue
            A, B, axis = n[j][0], n[(j + arcs[j]) % N][0], flat[j]; span = B - A; pts = [n[(j + k) % N][0] for k in range(arcs[j] + 1)]; t = np.linspace(0, 1, 24)[:, None]
            run = np.vstack([(1 - t) ** 2 * a + 2 * t * (1 - t) * b + t * t * c_ for a, b, c_ in zip(pts[::2], pts[1::2], pts[2::2])]); go, stay = np.abs((run - A) / span).T[::-1 if axis else 1]
            square = (8 * go[np.argmin(np.abs(go - (1 - stay)))] - 4) / 3; k = square + (.5523 - square) * much      # .5523 is an ellipse
            along = np.array([1 - axis, axis]) * span; across = span - along; c += [(q, False) for q in pieces(A, A + along * k, B - across * k, B)]; i += arcs[j]
        out.append(contour(*zip(*c)))
    return out

def pieces(a, b, c, d):
    """The control points of a run of quadratics that follow a cubic closely. The points between them are implied, so the run stays smooth."""
    out = []
    for i in range(PIECES):
        t, h = i / PIECES, 1 / PIECES; at = lambda t: (1 - t) ** 3 * a + 3 * t * (1 - t) ** 2 * b + 3 * t * t * (1 - t) * c + t ** 3 * d
        way = lambda t: 3 * ((1 - t) ** 2 * (b - a) + 2 * t * (1 - t) * (c - b) + t * t * (d - c))
        out.append((3 * (at(t) + way(t) * h / 3) - at(t) + 3 * (at(t + h) - way(t + h) * h / 3) - at(t + h)) / 4)
    out[0], out[-1] = a + inter.unit(b - a) * ((out[0] - a) @ inter.unit(b - a)), d + inter.unit(c - d) * ((out[-1] - d) @ inter.unit(c - d)); return out      # level and upright at the ends

def dots(font):
    """Enlarge the round dots, commas and quotes, and give them the room they take."""
    src = inter.Source(font); glyf = font["glyf"]; order = font.getGlyphOrder(); new, wider = {}, {}
    for n in order:
        if glyf[n].isComposite() or glyf[n].numberOfContours < 1 or n in ("registered", "placeofinterestsign"): continue
        ms, ctrl = src.masters(n); ends = [0, *(e + 1 for e in ctrl.endPts)]; out = [m.copy() for m in ms]; size = {"quoteleft": COMMAS, "quoteright": COMMAS}.get(n); hit = False
        for a, b in zip(ends, ends[1:]):
            q = ms[0][a:b]; w, h = np.ptp(q, 0); nxt = np.roll(q, -1, 0); solid = (q[:, 0] * nxt[:, 1] - nxt[:, 0] * q[:, 1]).sum() < 0
            if not size and not (solid and abs(w - h) < 15 and 200 < w < 290 and not all(f & 1 for f in ctrl.flags[a:b])): continue
            hit = True; low = abs(ms[0][a:b, 1].min() + 13) < 6
            for m in out:
                q = m[a:b]; lo, hi = q.min(0), q.max(0); q = (lo + hi) / 2 + (q - (lo + hi) / 2) * (size or DOTS)
                q[:, 1] += lo[1] - q[:, 1].min() if low and not size else hi[1] - q[:, 1].max() if "down" in n else 0; m[a:b] = q
        if hit: new[n] = out
        if hit and n in ("period", "quoteleft", "quoteright"):
            wider[n] = [float(np.ptp(m[:-4, 0]) - np.ptp(o[:-4, 0])) for m, o in zip(out, ms)]
            for m, d in zip(out, wider[n]): m[:-4, 0] += d / 2; m[-3, 0] += d
    while True:
        more = {}
        for n in order:
            if n in wider or not glyf[n].isComposite() or not {c.glyphName for c in glyf[n].components} & set(wider): continue
            parts = [c.glyphName for c in glyf[n].components]; out = [m.copy() for m in src.masters(n)[0]]; whole = all(c in wider for c in parts); more[n] = []
            for i, m in enumerate(out):
                if whole:                                # signs set side by side move along; signs above one another share the room
                    seen, room = [], 0
                    for j in sorted(range(len(parts)), key=lambda j: m[j, 0]):
                        x = src.masters(n)[0][i][j, 0]
                        if seen and x - seen[0] > 120: room += seen[1]; seen = []
                        seen = [seen[0], max(seen[1], wider[parts[j]][i])] if seen else [x, wider[parts[j]][i]]; m[j, 0] += room
                    m[-3, 0] += room + seen[1]; more[n].append(room + seen[1])
                else:                                    # part of a letter: stays where it was
                    for j, c in enumerate(parts): m[j, 0] -= wider[c][i] / 2 if c in wider else 0
                    more[n].append(0)
            new[n] = out
        if not more: break
        wider.update(more)
    for n in sorted(new, key=order.index):
        ms, g = new[n], glyf[n]
        if g.isComposite():
            for c, (x, y) in zip(g.components, np.round(ms[0])): c.x, c.y = int(x), int(y)
        else: g.coordinates = GlyphCoordinates([tuple(map(round, p)) for p in ms[0][:-4]])
    for n in sorted(new, key=lambda n: glyf[n].isComposite()):
        glyf[n].recalcBounds(glyf); inter.write_deltas(font, n, new[n], [], new[n][0][-3, 0], glyf[n].xMin)
    for n in order:                                      # letters built with a dot now start where that dot does
        if glyf[n].isComposite() and n not in new: glyf[n].recalcBounds(glyf); font["hmtx"][n] = (font["hmtx"][n][0], glyf[n].xMin)

# ---- Alternates -------------------------------------------------------------------------------------------------------
def alternates(font):
    """Trade each pair of forms everywhere but in the character set and the features: outlines, widths, kerning and accents."""
    pairs = {}; glyf, gvar, hmtx = font["glyf"], font["gvar"].variations, font["hmtx"].metrics
    for rec in font["GSUB"].table.FeatureList.FeatureRecord:
        if rec.FeatureTag in DEFAULTS:
            for i in rec.Feature.LookupListIndex:
                for st in font["GSUB"].table.LookupList.Lookup[i].SubTable: pairs.update(getattr(st, "ExtSubTable", st).mapping)
    assert len(set(pairs.values())) == len(pairs)
    for n in [*pairs, *pairs.values()]: glyf[n]                                    # make sure both are unpacked
    for a, b in pairs.items():
        for t in (glyf.glyphs, hmtx): t[a], t[b] = t[b], t[a]
        gvar[a], gvar[b] = gvar.get(b, []), gvar.get(a, [])
    swap = {**pairs, **{b: a for a, b in pairs.items()}}; new = lambda n: swap.get(n, n); rank = font.getReverseGlyphMap()
    for n in swap:
        for c in glyf[n].components if glyf[n].isComposite() else []: c.glyphName = new(c.glyphName)
    def reorder(cover, rows=None):
        names = [new(n) for n in cover.glyphs]; at = sorted(range(len(names)), key=lambda i: rank[names[i]]); cover.glyphs = [names[i] for i in at]
        if rows is not None: rows[:] = [rows[i] for i in at]
    for lk in font["GPOS"].table.LookupList.Lookup:
        for st in lk.SubTable:
            st = getattr(st, "ExtSubTable", st); kind = st.__class__.__name__
            if kind == "PairPos" and st.Format == 1:
                reorder(st.Coverage, st.PairSet)
                for ps in st.PairSet:
                    for v in ps.PairValueRecord: v.SecondGlyph = new(v.SecondGlyph)
                    ps.PairValueRecord.sort(key=lambda v: rank[v.SecondGlyph])
            elif kind == "PairPos":
                reorder(st.Coverage)
                for c in (st.ClassDef1, st.ClassDef2): c.classDefs = {new(n): k for n, k in c.classDefs.items()}
            elif kind == "MarkBasePos": reorder(st.BaseCoverage, st.BaseArray.BaseRecord)

# ---- Assembly --------------------------------------------------------------------------------------------------------
FEATURES = ["kern", "mark", "mkmk", "cpsp", "calt", "ccmp", "locl", "case", "tnum", "pnum", "zero", "frac", "numr", "dnom", "sups", "subs", "sinf", "ordn",
            "cv01", "cv02", "cv03", "cv04", "cv06", "cv07", "cv08", "cv09", "cv10", "cv11", "ss03"]

def build(path):
    font = TTFont(path, recalcTimestamp=False)
    for n in font.getGlyphOrder(): font["gvar"].variations.get(n)
    alternates(font)
    opt = subset.Options(); opt.layout_features = sorted(FEATURES); opt.name_IDs = ["*"]; opt.notdef_outline = True; opt.glyph_names = True; opt.drop_tables += ["DSIG"]
    s = subset.Subsetter(opt); s.populate(unicodes=[u for u in inter.UNICODES if u != 0x2132]); s.subset(font)
    src = inter.Source(font); low, cap, rigid = inter.classify(font); glyf = font["glyf"]; order = font.getGlyphOrder()
    pens = [Pen(src, o, w, low, cap, rigid) for o, w in M]; old = {n: [m[-3, 0] for m in src.masters(n)[0]] for n in order}; drawn = {}
    for n in order:
        if n not in FLAT and (glyf[n].isComposite() or glyf[n].numberOfContours == 0): continue
        draw = DRAW.get(n) or (lambda pen, n: pen.keep(n, pen.lower(n))) if n in low else DRAW.get(n) or (lambda pen, n: pen.keep(n, pen.upper(n))) if n in cap else DRAW.get(n)
        if draw: drawn[n] = [draw(pen, n) for pen in pens]

    # Accented letters follow the letter they are built on.
    parts = {n: [c.glyphName for c in glyf[n].components] for n in order if glyf[n].isComposite() and n not in drawn}
    new = {n: [d[1] for d in ds] for n, ds in drawn.items()}; advance = lambda n, i: new[n][i] if n in new else old[n][i]
    font.setGlyphOrder(order); middle = lambda n: (getattr(glyf[n], "xMin", 0) + getattr(glyf[n], "xMax", 0)) / 2; before = {n: middle(n) for n in drawn}
    for n, ds in drawn.items(): inter.write_outline(font, n, rounder(n, ds))
    below = ("327", "328", "ogonek", "323", "326", "part")
    while parts:
        for n in [n for n in parts if not any(c in parts for c in parts[n])]:
            names_ = parts.pop(n); base = names_[0]; full = []
            for i, m in enumerate(src.masters(n)[0]):
                q = m.copy(); grown = (advance(base, i) or 1) - (old[base][i] or 1)
                for j, c in list(enumerate(names_))[1:]:
                    if n in low or base in low:
                        if n in ("i", "j") or c == "uni0307" and base in ("dotlessi", "uni0237"): pass
                        elif c in low: q[j, 0] += grown                                                  # oe, ij: the second letter
                        elif q[j, 1] > -200 and not any(b in c for b in below) and base in drawn and src.masters(base)[0][i][:-4, 1].max() > 1300: q[j, 1] += ASC - 1490
                    if c not in low and n not in ("i", "j"): q[j, 0] += grown / 2 - (grown * .55 if base == "t" and "ogonek" not in c else 0)       # t grows on the right
                same = abs(old[n][i] - old[base][i]) < 3
                q[-3, 0] = (advance(base, i) or 1) if same else old[n][i] + sum(advance(c, i) - old[c][i] for c in names_ if c in low | cap or c in drawn)
                full.append(q); new.setdefault(n, []).append(q[-3, 0])
            for c, (x, y) in zip(glyf[n].components, np.round(full[0][:len(names_)])): c.x, c.y = int(x), int(y)
            glyf[n].recalcBounds(glyf); inter.write_deltas(font, n, full, [], full[0][-3, 0], glyf[n].xMin)
    for lk in font["GPOS"].table.LookupList.Lookup:
        for st in lk.SubTable:
            st = getattr(st, "ExtSubTable", st)
            for g, rec in zip(st.BaseCoverage.glyphs, st.BaseArray.BaseRecord) if st.__class__.__name__ == "MarkBasePos" else []:
                for an in rec.BaseAnchor:
                    if an and g in before: an.XCoordinate += round(middle(g) - before[g])
    model_names(font); crossbars(font); spacing(font); dots(font); finish(font, FAMILY); return font

def spacing(font):
    src = inter.Source(font); glyf = font["glyf"]; cm = font.getBestCmap()
    marks = {g for g, c in font["GDEF"].table.GlyphClassDef.classDefs.items() if c == 3}
    still = {g for g in font.getGlyphOrder() if g in marks or font["hmtx"][g][0] == 0} | {cm[u] for u in (0x5F, 0x2014, 0x2015) if u in cm}
    lead = lambda n: lead(glyf[n].components[0].glyphName) if glyf[n].isComposite() else {"ampersand": "&", "uni0237": "j"}.get(n.split(".")[0], n.split(".")[0])
    full = {n: [m.copy() for m in src.masters(n)[0]] for n in font.getGlyphOrder() if n not in still}; words = {cm[u] for u in (0x20, 0xA0)}
    for n, ms in full.items():
        for m, (o, w) in zip(ms, M):
            k = 1 - (1 - BLACK) * max(0, w); d = round(mix(LETTERS, o) * k * (LESS if lead(n) in DIAGONALS else 1) + (mix(WORDS, o) * k if n in words else 0)); m[-3, 0] += d
            if glyf[n].isComposite():
                for j, c in enumerate(glyf[n].components): m[j, 0] += d / 2 if c.glyphName in still else 0
            else: m[:-4, 0] += d / 2
    table = [n for n, ms in full.items() if ".tf" in n and all(abs(m[-3, 0] - z[-3, 0]) < 14 for m, z in zip(ms, full["zero.tf"]))]
    for n in table:                                      # figures for tables share one width exactly
        for m, (o, w) in zip(full[n], M): slot = round(mix(TABLES, o) + 24 * max(0, w)); off = slot - m[-3, 0]; m[-3, 0] = slot; m[:-4, 0] += off / 2
    for n, ms in full.items():
        g = glyf[n]
        if g.isComposite():
            for c, (x, y) in zip(g.components, np.round(ms[0])): c.x, c.y = int(x), int(y)
        elif len(ms[0]) > 4: g.coordinates = GlyphCoordinates([tuple(map(round, p)) for p in ms[0][:-4]])
    for n, ms in full.items():
        if len(ms[0]) > 4: glyf[n].recalcBounds(glyf)
        inter.write_deltas(font, n, ms, [], ms[0][-3, 0], getattr(glyf[n], "xMin", 0))
    for lk in font["GPOS"].table.LookupList.Lookup:
        for st in lk.SubTable:
            st = getattr(st, "ExtSubTable", st)
            for g, rec in zip(st.BaseCoverage.glyphs, st.BaseArray.BaseRecord) if st.__class__.__name__ == "MarkBasePos" else []:
                for an in rec.BaseAnchor:
                    if an and g not in still: an.XCoordinate += round(LETTERS[0] * (LESS if lead(g) in DIAGONALS else 1) / 2)

def model_names(font):
    """Keep hyphens and colons level and at their own width in names like gemma-3-27b: figures no longer count as capitals,
    and tabular figures leave the hyphen alone."""
    gs = font["GSUB"].table; LL = gs.LookupList.Lookup; digits = {g for g in font.getGlyphOrder() if g.split(".")[0] in inter.DIGITS}
    for fr in gs.FeatureList.FeatureRecord:
        for i in fr.Feature.LookupListIndex if fr.FeatureTag in ("calt", "tnum") else []:
            for st in LL[i].SubTable:
                st = getattr(st, "ExtSubTable", st)
                if fr.FeatureTag == "tnum" and hasattr(st, "mapping"): st.mapping = {k: v for k, v in st.mapping.items() if not k.startswith("hyphen")}
                if "Chain" not in st.__class__.__name__ or getattr(st, "Format", 0) != 3: continue
                around = [*st.BacktrackCoverage, *st.LookAheadCoverage]
                for c in around:
                    if "A" in c.glyphs: c.glyphs = [g for g in c.glyphs if g not in digits]
                if {"colon", "hyphen"} & set(st.InputCoverage[0].glyphs) and around and all(set(c.glyphs) <= digits for c in around): st.SubstLookupRecord, st.SubstCount = [], 0

def crossbars(font):
    """Open the kerning where strokes would otherwise meet."""
    for fr in font["GPOS"].table.FeatureList.FeatureRecord:
        if fr.FeatureTag != "kern": continue
        for i in fr.Feature.LookupListIndex:
            for st in font["GPOS"].table.LookupList.Lookup[i].SubTable:
                st = getattr(st, "ExtSubTable", st)
                if st.__class__.__name__ != "PairPos" or st.Format != 2: continue
                for (a, b), dx in CROSSBARS.items():
                    if a not in st.Coverage.glyphs or b not in st.ClassDef2.classDefs: continue
                    rec = st.Class1Record[st.ClassDef1.classDefs.get(a, 0)].Class2Record[st.ClassDef2.classDefs[b]]
                    if rec.Value1 and getattr(rec.Value1, "XAdvance", None) is not None and not getattr(rec, "opened", 0): rec.Value1.XAdvance += dx; rec.opened = 1
        return

def names(font, family, note, version):
    """Name an upright font. italic.py renames its own."""
    nm = font["name"]; ps = family.replace(" ", ""); c = nm.getDebugName(0).split(". ")[0]
    for i, v in {0: f"{c}. {note}", 1: family, 2: "Regular", 3: f"{ps}-Regular-{version}", 4: family, 5: f"Version {version}; based on Inter 4.1", 6: ps + "-Regular", 16: family, 17: "Regular", 25: ps}.items():
        nm.removeNames(nameID=i); nm.setName(v, i, 3, 1, 0x409)
    nm.removeNames(nameID=7)
    for rec in nm.names:                                 # the named weights
        t = rec.toUnicode(); old = next((o for o in ("InterVariable", "Ollama") if t.startswith(o)), None)
        if rec.nameID > 255 and old: rec.string = ps + "-" + (t[len(old):].strip("-") or "Regular")
    font["head"].fontRevision = float(version)

RENAMED = dict(cv03="Closed six", cv04="Closed nine", ss03="Slanted quotes & commas")      # what the traded features do here

def finish(font, family):
    names(font, family, "Modified by Ollama.", VERSION)
    for rec in font["GSUB"].table.FeatureList.FeatureRecord:
        about = rec.Feature.FeatureParams
        if rec.FeatureTag in RENAMED and about: font["name"].setName(RENAMED[rec.FeatureTag], getattr(about, "UINameID", None) or about.FeatUILabelNameID, 3, 1, 0x409)
    inter.close(font)
