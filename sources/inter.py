"""Reading and writing the masters of a variable font built like Inter.

Inter is drawn at six masters: Thin, Regular and Black, each for text (opsz 14) and for headlines (opsz 32). Ollama is drawn
at the same six, so the result is one variable font with the same two axes.
"""
import math, types, unicodedata
import numpy as np
from fontTools.ttLib import newTable
from fontTools.ttLib.tables.ttProgram import Program
from fontTools.ttLib.tables.TupleVariation import TupleVariation
from fontTools.ttLib.tables._g_l_y_f import Glyph, GlyphCoordinates
from fontTools.varLib.hvar import add_HVAR
from fontTools.varLib.iup import iup_delta
from fontTools.varLib.models import VariationModel, supportScalar

M = [(0, 0), (0, -1), (0, 1), (1, 0), (1, -1), (1, 1)]           # normalised (opsz, wght)
MODEL = VariationModel([{k: v for k, v in (("opsz", o), ("wght", w)) if v} for o, w in M], axisOrder=["wght", "opsz"])
SUPPORTS = [{k: (min(v[0], v[1]), v[1], max(v[2], v[1])) for k, v in s.items()} for s in MODEL.supports]
FLAT = dict(eogonek="e", Eogonek="E", aogonek="a", uogonek="u", Uogonek="U", uni01EB="o", uni01EA="O")   # letter and ogonek drawn as one

# ---- Reading -----------------------------------------------------------------------------------------------------------
class Source:
    """Inter, readable at any (opsz, wght), including a little past the ends."""
    def __init__(self, font):
        self.font, self.cache = font, {}

    def masters(self, name):
        if name in self.cache: return self.cache[name]
        glyf = self.font["glyf"]
        if name in FLAT and glyf[name].isComposite(): return self.flat(name)
        coords, ctrl = glyf._getCoordinatesAndControls(name, self.font["hmtx"].metrics)
        base = np.array(coords, float)
        full = []
        for v in self.font["gvar"].variations.get(name, []):
            d = v.coordinates
            if None in d: d = iup_delta(d, [tuple(p) for p in coords], list(ctrl.endPts))
            full.append((v.axes, np.array(d, float)))
        ms = []
        for o, w in M:
            a = base.copy()
            for axes, d in full:
                a += supportScalar({"opsz": o, "wght": w}, axes) * d
            ms.append(a)
        self.cache[name] = ms, ctrl
        return self.cache[name]

    def flat(self, name):
        """A letter and its ogonek as one set of points, so that they are scaled and cut together."""
        own = FLAT.pop(name); parts = [c.glyphName for c in self.font["glyf"][name].components]; off, _ = self.masters(name); del self.cache[name]; FLAT[name] = own
        got = [self.masters(n) for n in parts]; ends, flags, n = [], [], 0
        for _, c in got: ends += [e + n for e in c.endPts]; flags += list(c.flags); n += len(c.flags)
        ms = [np.vstack([g[0][i][:-4] + off[i][j] for j, g in enumerate(got)] + [off[i][-4:]]) for i in range(6)]
        self.cache[name] = ms, types.SimpleNamespace(endPts=ends, flags=flags); return self.cache[name]

    def at(self, name, o, w):
        ms, _ = self.masters(name)
        def row(i):  # i: index of this opsz's Regular master
            return ms[i] + (ms[i + 1] - ms[i]) * -w if w < 0 else ms[i] + (ms[i + 2] - ms[i]) * w
        return row(0) + (row(3) - row(0)) * o

    def stem(self, o, w):
        p = self.at("l", o, w); return p[:4, 0].max() - p[:4, 0].min()

    def bar(self, o, w):
        p = self.at("H", o, w); ys = sorted({round(y) for y in p[:-4, 1]}); return ys[2] - ys[1]

def solve(fn, target):
    """The weight at which fn is target. Strokes grow in a straight line from Thin (-1) to Regular (0), and in another from there to Black (1)."""
    regular = fn(0); side = 1 if target > regular else -1
    return side * (target - regular) / (fn(side) - regular)

# ---- Outlines ----------------------------------------------------------------------------------------------------------
P = lambda x, y: np.array([x, y], float)
def unit(v): return v / (math.hypot(*v) or 1)
def cross(a, b): return a[0] * b[1] - a[1] * b[0]

def contour(pts, flags):
    """One closed contour: its points, and whether each is on the curve."""
    return [np.array(p, float) for p in pts], [bool(f) for f in flags]

def flatten(masters):
    """masters: for each master, a list of contours. Returns the points of each master, and the flags and contour ends they share."""
    out, flags, ends = [[] for _ in masters], [], []
    for shapes in zip(*masters):
        assert all(s[1] == shapes[0][1] for s in shapes), "masters differ"
        start = len(flags)
        for pts, (ps, _) in zip(out, shapes): pts += ps
        flags += shapes[0][1]
        if all(np.allclose(p[-1], p[start], atol=.01) for p in out) and len(flags) - start > 2 and flags[-1]:
            for p in out: p.pop()
            flags.pop()
        ends.append(len(flags) - 1)
    return [np.array(p) for p in out], flags, ends

def smooth(pts, flags, ends):
    """Take slight corners out of curves that should run on. pts: one array per master."""
    s = 0
    for e in ends:
        N = e - s + 1
        for i in range(N):
            a, b, c = s + (i - 1) % N, s + i, s + (i + 1) % N
            if not flags[b] or flags[a] and flags[c]: continue
            turn = []
            for p in pts:
                u, v = p[b] - p[a], p[c] - p[b]
                turn.append(180 if min(math.hypot(*u), math.hypot(*v)) < 4 else abs(math.degrees(math.atan2(cross(u, v), u @ v))))
            if max(turn) > 12: continue
            for p in pts:
                if not flags[a] and not flags[c]: d = unit(p[c] - p[a]); p[b] = p[a] + d * ((p[b] - p[a]) @ d)
                elif flags[a]: p[c] = p[b] + unit(p[b] - p[a]) * math.hypot(*(p[c] - p[b]))
                else: p[a] = p[b] - unit(p[c] - p[b]) * math.hypot(*(p[b] - p[a]))
        s = e + 1
    return pts

# ---- Writing -----------------------------------------------------------------------------------------------------------
def write_outline(font, name, masters):
    """masters: [(contours, advance)] in M order."""
    pts, flags, ends = flatten([m[0] for m in masters]); pts = smooth(pts, flags, ends); advs = [m[1] for m in masters]
    full = [np.vstack([p, [[0, 0], [a, 0], [0, 0], [0, 0]]]) for p, a in zip(pts, advs)]
    g = Glyph(); g.numberOfContours = len(ends); g.endPtsOfContours = ends
    g.flags = bytearray(int(f) for f in flags); g.flags[0] |= 0x40      # contours overlap
    g.coordinates = GlyphCoordinates([tuple(map(round, p)) for p in pts[0]])
    g.program = Program(); g.program.fromBytecode(b"")
    font["glyf"].glyphs[name] = g; g.recalcBounds(font["glyf"])
    write_deltas(font, name, full, ends, advs[0], g.xMin)

def write_deltas(font, name, full, ends, adv, lsb):
    font["hmtx"][name] = (round(adv), lsb)
    full = [np.round(p) for p in full]
    deltas = MODEL.getDeltas(full); vs = []
    for d, sup in list(zip(deltas, SUPPORTS))[1:]:
        d = [tuple(int(round(v)) for v in q) for q in d]
        if any(v != (0, 0) for v in d): vs.append(TupleVariation(sup, d))
    font["gvar"].variations[name] = vs

def heights(font):
    """How far up and down the tallest letters reach at any master, since accents stand higher on heavy letters."""
    glyf, seen, out = font["glyf"], {}, []
    def box(n, at):
        if (n, at) in seen: return seen[n, at]
        coords, ctrl = glyf._getCoordinatesAndControls(n, font["hmtx"].metrics); y = np.array(coords, float)[:, 1]
        for v in font["gvar"].variations.get(n) or []:
            k = supportScalar(dict(at), v.axes)
            if k: d = v.coordinates; y = y + k * np.array(iup_delta(d, list(coords), list(ctrl.endPts)) if None in d else d, float)[:, 1]
        g = glyf[n]; parts = [(lo + s, hi + s) for c, s in zip(g.components, y) for lo, hi in [box(c.glyphName, at)]] if g.isComposite() else [(y[:-4].min(), y[:-4].max())] if len(y) > 4 else [(0, 0)]
        seen[n, at] = min(p[0] for p in parts), max(p[1] for p in parts); return seen[n, at]
    for s in SUPPORTS: out += [box(n, tuple((k, v[1]) for k, v in s.items())) for n in font.getGlyphOrder()]
    return math.ceil(max(b[1] for b in out)), math.ceil(-min(b[0] for b in out))

def close(font):
    """Recalculate what depends on the outlines, and turn smart dropout on for screens that still use it."""
    o = font["OS/2"]; o.usWinAscent, o.usWinDescent = heights(font); o.recalcAvgCharWidth(font)      # one height for every weight, or Windows cuts off the accents of the heavy ones
    o.achVendID = "    "                                 # Ollama has no registered vendor code, and Inter's is not ours to use
    prep = font["prep"] = newTable("prep"); prep.program = Program(); prep.program.fromBytecode(bytes([0xB8, 0x01, 0xFF, 0x85, 0xB0, 0x04, 0x8D]))
    for t in ("MVAR", "HVAR", "VVAR"):
        if t in font: del font[t]
    add_HVAR(font)

# ---- Which glyph is what -----------------------------------------------------------------------------------------------
SYMBOLS = "$€£¥¢₩₹₺₽₦₱₫₿%‰&?!¿¡#§¶\u2044"   # drawn to the height of the capitals and figures
DIGITS = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "uni01BB"}
UNICODES = [*range(0x20, 0x7F), *range(0xA0, 0x180), 0x192, *range(0x1CD, 0x1DD), *range(0x1E6, 0x1F0), *range(0x1F8, 0x21C), 0x237,
            *range(0x2B0, 0x2E0), *range(0x300, 0x338), *(u for u in range(0x370, 0x530) if not (0x483 <= u <= 0x489 or u in (0x376, 0x3FA, 0x52F))), *range(0x1E00, 0x2000), *range(0x2000, 0x2070), *range(0x2070, 0x20D0),
            *range(0x2100, 0x2190), *range(0x2190, 0x2300), *range(0x2300, 0x2400), *range(0x25A0, 0x2600), *range(0x2700, 0x27C0),
            0xFB01, 0xFB02, 0xFEFF, 0xFFFD,
            0x1A0, 0x1A1, 0x1AF, 0x1B0,                                                         # Vietnamese ơ and ư
            0x18F, 0x259,                                                                       # Azerbaijani ə
            0x181, 0x253, 0x18A, 0x257, 0x198, 0x199, 0x1B3, 0x1B4,                             # Hausa and Fula ɓ ɗ ƙ ƴ
            0x190, 0x25B, 0x186, 0x254, 0x189, 0x256, 0x191, 0x194, 0x263, 0x1B2, 0x28B,       # Twi, Ewe and Lingala ɛ ɔ ɖ ƒ ɣ ʋ
            0x19D, 0x272, 0x18E, 0x1DD, 0x196, 0x269, 0x1B1, 0x28A,                             # Bambara and Fula ɲ, Kanuri ǝ, Kabiye ɩ ʊ
            0x1B7, 0x292, 0x1E4, 0x1E5,                                                         # Skolt Sámi ʒ ǥ
            0x342, 0x358]                                                                       # accents typed on their own: Greek perispomeni, Taiwanese o͘

def singles(font, prefix):
    gs = font["GSUB"].table
    for fr in gs.FeatureList.FeatureRecord:
        if fr.FeatureTag.startswith(prefix):
            for li in fr.Feature.LookupListIndex:
                for st in gs.LookupList.Lookup[li].SubTable:
                    st = getattr(st, "ExtSubTable", st)
                    if hasattr(st, "mapping"): yield st.mapping

def classify(font):
    """Which outlines are lowercase, which are as tall as the capitals, and which lowercase letters are drawn in one piece with an accent."""
    low, cap = set(), set()
    alts = {a: b for st in singles(font, "cv") for a, b in st.items()}
    for u, g in font.getBestCmap().items():
        cat = unicodedata.category(chr(u))
        side = low if cat == "Ll" and u not in (0x2113, 0x212F) else cap if cat in ("Lu", "Lt") or 0x30 <= u <= 0x39 or chr(u) in SYMBOLS else None
        if side is None: continue
        side.add(g); n = alts.get(g); side.add(n) if n else None
    for side in (low, cap):                              # the parts that Greek and Cyrillic letters are built from, such as the small capitals in н and м
        more = [g for g in side if (u := unicodedata.name(next((chr(u) for u, n in font.getBestCmap().items() if n == g), " "), "")).startswith(("GREEK", "CYRILLIC"))]
        while more:
            g = more.pop()
            if font["glyf"][g].isComposite(): c = font["glyf"][g].components[0].glyphName; side.add(c) if c not in low | cap else None; more.append(c)
    for g in font.getGlyphOrder():
        stem, _, suf = g.partition(".")
        if suf in ("tf", "ss01", "tf.ss01", "1.tf", "1") and stem in cap: cap.add(g)
        if suf in ("1", "ss02", "double", "cn", "i", "i.1") and stem in low: low.add(g)
    low |= {"dotlessi", "uni0237", "f.i", "f.i.1", "fi", "fl"} & set(font.getGlyphOrder())
    rigid = {g for u, g in font.getBestCmap().items() if g in low and unicodedata.decomposition(chr(u)) and not font["glyf"][g].isComposite()}
    return low, cap, rigid
