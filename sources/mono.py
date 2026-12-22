"""Ollama Mono: the letters of Ollama on a fixed grid.

What carries over, and what changes to fit the grid:

  1. The weight, heights and curved ends are Ollama's.
  2. Round letters keep about the width they have in small text, and n, h, u, v, x and z are 5% wider, which fills the cell and holds words
     together. Most capitals narrow, by up to 20%, and m and w by 15 to 25%. A letter at another width takes its horizontal drawing from
     another weight, so its strokes come out as thick as before. m, w, M and W are drawn a little lighter, or they would clog.
  3. f, t and r are half as wide again: their curves reach further and their crossbars are longer.
  4. i, j, l, r, I and 1 get flat serifs, which fill the cell and tell them apart.
  5. Code signs are drawn for code: hyphen, equals, plus, less, greater and asterisk share one height, dots are larger, and brackets
     centre on the capitals. Zero has a slash.
  6. Boxes, blocks and braille, which terminals draw with, are made in grid.py. Prompts, heavy ticks and checkboxes are drawn here.
  7. Quotes and commas are slanted, and stay lighter than round ones among code. ss03 makes them round, as in Ollama.
  8. Greek and Cyrillic follow the Latin. Letters that look the same are the same, such as А and A, and each of the others takes its width
     from the Latin letter it is most like.
"""
import contextlib, unicodedata
import numpy as np
from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from fontTools.varLib.iup import iup_delta
from fontTools.varLib.models import VariationModel, supportScalar
import grid, inter, italic, ollama
W3 = [0, -1, 1]                                          # Regular, Thin, Black
FAMILY, VERSION = "Ollama Mono", "1.920"

@contextlib.contextmanager
def one_axis():
    """The other fonts have two axes, size and weight. This one has only weight, so it is written with three masters."""
    old = inter.M, inter.MODEL, inter.SUPPORTS
    inter.M, inter.MODEL, inter.SUPPORTS = W3, VariationModel([{}, {"wght": -1}, {"wght": 1}], axisOrder=["wght"]), [{}, {"wght": (-1, -1, 0)}, {"wght": (0, 1, 1)}]
    try: yield
    finally: inter.M, inter.MODEL, inter.SUPPORTS = old
CELL = 1266                                              # .618em
EM, MID = 2048, 660                                      # the height that hyphen, equals, plus, less, greater and asterisk share

# ---- Reading Ollama -------------------------------------------------------------------------------------------------
class Source:
    def __init__(self, font): self.font, self.cache = font, {}
    def masters(self, n):
        if n not in self.cache:
            c, ctrl = self.font["glyf"]._getCoordinatesAndControls(n, self.font["hmtx"].metrics); base = np.array(c, float); ms = [base.copy() for _ in W3]
            for v in self.font["gvar"].variations.get(n, []):
                d = np.array(iup_delta(v.coordinates, [tuple(p) for p in c], list(ctrl.endPts)) if None in v.coordinates else v.coordinates, float)
                for m, w in zip(ms, W3): m += supportScalar({"wght": w}, v.axes) * d
            g = self.font["glyf"][n]; self.cache[n] = [m - [m[-4, 0], 0] for m in ms] if not g.isComposite() else ms, ctrl
        return self.cache[n]
    def at(self, n, w): ms, _ = self.masters(n); return ms[0] + ((ms[1] - ms[0]) * -w if w < 0 else (ms[2] - ms[0]) * w)
    def flat(self, n, w):
        """The points of a glyph with its parts put together, without the four that hold its width."""
        g = self.font["glyf"][n]
        if not g.isComposite(): return self.at(n, w)[:-4]
        return np.vstack([self.flat(c.glyphName, w) + o for c, o in zip(g.components, self.at(n, w))])
    def shape(self, n):
        g = self.font["glyf"][n]
        if not g.isComposite(): return [f & 1 for f in g.flags], list(g.endPtsOfContours)
        F, E = [], []
        for c in g.components: f, e = self.shape(c.glyphName); E += [x + len(F) for x in e]; F += f
        return F, E
    def stem(self, w): return np.ptp(self.at("l", w)[:-4, 0])
    def bar(self, w): ys = sorted({round(y, 1) for y in self.at("H", w)[:-4, 1]}); return ys[2] - ys[1]

def solve(fn, target, lo, hi):
    """Where fn, which falls as it goes, reaches target."""
    for _ in range(50):
        m = (lo + hi) / 2
        if fn(m) > target: lo = m
        else: hi = m
    return (lo + hi) / 2

mix = lambda v, w: v[0] + (v[1] - v[0]) * max(0, w) if isinstance(v, tuple) else v
class Pen:
    diagonal = ()
    def __init__(self, src, w):
        self.src, self.w, self.stem, self.bar = src, w, src.stem(w), src.bar(w); self.xh = src.at("x", w)[:-4, 1].max(); self.cap = src.at("H", w)[:-4, 1].max(); self.s = self.stem * mix((1, .88), w)      # Black a little lighter than Ollama's, or the letters that must fit three or four strokes in the cell fall too far behind
    def fit(self, n, width, share=.5, stroke=1.0, height=None, heavy=1.0):
        """Ollama's glyph at another width. Its strokes keep their thickness, times stroke."""
        src, w = self.src, self.w; ink = lambda q: np.ptp(src.flat(n, q)[:, 0]); S = self.s * mix(stroke, w)
        q = solve(lambda q: ink(q) / src.stem(q), width / S, -1.3, 1.6); x = src.flat(n, q)[:, 0] * width / ink(q)
        p = np.c_[x, src.flat(n, q if n in DIAGONAL or n in self.diagonal else w)[:, 1]]      # diagonals come from one weight, or they would bend
        if height:                                       # (times, centre): taller or shorter, with the same care for level strokes
            times, centre = height; r = solve(lambda r: 1 / src.bar(r), times / (self.bar * mix(heavy, w)), -1.3, 1.6); y = src.flat(n, r)[:, 1]; mid = (y.min() + y.max()) / 2
            p[:, 1] = (y - mid) * times + (centre if centre is not None else mid)
        return place(p, share)
    def move(self, n, share=.5, size=1.0, up=0):
        p = self.src.flat(n, self.w).copy(); b = p[:, 1].min() if size != 1 else 0; return place(np.c_[p[:, 0] * size, (p[:, 1] - b) * size + b + up], share)
DIAGONAL = set("NKXVWYkvwx")
def place(p, share):
    lo, hi = p[:, 0].min(), p[:, 0].max(); return p + [(CELL - (hi - lo)) * share - lo, 0]

# ---- Letters and figures: width against Ollama's at Regular and Black, and how much of the space left over goes on the left ------
LOW, HIGH = (1.045, 1.0155), .995                        # on top of these: the lowercase at Regular and Black, and capitals and figures. Raise them if Ollama narrows, or letters stand too far apart in their cells
def wider(base, w): return mix(LOW, w) if len(base) == 1 and base.islower() else HIGH
TABLE = dict(a=(.97, .97, .43), b=(.95, .94, .56), c=(.95, .96, .505), d=(.95, .94, .44), e=(.95, .94, .52), g=(.95, .95, .415), h=(1.01, .98, .5), k=(.99, .97, .68),
    m=(.71, .69, .5), n=(1.01, .98, .5), o=(.95, .94, .5), p=(.95, .94, .56), q=(.95, .94, .44), s=(.99, .96, .5), u=(1.01, .98, .5), v=(1.01, .98, .5), w=(.80, .735, .5),
    x=(1.02, .99, .5), y=(1.01, .98, .495), z=(1.02, 1.0, .5), A=(.90, .88, .5), B=(.92, .90, .62), C=(.85, .85, .56), D=(.87, .86, .64), E=(.95, .95, .55), F=(.97, .97, .61),
    G=(.81, .82, .53), H=(.83, .81, .5), J=(1.03, 1.0, .41), K=(.93, .91, .8), L=(.98, .96, .65), N=(.83, .82, .5), O=(.80, .80, .5), P=(.94, .93, .61), Q=(.80, .80, .5),
    R=(.92, .91, .63), S=(.93, .93, .52), T=(.94, .94, .5), U=(.89, .88, .5), V=(.90, .89, .5), X=(.93, .91, .5), Y=(.95, .92, .5), Z=(.93, .92, .5),
    zero=(.95, .95, .5), two=(.98, .98, .5), three=(.98, .96, .5), four=(.96, .92, .6), five=(.98, .98, .49), six=(.98, .97, .52), seven=(1.01, 1.0, .52), eight=(.97, .96, .52), nine=(.98, .97, .48))
STROKE = dict(m=(.90, .845), w=(.86, .76), M=(.93, .89), W=(.84, .70), N=(.95, .95))
MOST = 598 / 618                                         # no letter is wider than this much of the cell
def letter(pen, n, base):
    a, b, share = TABLE[base]; natural = np.ptp(pen.src.flat(base, pen.w)[:, 0]); w = min(natural * mix((a, b), pen.w) * wider(base, pen.w), CELL * MOST)
    if base != n: w *= np.ptp(pen.src.flat(n, pen.w)[:, 0]) / natural
    p = pen.fit(n, min(w, CELL * MOST), share, STROKE.get(base, 1.0))
    if n in LOWER: points, times = LOWER[n]; p[points, 1] *= times     # the middle of w and W stops short, which lets light in
    return p
def width(pen, like):
    """How wide a Latin letter comes out here."""
    a, b, _ = TABLE[like]; return min(np.ptp(pen.src.flat(like, pen.w)[:, 0]) * mix((a, b), pen.w) * wider(like, pen.w), CELL * MOST)

# Greek and Cyrillic: the Latin letter each takes its width from, times that width, then as above: the share of space on the left and the strokes.
KIN = {
    "Γ": ("E", .98, .64), "Δ": ("A", 1, .5), "Θ": ("O", 1, .5), "Λ": ("A", 1, .5), "Ξ": ("Z", 1, .5), "Π": ("H", 1, .5), "Σ": ("Z", 1.03, .52), "Φ": ("O", 1.13, .5, .95, .84), "Ψ": ("O", 1.12, .5, .95, .84), "Ω": ("O", 1.04, .5), "ϒ": ("Y", .95, .5),
    "α": ("o", 1.13, .55), "β": ("b", 1, .56), "γ": ("v", 1, .5), "δ": ("o", .98, .5), "ε": ("s", 1, .5), "ζ": ("s", .97, .5), "η": ("n", 1, .5), "θ": ("o", .95, .5), "κ": ("n", 1.02, .62), "λ": ("v", 1.05, .5), "ν": ("v", 1, .5), "ξ": ("s", 1, .5),
    "π": ("o", 1.12, .5), "ρ": ("p", 1, .56), "ς": ("c", 1, .5), "σ": ("o", 1.10, .42), "τ": ("o", 1, .5), "φ": ("o", 1.22, .5, .93, .82), "χ": ("v", 1, .5), "ψ": ("o", 1.20, .5, .93, .82), "ω": ("o", 1.25, .5, .92, .80),
    "ϐ": ("o", .98, .5), "ϑ": ("o", 1.06, .5), "ϕ": ("o", 1.20, .5, .93, .82), "ϖ": ("o", 1.26, .5, .90, .78), "ϰ": ("o", 1.16, .5), "ϱ": ("o", .98, .5), "ϵ": ("s", .95, .5), "ϴ": ("O", 1, .5),
    "Б": ("B", .99, .58), "Г": ("E", .98, .64), "Ґ": ("E", .98, .64), "Д": ("A", 1.02, .5, .97, .90), "Ж": ("O", 1.17, .5, .86, .70), "И": ("H", 1, .5, .97, .92), "К": ("K", 1, .8), "Л": ("H", 1.06, .42), "П": ("H", 1, .5), "У": ("A", .95, .5), "Ф": ("O", 1.13, .5, .95, .84),
    "Ц": ("H", 1.09, .6), "Ч": ("H", .96, .42), "Ш": ("H", 1.13, .5, .90, .76), "Щ": ("H", 1.21, .66, .88, .72), "Ъ": ("H", 1.18, .5, .96, .90), "Ы": ("H", 1.18, .5, .92, .80), "Ь": ("B", .99, .62), "Э": ("C", 1, .44), "Є": ("C", 1, .56), "Ю": ("H", 1.25, .5, .86, .72), "Я": ("R", 1, .38),
    "Ђ": ("H", 1.21, .5, .93, .84), "Љ": ("H", 1.27, .5, .82, .66), "Њ": ("H", 1.27, .5, .82, .66), "Ћ": ("H", 1.21, .5, .93, .84), "Џ": ("H", 1, .5),
    "б": ("o", 1, .5), "в": ("n", .97, .58), "г": ("n", .84, .62), "ґ": ("n", .84, .62), "д": ("n", 1.17, .5, .97, .90), "ж": ("o", 1.25, .5, .86, .72), "з": ("s", .98, .48), "и": ("n", 1, .5), "к": ("n", 1.03, .64), "л": ("n", 1.06, .42), "м": ("n", 1.16, .5, .92, .82), "н": ("n", 1, .5), "п": ("n", 1, .5), "т": ("n", 1.06, .5), "ф": ("o", 1.22, .5, .93, .80),
    "ц": ("n", 1.10, .62), "ч": ("n", .98, .42), "ш": ("n", 1.21, .5, .90, .76), "щ": ("n", 1.30, .66, .88, .72), "ъ": ("n", 1.22, .5, .95, .88), "ы": ("n", 1.27, .5, .92, .80), "ь": ("n", 1, .6), "э": ("c", 1, .46), "є": ("c", 1, .54), "ю": ("n", 1.35, .5, .86, .72), "я": ("n", 1.02, .40),
    "ђ": ("n", 1.12, .5), "љ": ("n", 1.35, .5, .80, .64), "њ": ("n", 1.35, .5, .80, .64), "џ": ("n", 1, .5)}
SLOPED = "ΛϒγκλνχИЖКУижк"                               # their diagonals come from one weight, as in DIAGONAL
def alike(pen, n, like, times, share, regular=1.0, black=1.0):
    p = pen.fit(n, min(width(pen, like) * times, CELL * MOST), share, (regular, black))
    if n in ("uni0490", "uni0491"): p[:4, 0] += p[4, 0] - p[2, 0]      # the tick of Ґ ends where its bar does
    return p
def like_its_kin(pen, n, like):
    """The rest of Cyrillic narrows as much as the Latin letter that Ollama draws it like."""
    ink = np.ptp(pen.src.flat(n, pen.w)[:, 0]) * width(pen, like) / np.ptp(pen.src.flat(like, pen.w)[:, 0]); w = min(ink, CELL * MOST); return pen.fit(n, w, .5, (w / ink) ** .5)
TUCK = {"A": (.32, .16), "O": (.10, .07), "uni03A9": (.10, .07)}      # how far the accent of Ά, Ό and Ώ may reach over the letter, as a share of the letter's width
def beside(pen, n, base):
    """A Greek capital with its accent on the left, where the letter makes room for it."""
    both = pen.src.flat(n, pen.w); k = len(pen.src.flat(base, pen.w)); mark = both[k:]; edge, gap = 26, by(pen.w, .030, .026, .016); tuck = mix(TUCK.get(base, 0), pen.w); room = (CELL - 2 * edge - np.ptp(mark[:, 0]) - gap) / (1 - tuck)
    if base == "I": p, *shape = draw_I(pen, room)
    else: like = "O" if base == "uni03A9" else base; w = min(width(pen, like), room); p, shape = pen.fit(base, w, 0, (w / width(pen, like)) ** .4), pen.src.shape(base)
    wide = np.ptp(p[:, 0]); spare = (room - wide) * (1 - tuck) / 2; p[:, 0] += CELL - edge - spare - p[:, 0].max(); mark = mark + [edge + spare - mark[:, 0].min(), 0]
    f, e_ = pen.src.shape(n); return join((p, *shape), (mark, f[k:], [x - k for x in e_ if x >= k]))
LOWER = {"W": ([*range(9, 19), *range(29, 37)], .84), "w": ([*range(8, 16), *range(25, 35)], .88)}

# ---- Letters drawn for the grid ---------------------------------------------------------------------------------------
e = lambda v: v * EM
def poly(*pts): return np.array(pts, float), [1] * len(pts), [len(pts) - 1]
def join(*parts):
    P, F, E = [], [], []
    for p, f, en in parts: E += [x + len(F) for x in en]; F += list(f); P.append(p)
    return np.vstack(P), F, E
def rect(l, b, r, t): return poly((l, b), (l, t), (r, t), (r, b))
def by(w, thin, regular, black): return e(regular + (black - regular) * w if w >= 0 else regular + (regular - thin) * w)

def slab(pen, top):
    """i and l: a stem on a wide foot, with a flag to the left."""
    w = pen.w; t = pen.bar * .88; c = by(w, .3245, .3245, .3155); l, r = c - pen.s / 2, c + pen.s / 2; L, R, F = by(w, .110, .101, .066), by(w, .530, .540, .552), by(w, .118, .105, .081)
    return poly((L, 0), (L, t), (l, t), (l, top - t), (F, top - t), (F, top), (r, top), (r, t), (R, t), (R, 0))
def draw_i(pen): return slab(pen, pen.xh)
def draw_l(pen): return slab(pen, pen.src.at("l", pen.w)[:-4, 1].max())
def draw_I(pen, room=CELL):
    w, t, c = pen.w, pen.bar * .95, CELL / 2; s = pen.s * 1.04 / 2; h = min(by(w, .178, .186, .236), room / 2); H = pen.cap
    return poly((c - h, 0), (c - h, t), (c - s, t), (c - s, H - t), (c - h, H - t), (c - h, H), (c + h, H), (c + h, H - t), (c + s, H - t), (c + s, t), (c + h, t), (c + h, 0))
def draw_one(pen):
    w, t = pen.w, pen.bar * .95; p = pen.src.at("one", w)[:-4]; c = by(w, .336, .3345, .334); s = pen.s * 1.02 / 2; l, r = c - s, c + s; L, R = by(w, .098, .084, .071), by(w, .566, .575, .588); d = l - p[2, 0]
    return poly((r, p[0, 1]), (r, t), (R, t), (R, 0), (L, 0), (L, t), (l, t), (l, p[3, 1]), (p[4, 0] + d, p[4, 1]), (p[5, 0] + d, p[5, 1]), (p[6, 0] + d, p[6, 1]), (p[7, 0] + d, p[7, 1]))

def reach(p, outer, inner, o, i, o2, i2, end, end2):
    """Carry a curved end further. Each side of the stroke is stretched from its own side of the stem, so both curves stay even."""
    for side, a, b in ((outer, o, o2), (inner, i, i2)):
        for k in side: p[k, 0] = b + (p[k, 0] - a) * (end2 - b) / (end - a)
def draw_f(pen):
    w = pen.w; p = pen.src.at("f", w)[:-4].copy(); l, r, E = p[4, 0], p[18, 0], p[11, 0]; l2 = by(w, .238, .231, .202); r2, E2 = l2 + pen.s, by(w, .525, .537, .577)
    reach(p, range(5, 11), range(13, 18), l, r, l2, r2, E, E2); p[4, 0], p[18, 0] = l2, r2; p[11:13, 0] = E2; p[[0, 1], 0] = by(w, .520, .530, .572); p[[2, 3], 0] = by(w, .095, .087, .060)
    return p, *pen.src.shape("f")
def draw_t(pen):
    w = pen.w; p = pen.src.at("t", w)[:-4].copy(); l, r, E = p[4, 0], p[5, 0], p[11, 0]; l2 = by(w, .224, .217, .180); r2, E2 = l2 + pen.s, by(w, .505, .516, .541)
    reach(p, range(13, 18), range(6, 11), l, r, l2, r2, E, E2); p[4, 0], p[5, 0] = l2, r2; p[11:13, 0] = E2; p[[0, 1], 0] = by(w, .500, .510, .533); p[[2, 3], 0] = by(w, .085, .076, .042)
    return p, *pen.src.shape("t")
def draw_r(pen):
    w, t = pen.w, pen.bar * .88; p = pen.src.at("r", w)[:-4].copy(); l, r, E = p[0, 0], p[17, 0], p[9, 0]; l2 = by(w, .215, .205, .140); r2, E2 = l2 + pen.s, by(w, .545, .553, .585); notch = p[2, 0] - r
    reach(p, range(4, 9), range(11, 17), r, r, r2, r2, E, E2); p[[0, 1], 0] = l2; p[17, 0] = r2; p[[2, 3], 0] = r2 + notch; p[9:11, 0] = E2
    return join((p, *pen.src.shape("r")), rect(by(w, .105, .095, .044), 0, by(w, .435, .445, .455), t), rect(by(w, .100, .090, .036), pen.xh - t, l2 + pen.s * .5, pen.xh))
def draw_iota(pen):
    """A stem with a curved foot, carried as far as the foot of t."""
    w = pen.w; p = pen.src.at("iota", w)[:-4].copy(); l, r, E = p[0, 0], p[2, 0], p[8, 0]; l2 = by(w, .255, .248, .205); r2, E2 = l2 + pen.s, by(w, .490, .500, .525)
    reach(p, [10, 11, 12, 13], range(4, 8), l, r, l2, r2, E, E2); p[[0, 1], 0], p[[2, 3], 0] = l2, r2; p[8:10, 0] = E2
    return p, *pen.src.shape("iota")
def draw_j(pen):
    w, t = pen.w, pen.bar * .88; n = "uni0237"; p = pen.src.at(n, w)[:-4].copy(); l, r, E = p[0, 0], p[1, 0], p[8, 0]; l2 = by(w, .355, .345, .287); r2, E2 = l2 + pen.s, by(w, .135, .125, .085)
    reach(p, range(2, 8), range(10, 15), r, l, r2, l2, E, E2); p[0, 0], p[1, 0] = l2, r2; p[8:10, 0] = E2
    return join((p, *pen.src.shape(n)), rect(by(w, .118, .105, .081), pen.xh - t, l2 + pen.s * .5, pen.xh))
def draw_M(pen):
    """Two stems, and a point that stops above the line."""
    w, H = pen.w, pen.cap; s = pen.s * 1.04 * mix(STROKE["M"], w); x = by(w, .056, .049, .040); a, hd = s * 1.10, s * 1.14; c, v, V = CELL / 2, s * .42, H * .30; m = (H - V) / (c - v - x - a + hd); Y = H - m * (s - a + hd)
    q = [(x, 0), (x, H), (x + a, H), (c, H - m * (c - x - a)), (CELL - x - a, H), (CELL - x, H), (CELL - x, 0), (CELL - x - s, 0), (CELL - x - s, Y), (c + v, V), (c - v, V), (x + s, Y), (x + s, 0)]
    return poly(*q)
def draw_ldot(pen):
    d = pen.src.flat("period", pen.w); d = d - (d.min(0) + d.max(0)) / 2
    return join(draw_l(pen), (d + [by(pen.w, .480, .490, .548), pen.xh * .55], *pen.src.shape("period")))
DRAWN = {"ldot": draw_ldot, "dotlessi": draw_i, "uni0237": draw_j, "l": draw_l, "I": draw_I, "one": draw_one, "f": draw_f, "t": draw_t, "r": draw_r, "M": draw_M, "iota": draw_iota}

# ---- Signs ------------------------------------------------------------------------------------------------------------------
def signs(pen):
    w = pen.w; f, m = pen.fit, pen.move; W = lambda a, b=None: e(mix((a, a if b is None else b), w)); wide = W(.500, .530)
    def level(n, width, **k): p = f(n, width, **k); p[:, 1] += MID - (p[:, 1].min() + p[:, 1].max()) / 2; return p
    def lift(p, up): p[:, 1] += up; return p
    dot = mix((1.22, 1.08), w); out = {n: level(n, wide) for n in ("equal", "plus", "minus", "plusminus", "divide", "asciitilde", "approxequal", "notequal")}
    out["hyphen"] = level("hyphen", W(.430, .450))       # shorter than the minus, for model names
    out.update({n: level(n, W(.440, .480)) for n in ("less", "greater", "lessequal", "greaterequal", "multiply")})
    for n in ("period", "comma", "comma.ss03"): out[n] = m(n, size=dot)
    high = out["period"].copy(); high[:, 1] += pen.xh + 24 - high[:, 1].max(); out["colon"] = np.vstack([out["period"], high]); out["semicolon"], out["semicolon.ss03"] = np.vstack([out["comma"], high]), np.vstack([out["comma.ss03"], high])
    middle = out["period"].copy(); middle[:, 1] += MID - (middle[:, 1].min() + middle[:, 1].max()) / 2; out["periodcentered"] = middle
    out["asterisk"] = level("asterisk", W(.490, .530), height=(1.24, None)); out["underscore"] = lift(f("underscore", W(.560)), -e(.070))
    out["bar"] = np.c_[m("bar")[:, 0], np.interp(m("bar")[:, 1], [m("bar")[:, 1].min(), m("bar")[:, 1].max()], [e(-.205), e(.80)])]
    for n in ("slash", "backslash"): out[n] = lift(f(n, W(.420, .470)), e(.022))
    for n, x, s in (("parenleft", .235, .56), ("parenright", .235, .44), ("bracketleft", .250, .56), ("bracketright", .250, .44), ("braceleft", .355, .48), ("braceright", .355, .52)): out[n] = lift(f(n, W(x, x * 1.18), s), e(.030))
    for n, a, b, s in (("numbersign", .560, .590, .95), ("dollar", .495, .540, 1), ("ampersand", .545, .590, .95), ("Euro", .520, .560, 1), ("sterling", .490, .530, 1), ("yen", .520, .590, 1), ("question", .415, .470, 1),
        ("asciicircum", .400, .440, 1), ("section", .430, .470, 1), ("paragraph", .500, .540, .95), ("cent", .460, .510, 1)): out[n] = f(n, W(a, b), stroke=(s, s * .9))
    out["percent"], out["at"] = f("percent", W(.598), stroke=(.88, .92)), f("at", W(.590, .598), stroke=(.95, .92))      # drawn small to fit, so their strokes gain
    out["endash"] = level("endash", W(.540)); out["emdash"] = level("emdash", float(CELL))
    for n in ("bullet", "openbullet"): b = m(n, size=1.06); b[:, 1] += MID - (b[:, 1].min() + b[:, 1].max()) / 2; out[n] = b
    for n, t in EVEN.items():                            # arrows, keys and shapes shrink evenly
        if n not in pen.src.font["glyf"].glyphs: continue
        t = min(t, CELL * .95 / np.ptp(pen.src.flat(n, w)[:, 0])); q = f(n, np.ptp(pen.src.flat(n, w)[:, 0]) * t, stroke=t ** .4, heavy=t ** .4, height=(t, None)); q[:, 1] += (MID if n in LEVEL else 745) - (q[:, 1].min() + q[:, 1].max()) / 2; out[n] = q
    r = out["period"]; r = r - r.mean(0); r = r * min(.72, e(.155) / np.ptp(r[:, 0])); r[:, 1] -= r[:, 1].min() + 13; r[:, 0] -= (r[:, 0].min() + r[:, 0].max()) / 2
    out["ellipsis"] = np.vstack([r + [CELL * (k + .5) / 3, 0] for k in range(3)])
    quote = pen.src.flat("commaaccentright.cn", w); quote = quote - [quote[:, 0].min(), 0]; room = np.ptp(quote[:, 0]); d = f("d", CELL - 70 - room - by(w, 50, 46, 24) / EM, 0); out["dcaron"] = np.vstack([d + [30, 0], quote + [CELL - 30 - room, 0]])
    return {n: p for n, p in out.items() if p is not None}

ARROWS = ("arrowleft", "arrowright", "arrowup", "arrowdown", "arrowboth", "arrowupdn", "uni2196", "uni2197", "uni2198", "uni2199", "carriagereturn", "arrowdblleft", "arrowdblright")
EVEN = {**dict.fromkeys(ARROWS, .79), "arrowboth": .62, "arrowdblboth": .62, "arrowupdn": .70, "circleplus": .62, "copyright": .78, "registered": .92, "placeofinterestsign": .74, "uni2325": .80, "uni21E7": .80, "uni2303": .80, "filledbox": .74, "uni25A1": .74, "circlewhite": .74, "circleblack": .74, "dngb_check": .80, "dngb_ballotx": .80, "infinity": .68,
        **dict.fromkeys(("diamondblack", "diamondwhite", "triagup", "triagdn", "triagrt", "uni25C0", "uni21B3", "uni21A9", "uni21AA", "uni21E4", "uni21E5", "uni23CE", "uni232B", "uni2326", "uni238B"), .80), "triagrt": .62, "uni25C0": .62}
LEVEL = {"arrowleft", "arrowright", "arrowboth", "arrowdblleft", "arrowdblright", "arrowdblboth", "infinity", "circleplus"}
def characters(cover):
    """Every Latin letter and accent in Ollama, today's Greek and Cyrillic, its punctuation and currency, and the signs that code and terminals use."""
    signs = [*range(0x20, 0x7F), *range(0xA0, 0xC0), 0xD7, 0xF7, *range(0x2C2, 0x2E0), *range(0x2002, 0x200B), 0x202F, 0x2116, 0x2122, *range(0x2190, 0x219A), 0x21A9, 0x21AA, 0x21B3, 0x21B5, 0x21D0, 0x21D2, 0x21D4, 0x21E4, 0x21E5, 0x21E7, *range(0x2150, 0x215F), 0x2202, 0x2205, 0x2206, 0x220F, 0x2211, 0x2212, 0x2215, 0x221A, 0x222B, 0x2295, 0x221E, 0x2248, 0x2260, 0x2264, 0x2265,
             0x2303, 0x2318, 0x2325, 0x2326, 0x232B, 0x238B, 0x23CE, 0x25A0, 0x25A1, 0x25B2, 0x25B6, 0x25BC, 0x25C0, 0x25C6, 0x25C7, 0x25CB, 0x25CF, 0x25E6, 0x2713, 0x2717]
    old = [*range(0x370, 0x37E), 0x37F, *range(0x3CF, 0x400), *range(0x460, 0x48A), *range(0x1F00, 0x2000)]; signs += [0x37E, 0x384, 0x385, 0x387, 0x3D0, 0x3D1, 0x3D2, 0x3D5, 0x3D6, 0x3F0, 0x3F1, 0x3F4, 0x3F5]      # ancient Greek and Church Slavonic stay out, but the Greek letters that mathematics uses do not
    return [u for u in cover if u in signs or unicodedata.category(chr(u))[0] in "LM" and u < 0x2000 and u not in old or 0x2010 <= u <= 0x2044 and unicodedata.category(chr(u))[0] in "PS" or 0x2070 <= u <= 0x20CF]

def made_by_features(font):
    """Glyphs that text can turn into without having a code of their own, such as a letter and two accents typed apart."""
    out = set()
    for lk in font["GSUB"].table.LookupList.Lookup:
        for st in lk.SubTable:
            st = getattr(st, "ExtSubTable", st)
            if hasattr(st, "ligatures"): out |= {l.LigGlyph for ls in st.ligatures.values() for l in ls}
            for v in getattr(st, "mapping", {}).values(): out |= set(v) if isinstance(v, (list, tuple)) else {v}
            for v in getattr(st, "alternates", {}).values(): out |= set(v)
    return out

def terminal(pen, signs):
    """Signs that terminals show and Ollama has no drawing for: prompts, heavy ticks and crosses, checkboxes and identical to."""
    w, c, s = pen.w, CELL / 2, pen.s; corner = lambda *pts: [(p, 1) for p in pts]
    def line(a, b, t): a, b = np.array(a, float), np.array(b, float); u = inter.unit(b - a) * t / 2; n = np.array([-u[1], u[0]]); return corner(a - u - n, a - u + n, b + u + n, b + u - n)
    def frame(): t, r = by(w, .022, .064, .090), e(.255); return [corner((c - r, 745 - r), (c - r, 745 + r), (c + r, 745 + r), (c + r, 745 - r)), corner((c - r + t, 745 - r + t), (c + r - t, 745 - r + t), (c + r - t, 745 + r - t), (c - r + t, 745 + r - t))]
    p = signs["equal"]; ys = np.unique(np.round(p[:, 1])); t, apart = ys[1] - ys[0], (ys[-1] + ys[-2] - ys[0] - ys[1]) / 2; apart = max(apart * .85, t * 1.55); l, r = p[:, 0].min(), p[:, 0].max()
    out = {0x2261: [corner((l, y - t / 2), (l, y + t / 2), (r, y + t / 2), (r, y - t / 2)) for y in (MID - apart, MID, MID + apart)]}
    h, wide, x = e(.27), e(.25) + s * .75, s * 1.22
    for u, k in ((0x276F, 1), (0x276E, -1)): q = [(-wide / 2, h), (-wide / 2 + x, h), (wide / 2, 0), (-wide / 2 + x, -h), (-wide / 2, -h), (wide / 2 - x, 0)][::k]; out[u] = [corner(*((c + a * k, MID + b) for a, b in q))]
    for u, n in ((0x2714, "dngb_check"), (0x2718, "dngb_ballotx")):      # the light ones, some weights heavier
        q = pen.src.flat(n, min(w + .55, 1.35)); like = signs[n]; q = (q - (q.min(0) + q.max(0)) / 2) * np.ptp(like[:, 0]) / np.ptp(q[:, 0]) + (like.min(0) + like.max(0)) / 2; F, E = pen.src.shape(n); out[u] = [list(zip(q[a:b + 1], F[a:b + 1])) for a, b in zip([0, *(x + 1 for x in E)], E)]
    t = by(w, .024, .074, .100); out[0x2610] = frame(); out[0x2611] = [*frame(), line((c - e(.105), 745 - e(.010)), (c - e(.030), 745 - e(.090)), t), line((c - e(.030), 745 - e(.090)), (c + e(.115), 745 + e(.095)), t)]
    d = e(.095); out[0x2612] = [*frame(), line((c - d, 745 - d), (c + d, 745 + d), t), line((c - d, 745 + d), (c + d, 745 - d), t)]
    return out

def add_grid(font, pens, signed):
    """Add the characters of grid.py, each once for all weights, and those of terminal(), which have weights."""
    from fontTools.ttLib.tables._g_l_y_f import Glyph
    low, high = font["hhea"].descent, font["hhea"].ascent; order = font.getGlyphOrder(); own = [terminal(p, s) for p, s in zip(pens, signed)]
    for u, shapes in [*((u, [s] * 3) for u, s in grid.signs(CELL, pens[0].cap, MID, low, high).items()), *((u, [o[u] for o in own]) for u in own[0])]:
        n = f"uni{u:04X}"; order.append(n); font["glyf"].glyphs[n] = Glyph(); font["hmtx"][n] = (CELL, 0); font["gvar"].variations[n] = []
        if shapes[0]: inter.write_outline(font, n, [([inter.contour([p for p, _ in s], [f for _, f in s]) for s in one], CELL) for one in shapes])
        for t in font["cmap"].tables:
            if t.isUnicode(): t.cmap[u] = n
    font.setGlyphOrder(order); font["maxp"].numGlyphs = len(order)

def text_size(path):
    font = instantiateVariableFont(TTFont(path, recalcTimestamp=False), {"opsz": 14}); stat = font["STAT"].table if "STAT" in font else None; axes = stat.DesignAxisRecord.Axis if stat else []
    at = next((i for i, a in enumerate(axes) if a.AxisTag == "opsz"), None)
    if at is not None:                                   # one size only, so the list of styles leaves size out
        del axes[at]; stat.DesignAxisCount = len(axes); keep = stat.AxisValueArray.AxisValue = [v for v in stat.AxisValueArray.AxisValue if v.AxisIndex != at]; stat.AxisValueArray.AxisCount = len(keep)
        for v in keep: v.AxisIndex -= v.AxisIndex > at
        for i, a in enumerate(axes): a.AxisOrdering = i
    return font
def slanted_quotes(font):
    """Trade Ollama's round quotes and commas for slanted ones."""
    for n in font.getGlyphOrder(): font["gvar"].variations.get(n)
    old = ollama.DEFAULTS; ollama.DEFAULTS = ("ss03",)
    try: ollama.alternates(font)
    finally: ollama.DEFAULTS = old

@one_axis()
def build(path):
    font = text_size(path); slanted_quotes(font)
    for n in font.getGlyphOrder():
        if font["gvar"].variations.get(n) is None: font["gvar"].variations[n] = []
    opt = subset.Options(); opt.layout_features = ["ccmp", "locl", "mark", "mkmk", "zero", "ss03"]; opt.name_IDs = ["*"]; opt.notdef_outline = True; opt.glyph_names = True; opt.drop_tables += ["DSIG"]
    s = subset.Subsetter(opt); s.populate(unicodes=characters(font.getBestCmap())); s.subset(font); glyf, order = font["glyf"], font.getGlyphOrder(); src = Source(font)
    for n in order: font["gvar"].variations.get(n); glyf[n]
    pens = [Pen(src, w) for w in W3]; classes = font["GDEF"].table.GlyphClassDef.classDefs; cover = font.getBestCmap(); ALSO = {".notdef", "zero.slash"} | {b for st in inter.singles(font, "ss03") for b in st.values()}
    ALSO |= {n for n in made_by_features(font) if classes.get(n) != 3}
    marks = {n for n in order if classes.get(n) == 3 or n not in cover.values() and n not in ALSO}      # accents, and the parts that letters are built from
    made, shape, parts = {}, {}, {}; signed = [signs(p) for p in pens]
    letters = {n: unicodedata.normalize("NFD", chr(u))[0] for u, n in cover.items()}; chars = {n: chr(u) for u, n in cover.items()}; names = {chr(u): n for u, n in cover.items()}; kin = {names[c]: v for c, v in KIN.items() if c in names}; tonos = {names[c] for c in "ΆΈΉΊΌΎΏ" if c in names}
    for p in pens: p.diagonal = {names[c] for c in SLOPED if c in names}
    def same(n):
        """The letter this one is a copy of, as А is of A."""
        c = glyf[n].components if glyf[n].isComposite() else []; return same(c[0].glyphName) if len(c) == 1 and (c[0].x, c[0].y) == (0, 0) else n
    for n in order:
        if n in marks: continue
        g = glyf[n]; own = same(n); root = own.split(".")[0]
        if not g.isComposite() and g.numberOfContours == 0: made[n] = None; continue
        if own in DRAWN or n in tonos: r = [DRAWN[own](p) if own in DRAWN else beside(p, n, same(g.components[0].glyphName)) for p in pens]; made[n] = [x[0] for x in r]; shape[n] = r[0][1:]; continue
        if n in signed[0]: made[n] = [x[n] for x in signed]; shape[n] = src.shape(n); continue
        if g.isComposite() and len(g.components) > 1 and all(c.glyphName in marks for c in g.components[1:]) and g.components[0].glyphName not in marks: parts[n] = [c.glyphName for c in g.components]; continue
        base = root if root in TABLE else names.get(letters.get(n, ""), ""); base = base if base in TABLE else {"eogonek": "e", "eturn": "e", "aogonek": "a", "uogonek": "u", "oslash": "o", "Oslash": "O", "dcroat": "d", "hbar": "h", "Eth": "D", "Dcroat": "D"}.get(root, "")
        like = kin.get(n) or kin.get(own) or kin.get(n.split(".")[0])
        if like: made[n] = [alike(p, n, *like) for p in pens]
        elif base: made[n] = [letter(p, n, base) for p in pens]
        elif 0x370 <= ord(chars.get(n, " ")) < 0x530 and unicodedata.category(chars[n])[0] == "L": made[n] = [like_its_kin(p, n, ollama.KIN.get(n, "H" if chars[n].isupper() else "n")) for p in pens]
        else:
            made[n] = []
            for p in pens: ink = np.ptp(src.flat(n, p.w)[:, 0]); made[n].append(p.fit(n, min(ink, CELL * .94), stroke=min(1, (CELL * .94 / ink) ** .35)) if ink > CELL * .94 else p.move(n))
        shape[n] = src.shape(n)

    # Accents keep their place over the letter: over the stem in letters drawn for the grid, over the middle in the others.
    def carry(n):
        """For each master, how a position over this letter in Ollama becomes one here."""
        out = []
        for i, p in enumerate(pens):
            old = src.flat(n, p.w); new = made[n][i] if made.get(n) is not None else old
            if same(n) in DRAWN and same(n) != "M":
                y = p.xh * .4; a, b = span(old, src.shape(n), y), span(new, shape[n], y); out.append((np.mean(a), np.mean(b), 1.0))
            else: out.append(((old[:, 0].min() + old[:, 0].max()) / 2, (new[:, 0].min() + new[:, 0].max()) / 2, np.ptp(new[:, 0]) / np.ptp(old[:, 0])))
        return out
    moves = {n: carry(n) for n in made if made[n] is not None}
    for n, pts in made.items():
        if pts is None: font["hmtx"][n] = (CELL, 0); font["gvar"].variations[n] = []; continue
        F, E = shape[n]; starts = [0, *(x + 1 for x in E)]
        inter.write_outline(font, n, [([inter.contour(p[a:b], F[a:b]) for a, b in zip(starts, starts[1:])], CELL) for p in pts])
    todo = dict(parts)
    while todo:
        for n in [n for n in todo if todo[n][0] not in todo]:
            base, *rest = todo.pop(n); full = []
            for i, p in enumerate(pens):
                m = src.masters(n)[0][i].copy(); old, new, k = moves[base][i]; m[0, 0] = 0
                for j, c in enumerate(rest, 1): q = src.flat(c, p.w)[:, 0]; mid = (q.min() + q.max()) / 2; m[j, 0] = new + (mid + m[j, 0] - old) * k - mid
                m[-4] = [0, 0]; m[-3] = [CELL, 0]; full.append(m)
                for j, c in enumerate(rest, 1): q = src.flat(c, p.w)[:, 0] + full[-1][j, 0]; full[-1][j, 0] += max(0, 8 - q.min()) - max(0, q.max() - CELL + 8)      # bring a long accent inside the cell
            moves[n] = moves[base]
            for c, (x, y) in zip(glyf[n].components, np.round(full[0])): c.x, c.y = int(x), int(y)
            glyf[n].recalcBounds(glyf); inter.write_deltas(font, n, full, [], CELL, glyf[n].xMin)
    for n in marks:                                      # accents take no room, at any weight
        ms = [m.copy() for m in src.masters(n)[0]]
        for m in ms: m[-4:-2] = 0
        if glyf[n].numberOfContours: inter.write_deltas(font, n, ms, [], 0, glyf[n].xMin)
        font["hmtx"][n] = (0, getattr(glyf[n], "xMin", 0))
    anchors(font, moves); default_zero(font); add_grid(font, pens, signed); title(font); finish(font); return font

def span(p, shape, y):
    """The first stroke a level line at y runs through."""
    F, E = shape; xs, a = [], 0
    for e_ in E:
        q = p[a:e_ + 1]; r = np.roll(q, -1, 0); a = e_ + 1
        for u, v in zip(q, r):
            if (u[1] <= y) != (v[1] <= y): xs.append(u[0] + (y - u[1]) / (v[1] - u[1]) * (v[0] - u[0]))
    return sorted(xs)[:2]

def anchors(font, moves):
    for lk in font["GPOS"].table.LookupList.Lookup if "GPOS" in font else []:
        for st in lk.SubTable:
            st = getattr(st, "ExtSubTable", st)
            for n, rec in zip(st.BaseCoverage.glyphs, st.BaseArray.BaseRecord) if st.__class__.__name__ == "MarkBasePos" else []:
                for a in rec.BaseAnchor:
                    if a and n in moves: old, new, k = moves[n][0]; a.XCoordinate = round(new + (a.XCoordinate - old) * k)

def default_zero(font):
    """The slashed zero is the default, and the zero feature turns the slash off."""
    g, v = font["glyf"].glyphs, font["gvar"].variations; g["zero"], g["zero.slash"] = g["zero.slash"], g["zero"]; v["zero"], v["zero.slash"] = v["zero.slash"], v["zero"]
    h = font["hmtx"].metrics; h["zero"], h["zero.slash"] = h["zero.slash"], h["zero"]

def title(font):
    nm = font["name"]; ps = FAMILY.replace(" ", ""); c = nm.getDebugName(0).split(". ")[0]
    for i, v in {0: f"{c}. Modified by Ollama.", 1: FAMILY, 2: "Regular", 3: f"{ps}-Regular-{VERSION}", 4: FAMILY, 5: f"Version {VERSION}; based on Inter 4.1", 6: ps + "-Regular", 16: FAMILY, 17: "Regular", 25: ps}.items(): nm.removeNames(nameID=i); nm.setName(v, i, 3, 1, 0x409)
    for k in font["fvar"].instances: k.postscriptNameID = nm.addMultilingualName({"en": f"{ps}-{nm.getDebugName(k.subfamilyNameID)}"}, minNameID=255, mac=False)
    font["head"].fontRevision = float(VERSION)

def finish(font):
    for rec in font["GSUB"].table.FeatureList.FeatureRecord:
        about = rec.Feature.FeatureParams
        if rec.FeatureTag == "ss03" and about: font["name"].setName("Round quotes & commas", about.UINameID, 3, 1, 0x409)
    inter.close(font); font["post"].isFixedPitch = 1; o = font["OS/2"]; o.usWinAscent, o.usWinDescent = -(-o.usWinAscent // 20) * 20, -(-o.usWinDescent // 20) * 20      # the same for the upright and the italic
    o.panose.bFamilyType, o.panose.bProportion, o.xAvgCharWidth = 2, 9, CELL
    for n in font.getGlyphOrder():
        g = font["glyf"][n]
        if hasattr(g, "xMin") and g.numberOfContours: font["hmtx"][n] = (font["hmtx"][n][0], g.xMin)

@one_axis()
def lean(font, path):
    """The italic: every letter at the angle of Ollama Italic, with its curves corrected for the slant in the same way."""
    upright = text_size(path); K, glyf, src, order = italic.K, font["glyf"], Source(font), font.getGlyphOrder(); pens = [Pen(Source(upright), w) for w in W3]
    shift = [-K * p.xh / 2 for p in pens]; thick = [(p.s, p.bar) for p in pens]; cover = font.getBestCmap(); drawn = {n for u, n in cover.items() if 0x2500 <= u < 0x25A0 or 0x2800 <= u < 0x2900}      # these have to meet their neighbours, so they do not move at all
    still = {n for u, n in cover.items() if u in italic.SYMBOLS and not glyf[n].isComposite()}
    all_ = {n: [m.copy() for m in src.masters(n)[0]] for n in order}; middle = {n: (getattr(glyf[n], "yMin", 0) + getattr(glyf[n], "yMax", 0)) / 2 for n in order}
    for n, ms in all_.items():
        g = glyf[n]
        if n in drawn: continue
        if g.isComposite():
            for m in ms: m[:-4, 0] += K * m[:-4, 1]
            for c, (x, y) in zip(g.components, np.round(ms[0])): c.x, c.y = int(x), int(y)
        elif g.numberOfContours > 0:
            starts = [0, *(x + 1 for x in g.endPtsOfContours)]
            for a, b in zip(starts, starts[1:]):
                for m, d, q in zip(ms, shift, italic.lean([m[a:b].copy() for m in ms], thick, shift)): m[a:b] = m[a:b] + [K * middle[n] + d, 0] if n in still else q
            g.coordinates = inter.GlyphCoordinates([tuple(map(round, p)) for p in ms[0][:-4]])
    for n in sorted(order, key=lambda n: glyf[n].isComposite()):
        if glyf[n].numberOfContours: glyf[n].recalcBounds(glyf); inter.write_deltas(font, n, all_[n], [], font["hmtx"][n][0], glyf[n].xMin)
    italic.anchors(font); nm = font["name"]; ps = FAMILY.replace(" ", "")
    for i, v in {2: "Italic", 3: f"{ps}-Italic-{VERSION}", 4: f"{FAMILY} Italic", 6: f"{ps}-Italic", 17: "Italic", 25: f"{ps}Italic"}.items(): nm.removeNames(nameID=i); nm.setName(v, i, 3, 1, 0x409)
    for k in font["fvar"].instances:
        style = nm.getDebugName(k.subfamilyNameID); style = "Italic" if style == "Regular" else f"{style} Italic"
        k.subfamilyNameID = nm.addMultilingualName({"en": style}, minNameID=255, mac=False); k.postscriptNameID = nm.addMultilingualName({"en": f"{ps}-{style.replace(' ', '')}"}, minNameID=255, mac=False)
    stat = font["STAT"].table; axis = next(i for i, a in enumerate(stat.DesignAxisRecord.Axis) if a.AxisTag == "ital")
    for v in stat.AxisValueArray.AxisValue:
        if getattr(v, "AxisIndex", None) == axis: v.Format, v.Value, v.Flags, v.ValueNameID = 1, 1, 0, nm.addMultilingualName({"en": "Italic"}, minNameID=255, mac=False); v.__dict__.pop("LinkedValue", None)
    font["OS/2"].fsSelection = font["OS/2"].fsSelection & ~(1 << 6) | 1; font["head"].macStyle |= 2; font["post"].italicAngle = -italic.ANGLE
    font["hhea"].caretSlopeRise, font["hhea"].caretSlopeRun = 2048, round(2048 * K); finish(font); return font
