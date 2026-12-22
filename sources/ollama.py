"""Ollama: Inter 4.1, drawn friendlier.

Weights, capital height and level or upright stroke ends are Inter's, and corners stay sharp. What changes:

  1. Curved ends. In text Inter bends the ends of t, f, r and y; in headlines it flattens and shortens them. Here they bend,
     a little more than in Inter's text, at every size, and j joins them. In headlines the arm of r and the tail of t get shorter,
     though not as short as Inter's.
  2. A lower lowercase: 2.5% lower than Inter's in small text and 3.5% in headlines. In text the letters narrow with it, and lines
     run about 3% shorter than Inter's; in headlines they keep about Inter's width, which keeps them round and gives capitals and
     ascenders more presence. t and r stay wider at every size. Headlines tighten as they grow, to about Inter's space between
     letters. Word spaces are a little narrower than Inter's, but stand out from the space between letters by about the same
     amount at every size and weight.
  3. Taller ascenders in small text. b, d, f, h, k and l stand 4% above the capitals, which tells l from I. In headlines, where
     the lower lowercase makes them look longer, they come down level with the capitals.
  4. The bowl of a meets the stem closer to level, and in a sharp corner.
  5. Inter's alternates as the default: the open 6 and 9, and round commas and quotes. The features that turn them on in Inter
     (cv03, cv04, ss03) turn them off here. The 1 in tables has no foot, and figures in tables sit closer together.
     Outside tables the open 6 and 9 sit a little closer, since their open ends leave more white beside them. The zeros of % are
     as round as the letters, the euro is C with two bars, and the pound ends like C and stands on a flat foot.
  6. Rounder curves. Inter's bowls are slightly square. Here they move about 60% of the way to an ellipse, figures and the insides half as far.
  7. Text sits a little closer: letters lose 7 font units on each side below headline size, which reads like the other friendly
     grotesks and holds long paragraphs together better. Headlines lose 2.
  8. Greek and Cyrillic, drawn like the Latin: the same curves, widths and endings.
  9. Sturdier strokes. Regular is about 2% heavier than Inter's at every size, and in text words are a little closer. Medium is
     stronger too, and the weights above it step up evenly.
 10. Open letters. In headlines c, e and s stay nearly as open as in text, at the width of
     headline letters, and the other letters with level ends lean to match.
 11. t, f and r have less space on their right, and in headlines the letters after them sit closer. Black has wider word spaces.
 12. ﬁ, ﬂ, ﬀ, ﬃ and ﬄ as single characters.
 13. Even widths. t is wider than Inter's, and c, v, w, x, y, k and z a little narrower, so each sits with the letters
     around it. l and I keep the side space of n and H at every size and weight. Round sides sit a little closer, since rounder
     bowls leave more white beside them, and so do the shoulders of n, h, m and u.
 14. Straight diagonals. In small text A, V, W, M, N and their relatives thin toward the point where two strokes meet, as in
     Inter, which keeps the corner open. In headlines that reads as a bend, so there they run straight.
 15. Room after a sentence. In heavy headlines the marks that end a sentence keep more space after them, and superscripts in
     headlines are drawn lighter than the letters they follow.
"""
import copy, io, math, unicodedata
import numpy as np
from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables._g_l_y_f import Glyph, GlyphComponent, GlyphCoordinates
import inter
from inter import M, P, FLAT, contour
from fontTools.ttLib.tables import otTables
from fontTools.ttLib.tables.otBase import ValueRecord
from fontTools.varLib.instancer import instantiateVariableFont
FAMILY, VERSION = "Ollama", "1.940"

# ---- The design, in numbers: (text, headlines) --------------------------------------------------------------------
ASC = (1550, 1490)                                       # Inter: 1490 at every size, level with the capitals
WIDE = {**dict.fromkeys("oeOQ", (1.020, 1.052)), **dict.fromkeys("bdpqgCGD", (1.015, 1.045)), **dict.fromkeys("nhumas", (1.012, 1.042)),
        **dict.fromkeys("VWXYZK", (1.008, 1.030)), **dict.fromkeys("HNUMEFLT", (1.015, 1.032)), "t": (1.21, 1.18), "tbar": (1.21, 1.18), "r": (1.10, 1.13), "f": (1.05, 1.07), "i": (1, 1), "l": (1, 1), "j": (1, 1), "I": (1, 1),
        # Inter's lowercase t is narrow and its diagonals wide; here they move to the width of the letters around them
        "c": (.997, 1.025), "v": (.951, 1.002), "y": (.962, .976), "w": (.967, 1.004), "x": (.980, 1.011), "k": (.996, 1.024), "z": (.938, 1.023)}
LOWER, UPPER, FIGURES = (1.012, 1.035), (1.015, 1.035), (1.0, 1.020)     # letters not listed
SAME = {"l": "n", "I": "H"}                         # narrow straight letters keep the side space of n and H, though their stems grow heavier
FIT = {**{c: (((-12, -3), (0, 0)), "fade") for c in "cdegq"}, "o": (((-12, -3), (-4, 0)), "fade"), "b": (((0, 0), (-4, 0)), "fade"), "p": (((0, 0), (-4, 0)), "fade"),
       **{c: (((0, 0), (-6, -8)), "heavy") for c in "nhm"}, "u": (((-6, -8), (0, 0)), "heavy"),
       "C": (((-14, -11), (0, 0)), "all"), "G": (((-14, -11), (0, 0)), "all"), "O": (((-14, -11), (-11, -12)), "all"), "Q": (((-14, -11), (-11, -12)), "all"), "D": (((0, -10), (-11, -12)), "all")}
OPEN_FIGURES = {"six": ((-22, -24), (-30, -30)), "nine": ((-26, -25), (-14, -15))}     # the open 6 and 9 had the spacing of the closed forms; half their extra white comes off
# space taken from each side, (text, headline): rounder bowls leave more white beside them, and so does the shoulder of an arch. Lowercase rounds fade out by Black, where they already fit.
X_HEIGHT = (1090, 1019)                                  # Inter: 1118, 1056
NARROWER, CAPS, WIDE_CAPS = (.965, .95), (.985, .98), (.975, .965)      # how much of the widths above the lowercase, the capitals, and O Q C G D W keep; figures keep .985 in text
LETTERS = (-14, -4)                                      # added to each letter's width, half on each side; text is a little tighter than Inter
DIAGONALS, LESS = set("vwxyzkAVWXYKj&"), .3              # letters that sit close already take this much of it
WORDS = (-34, -14)                                       # added to the word space, on top of that: in text it is .49 of the x-height, so words stand apart as clearly in text as in headlines
AFTER = {"period", "comma", "semicolon", "colon", "exclam", "question"}, 40      # more space after these in heavy headlines, all of it at Black, or one sentence runs into the next
LIGHT_WORDS = (20, 20)                                   # more as the weight goes to Thin, whose letters sit further apart
BLACK_WORDS = (52, 37)                                   # given back to the word space as the weight reaches Black, or words run together, after a comma above all
STURDY = (.02, .015)                                     # Regular, on the way from Inter's Regular (0) to its Black (1); a stroke is .17 of the x-height at every size
BLACK = .55                                              # how much of that is left at Black, whose spaces are already narrow
TEXT_SHAPE = .2                                          # how far t, f, r, y and j move from Inter's text shape to its headline shape
BEND, LONGER = .15, 8                                    # how far their ends rise, as a share of their length, and how much further they reach
TRIM = {"r": 64, "t": 36}                                # headlines only: how much shorter the arm of r and the tail of t are, so they don't leave a gap after them
TABLES = (1262, 1226)                                    # the width of a figure in tables (Inter: 1328, 1320)
DEFAULTS = ("cv03", "cv04", "ss03")                      # Inter's alternates that trade places with the regular forms
LEVEL = .6                                               # how far the bowl of a moves from Inter's slope toward level
# Greek and Cyrillic letters drawn on their own follow the Latin letter they are most like.
KIN = {**{f"uni{u:04X}": k for k, us in {"O": (0x3F4, 0x424, 0x42E, 0x472, 0x4D8), "C": (0x3FD, 0x404, 0x42D), "D": (0x411, 0x42A, 0x42C, 0x42F), "H": (0x413, 0x418, 0x427, 0x428, 0x40B), "K": (0x416, 0x423),
         "o": (0x431, 0x444, 0x44D, 0x44E, 0x454, 0x4E9, 0x3C2, 0x3D1), "n": (0x432, 0x433, 0x438, 0x43F, 0x447, 0x448, 0x44A, 0x44C, 0x44F, 0x434, 0x43B, 0x452, 0x45A), "s": (0x437,), "k": (0x436, 0x43A)}.items() for u in us},
       "Theta": "O", "Phi": "O", "uni03A9": "O", "Gamma": "H", "Pi": "H", "Kacyr": "K", "alpha": "o", "beta": "b", "delta": "o", "epsilon": "s", "eta": "n", "theta": "o", "omega": "o", "phi": "o", "phigreek": "o", "psi": "n", "rho": "p", "sigma": "o", "nu": "v", "gamma": "v", "chi": "v", "lambda": "v", "t.sc": "n", "pecyrillicturn": "n"}
# Cyrillic letters that Inter puts together from two parts, such as ц and its tail. Here each is drawn as one, so that the parts grow together.
JOINED = {f"uni{ord(c):04X}": k for k, cs in {"H": "ЦЏҢӉӍЩҶҸҊӋӅӶҾӺҔҦ", "D": "Ы", "K": "ҚҖ", "X": "ҲӼ", "T": "ҬЂ", "O": "Ѹ", "n": "цщџңӊҷҹӌӷҭӎӆԯҋљыӻ", "k": "қҗ", "x": "ҳ", "o": "ѹ"}.items() for c in cs}
KIN.update(JOINED); FLAT.update(JOINED)
# Letters of African languages and Azerbaijani, after the Latin letter each is built like.
KIN.update({"uni0254": "c", "uni0186": "C", "eturn": "e", "uni018F": "O", "uni0253": "b", "uni0257": "d", "drthook": "d", "uni018A": "D", "uni0199": "k", "uni0198": "K",
            "uni01B4": "y", "uni01B3": "Y", "gamma1": "v", "Gamma1": "V", "vscript": "u", "Vcursive": "U", "uni0191": "F",
            "Nhook": "N", "nlfthook": "n", "Eturn": "E", "Upsilon2": "U", "upsilonlatin": "u"})
ROUNDER = .62                                            # how far a bowl moves from Inter's curve toward an ellipse
FIRM = .5                                                # how much of that the inside of a bowl takes; under 1, counters stay a little squarer than the outside, or the letter looks inflated
PIECES = 4                                               # how many curves draw a quarter of a bowl; with two, the bend comes and goes, and O looks flat on the diagonals
BOWLS = {*"oceOQCGDbdpqgnmhuRPBSsa", "oslash", "Oslash", "ohorn", "Ohorn", "uhorn", "oe", "OE", "ae", "eth", "thorn", "Thorn", "Eth", "dcroat", "Dcroat", "hbar", "eng", "nlfthook", "Euro", "sterling", *FLAT}
BOWLS_FIGURES = {"zero", "two", "three", "five", "six", "eight", "nine"}        # half as far, or a narrow 0 comes to a point
DOTS = COMMAS = 1                                        # their size next to Inter's
CROSSBARS = {("f", "f"): 81, ("f", "t"): 81, ("t", "f"): 26, ("t", "t"): 48, ("parenleft", "j"): 30}       # kerning added where strokes would meet, round ends included

mix = lambda pair, o: pair[0] + (pair[1] - pair[0]) * o
INTER_X = lambda o: mix((1118, 1056), o)

def sturdy(o, w): return w or STURDY[o]
SMALL = -.24                                             # superscripts and subscripts in headlines, at Regular: Inter gives them the strokes of a full-size letter, which look bold beside it
def raised(name): return any(t in name for t in (".sups", ".subs", ".sinf")) or name in ("ordfeminine", "ordmasculine")

class Pen:
    """Inter at one master, widened and raised to our proportions."""
    def __init__(self, src, o, w, low, cap, rigid):
        w = sturdy(o, w); self.src, self.o, self.w, self.low, self.cap, self.rigid, self.xh = src, o, w, low, cap, rigid, mix(X_HEIGHT, o)
        cm = src.font.getBestCmap(); self.figures = {g for g in cap if g.split(".")[0] in inter.DIGITS} | {cm[ord(c)] for c in inter.SYMBOLS if ord(c) in cm}

    def by(self, thin, regular, black): return regular + (black - regular) * self.w if self.w >= 0 else regular + (regular - thin) * self.w

    def width(self, name):
        key = KIN.get(name) or FLAT.get(name, name.split(".")[0])
        keep = (.985, 1) if name in self.figures else NARROWER if name in self.low else WIDE_CAPS if key in {*"OQCGDW"} else CAPS
        return mix(WIDE.get(key) or (FIGURES if name in self.figures else LOWER if name in self.low else UPPER), self.o) * mix(keep, self.o)

    def read(self, name, kx=1.0, ky=1.0, o=None):
        """Inter's points at opsz o, widened by kx, with the strokes of the size being drawn."""
        s, w = self.src, self.w; o = self.o if o is None else o
        wx = inter.solve(lambda q: s.stem(o, q) * kx, s.stem(self.o, w)); wy = inter.solve(lambda q: s.bar(o, q), s.bar(self.o, w)) if o != self.o else w
        return np.c_[s.at(name, o, wx)[:, 0] * kx, s.at(name, o, wy)[:, 1]]

    def lower(self, name, kx=None, o=None):
        o = self.o if o is None else o; kx = self.width(name) if kx is None else kx; xin = INTER_X(o)
        p = self.read(name, kx, o=o); y = p[:-4, 1]; top = y.max(); asc = mix(ASC, self.o)
        if name in HOOKS: f = np.interp(y, [-2000, 0, xin, 1200, 3000], [-2000, 0, self.xh, 1200 + asc + 10 - top, 3000 + asc + 10 - top])      # the hook moves as one piece
        elif name in self.rigid: f = y + (self.xh - xin) * (y > xin / 2)
        else: f = np.interp(y, [-2000, 0, xin, 1490, 2500], [-2000, 0, self.xh, asc, 2500 + asc - 1490])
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
        p = text_shape(pen, name); flags = [bool(f & 1) for f in pen.src.masters(name)[1].flags]; ready(pen, p); cut = TRIM.get({"tbar": "t"}.get(name, name), 0) * pen.o; x = p[edge + shift, 0] + (LONGER - cut) * way
        def side(i): turn = p[i + shift] - P(back * way * pen.by(.6, 1, 1.2), 0); run = x - turn[0]; return turn, P(turn[0] + run * .5, turn[1]), P(x, turn[1] + abs(run) * BEND * up)
        one, two = side(first), side(last); keep = lambda run: [(p[i + shift], flags[i + shift]) for i in run]
        out = keep(before) + [(one[0], True), (one[1], False), (one[2], True), (two[2], True), (two[1], False), (two[0], True)] + keep(after)
        ends = pen.src.masters(name)[1].endPts; mine = next(k for k, e in enumerate(ends) if first + shift <= e); whole = [contour(*c) for c in pen.split(name, p)]
        whole[mine] = contour(*zip(*out)); return whole, p[-3, 0] + room - cut
    return draw

draw_t = ending(range(4, 9), 9, 16, range(17, 20), edge=13, up=1, back=14, room=LONGER)
draw_f = ending(range(4, 9), 9, 16, range(17, 21), edge=12, up=-1, back=14, room=LONGER)
def level_r(pen, p):
    """However short the arm of r is, it levels off early enough to leave room for its last bend. The inside gives way less than the outside, which keeps the neck as strong."""
    end, stem = p[10, 0] + LONGER - TRIM["r"] * pen.o, p[18, 0]
    for level, from_, run, share in ((7, 4, (5, 6), R_BEND[0]), (14, 18, (15, 16, 17), R_BEND[1] + (R_BEND[0] - R_BEND[1]) * max(0, -pen.w))):
        p[level, 0] -= 26 * pen.by(.6, 1, 1.2); k = min(1, (end - share * (end - stem) - p[from_, 0]) / (p[level, 0] - p[from_, 0]))
        for i in (*run, level): p[i, 0] = p[from_, 0] + (p[i, 0] - p[from_, 0]) * k
R_BEND = (.27, .19)                                      # how much of the arm the bend at its end takes, at least: outside, inside (as much as outside in Thin)
draw_r = ending(range(0, 7), 7, 14, range(15, 20), edge=10, up=-1, room=LONGER + 14, ready=level_r)
def level_y(pen, p):
    """The inside of the tail, as one even curve that runs up to the corner under the arm, in line with the outside of the stroke. The same shape at every weight, so the weights between them stay smooth."""
    turn, corner = p[3], p[7]; far = float(np.hypot(*(corner - turn))); way = inter.unit(p[19] - p[20])
    p[6] = corner.copy(); p[4] = turn + P(.29 * far, 0); p[5] = corner - way * .36 * far
draw_y = ending(range(4, 24), 24, 3, (), edge=0, up=1, way=-1, back=-6, ready=level_y)
def round_j(pen, p):
    """Inter's j turns late and stops short, so it turns a little sooner here."""
    k = pen.by(.7, 1, 1.1)
    for i, dx in ((6, 44), (9, 36), (5, 14), (10, 12)): p[i, 0] += dx * k
draw_j = ending(range(0, 6), 6, 9, range(10, 13), edge=7, up=1, way=-1, ready=round_j)

def draw_a(pen, name):
    p = pen.lower(name); top, low = p[9].copy(), p[50].copy()
    for run, at, join in (((10, 11, 12, 13), top, p[13, 0]), ((49, 48, 47, 46, 45), low, p[45, 0])):
        move = {i: (at[1] + 26 * (p[i, 0] - at[0]) / (join - at[0]) - p[i, 1]) * LEVEL for i in run}
        for i in run: p[i, 1] += move[i]
    p[13, 1] = p[11, 1] + (p[13, 0] - p[11, 0]) * (p[11, 1] - p[10, 1]) / (p[11, 0] - p[10, 0]); p[12] = (p[11] + p[13]) / 2      # the bowl runs straight into the stem and meets it in a corner, like every other join
    return pen.keep(name, p)

def draw_one(pen, name):
    """In tables, the plain 1 in the middle of its space, without Inter's foot."""
    p, wide = pen.upper("one"), pen.upper(name)[-3, 0]; p[:-4, 0] += (wide - p[:-4, 0].min() - p[:-4, 0].max()) / 2
    return [contour(*c) for c in pen.split("one", p)], wide

# Greek and Cyrillic end the way t and j do.
draw_iota = ending(range(3, 9), 9, 0, (1, 2), edge=13, up=1, back=14, room=LONGER)
draw_tau = ending(range(3, 13), 13, 0, (1, 2), edge=17, up=1, back=14, room=LONGER)
IN_TEXT = ("lambda", "chi", "zeta", "xi", "uni03C2", "uni0452", "uni04C4", "uni04C8", "uni04A7", "uni0495")      # these keep the shape Inter gives them in text

EURO = 1.03                                              # the arc of the euro, against Inter's
DRAW = {"iota": draw_iota, "tau": draw_tau, "t": draw_t, "tbar": lambda pen, name: draw_t(pen, name, 4), "f": draw_f, "r": draw_r, "y": draw_y, "uni0237": draw_j, "a": draw_a, "aogonek": draw_a, "one.tf": draw_one, "f.1": draw_f,
        "f.i": lambda pen, name: draw_f(pen, name, -4), "f.i.1": lambda pen, name: draw_f(pen, name, -4),
        **dict.fromkeys(("longs", "germandbls", "germandbls.1", *IN_TEXT), lambda pen, name: pen.keep(name, text_shape(pen, name)))}

# ---- Open ends -----------------------------------------------------------------------------------------------------------
WEIGHTS = {.2: .205, .4: .4, .6: .6, .8: .8}           # where Medium, SemiBold, Bold and ExtraBold sit between Regular (0) and Black (1), so that each step looks as large as the last; Inter has .18, .36, .54 and .76
OPEN_SHAPES = .85                                        # how far c, e and s in headlines go toward the openness they have in small text; 0 leaves every end level
SOFT = ("c", "e", "s", "ae", "eturn", "eogonek", "uni0454", "uni044D", "uni0437", "uni04BD")
CUT_LOW, CUT_CAP = ("a", "aogonek", "g"), ("C", "G", "G.1", "S", "two", "three", "three.1", "five", "question", "questiondown", "ampersand", "dollar", "cent", "uni042D", "uni0404", "uni04BC", "sterling")
LEAN = (15, 10)                                          # how the level ends of other letters lean to match, in degrees: lowercase in headlines, capitals and figures
IN_SMALL = {"a": 18, "aogonek": 18, "g": 33}              # what Inter gives them in text

def level_ends(name, pts, on):
    """Where a curved stroke ends in a level cut: the outer corner, the inner one, and which way the outer side runs. In ą nothing near the baseline counts, since its hook grows out of the letter there."""
    n = len(pts); middle = np.mean([p[0] for p in pts]); out = []
    for i in range(n):
        j = (i + 1) % n; a, b = pts[i], pts[j]; wide = abs(b[0] - a[0])
        if on[i] and on[j] and not on[i - 1] and not on[(j + 1) % n] and wide > 60 and abs(b[1] - a[1]) < .12 * wide and (a[1] > (100 if name == "aogonek" else 0) or name == "g"): out.append((i, j, -1) if abs(a[0] - middle) > abs(b[0] - middle) else (j, i, 1))
    return out

def leaning(pts, on, degrees, found):
    """Take the outer side of each end back along its curve until the cut leans by this much."""
    n = len(pts); want = math.tan(math.radians(degrees)); put = {}; at = lambda a, c, b, t: (1 - t) ** 2 * a + 2 * t * (1 - t) * c + t * t * b
    for o, i, way in found:
        c, x = (o + way) % n, (o + 2 * way) % n; start = pts[x] if on[x] else (pts[c] + pts[x]) / 2; short = lambda t: abs(at(start, pts[c], pts[o], t)[1] - pts[i][1]) - want * abs(at(start, pts[c], pts[o], t)[0] - pts[i][0])
        lo, hi = 0.0, 1.0
        for _ in range(50): t = (lo + hi) / 2; lo, hi = (t, hi) if short(t) > 0 else (lo, t)
        t = max(t, .02); put[o] = [(at(start, pts[c], pts[o], t), True)]; put[c] = [(start + (pts[c] - start) * t, False)] + ([] if on[x] else [(start, True)])
        if way == -1: put[c].reverse()
    return contour(*zip(*(q for k in range(n) for q in put.get(k, [(pts[k], on[k])]))))

SIDES = {"r": ((15, 12), (20, 24)), "f": ((0, 0), (42, 51)), "t": ((6, 8), (16, 19)), "tbar": ((6, 8), (16, 19))}      # space taken from before and after a letter, in small text and in headlines
def closer_sides(base):
    """A letter with less space around it. Black gives up less, having less to give."""
    def draw(pen, name):
        shapes, adv = base(pen, name); k = 1 - .4 * max(0, pen.w); (a, b), (c, d) = SIDES[name.split(".")[0]]; left, right = ((x + (y - x) * pen.o) * k for x, y in ((a, b), (c, d)))
        return [contour([q - P(left, 0) for q in c[0]], c[1]) for c in shapes], adv - left - right
    return draw

def headline_width(pen, n):
    """The open shape from small text, as wide as the headline letter would be, or c, e and s stand out from the letters beside them. The weight is solved again, so strokes keep their thickness."""
    o = pen.o * (1 - OPEN_SHAPES); kx = pen.width(n)
    if o == pen.o: return pen.keep(n, pen.lower(n))
    want = np.ptp(pen.read(n, kx)[:-4, 0]); have = np.ptp(pen.read(n, kx, o=o)[:-4, 0])
    return pen.keep(n, pen.lower(n, kx=kx * want / have, o=o))

def open_ends(font, pens):
    """The letters as they are drawn, with their ends opened."""
    DRAW["sterling"] = draw_sterling; draw = dict(DRAW); draw.update({"percent": draw_percent, "perthousand": draw_percent})
    if SIDES: draw.update({n: closer_sides(draw[n]) for n in ("t", "tbar", "f", "r", "f.1", "f.i", "f.i.1")})
    plain = lambda pen, n: pen.keep(n, pen.lower(n) if n in pen.low else pen.upper(n)); have = set(font.getGlyphOrder())
    if not OPEN_SHAPES: return draw
    for n in SOFT:
        if n in have: draw[n] = headline_width
    for n in CUT_LOW + CUT_CAP:
        if n not in have: continue
        base = DRAW.get(n) or plain; found = [level_ends(n, *c) for c in base(pens[3], n)[0]]; small, large = (IN_SMALL[n], LEAN[0] * OPEN_SHAPES) if n in CUT_LOW else (LEAN[1], LEAN[1])
        def cut(pen, n, base=base, found=found, small=small, large=large):
            shapes, adv = base(pen, n); return [leaning(*c, small + (large - small) * pen.o, f) if f else c for c, f in zip(shapes, found)], adv
        draw[n] = cut
    c_ends = level_ends("C", *pens[3].keep("C", pens[3].upper("C"))[0][0])
    def draw_euro(pen, name):                            # C, narrower, with two bars, or it looks like a capital beside the figures
        shapes, adv = pen.keep(name, pen.upper(name)); k = max(range(len(shapes)), key=lambda i: len(shapes[i][0])); arc = np.array(shapes[k][0]); kx = pen.width("C")
        for _ in range(4): p = pen.upper("C", kx=kx); kx *= np.ptp(arc[:, 0]) * EURO / np.ptp(p[:-4, 0])
        c = leaning(*pen.keep("C", pen.upper("C", kx=kx))[0][0], LEAN[1], c_ends); move = P(arc[:, 0].min() - min(q[0] for q in c[0]), 0)
        def bar(x): xs = np.array(x[0])[:, 0]; end = arc[:, 0].min() + .68 * np.ptp(arc[:, 0]); far = xs.max(); return contour([q + P(end - far, 0) if q[0] > xs.mean() else q for q in x[0]], x[1])
        return [contour([q + move for q in c[0]], c[1]) if i == k else bar(x) for i, x in enumerate(shapes)], adv + (EURO - 1) * np.ptp(arc[:, 0]) - 30
    draw["Euro"] = draw_euro
    return draw

# ---- Curves and dots -------------------------------------------------------------------------------------------------
def rounder(name, masters):
    """Redraw each quarter of a bowl, from where it runs level to where it runs upright, closer to an ellipse."""
    stem = name.split(".")[0]; much = ROUNDER if stem in BOWLS or name in KIN else ROUNDER / 2 if stem in BOWLS_FIGURES else 0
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
            along = np.array([1 - axis, axis]) * span; across = span - along; inside = inter.cross(along, across) > 0      # a counter, or the hollow side of an arch
            square = (8 * go[np.argmin(np.abs(go - (1 - stay)))] - 4) / 3; k = square + (.5523 - square) * much * (FIRM if inside else 1)      # .5523 is an ellipse
            c += [(q, False) for q in pieces(A, A + along * k, B - across * k, B)]; i += arcs[j]
        out.append(contour(*zip(*c)))
    return out

def straight(masters):
    """In small text a diagonal thins toward the point where it meets another, which keeps the corner open. In headlines that reads as a bend, so there it runs straight."""
    far = lambda v: float(np.hypot(*v)); at = lambda pts, i: np.array(pts[i % len(pts)], float)
    def edges(pts, on, upright):
        """The runs from corner to corner that are one straight stretch and one slight curve."""
        n = len(pts); towards = lambda i, step: next(at(pts, i + step * m) for m in range(1, n) if far(at(pts, i + step * m) - at(pts, i)) > 1)
        for i in range(n):
            for way in (1, -1):
                run, q = [(i + way) % n], (i + 2 * way) % n
                if not (on[i] and on[run[0]]): continue
                while not on[q] and len(run) < n: run.append(q); q = (q + way) % n
                A, B, bend = at(pts, i), at(pts, q), at(pts, run[0])
                if len(run) < 2 or far(B - A) < 420 or min(far(bend - A), far(B - bend)) < 90: continue
                u, v = inter.unit(bend - A), inter.unit(B - bend)
                if u @ v < math.cos(math.radians(14)) or (abs(u[0]) < .04) != upright: continue
                if u @ inter.unit(A - towards(i, -way)) > .9 or v @ inter.unit(towards(q, way) - B) > .9: continue      # part of a longer curve, not a corner
                yield i, run, q, [float(np.clip((at(pts, r) - A) @ (B - A) / far(B - A) ** 2, 0, 1)) for r in run]      # the same places in every weight, or the weights between them bend
    for c in range(len(masters[0][0])):
        for upright in (True, False):                    # stems first, so that diagonals run to where they end
            for a, run, b, along in list(edges(*masters[3][0][c], upright)):
                for shapes, _ in masters[3:]:
                    pts = shapes[c][0]; A, B = at(pts, a), at(pts, b)
                    if upright: B = pts[b] = P(A[0], B[1])
                    elif abs(B[0] - A[0]) > .15 * far(B - A):      # the corner fills a little, which gives back half the weight the bend held
                        line = np.array([A, *(at(pts, r) for r in run), B]); nxt = np.roll(line, -1, 0); lost = abs((line[:, 0] * nxt[:, 1] - nxt[:, 0] * line[:, 1]).sum()) / 2
                        way = np.sign(inter.cross(B - A, line[1] - A)) * np.sign(B[0] - A[0]); B = pts[b] = B + P(0, way * lost / abs(B[0] - A[0]))
                    for r, t in zip(run, along): pts[r] = A + (B - A) * t
    return masters

def oval(c, k=.565):
    """A ring's outline as an oval of the same size, as round as the letters."""
    p = np.array(c[0], float); lo, hi = p.min(0), p.max(0); mx, my = (lo + hi) / 2; nxt = np.roll(p, -1, 0); turn = (p[:, 0] * nxt[:, 1] - nxt[:, 0] * p[:, 1]).sum() > 0
    stops = [P(hi[0], my), P(mx, hi[1]), P(lo[0], my), P(mx, lo[1])]; stops = stops if turn else stops[::-1]; out = []
    for i, a in enumerate(stops):
        b = stops[(i + 1) % 4]; corner = P(b[0], a[1]) if a[1] in (lo[1], hi[1]) else P(a[0], b[1]); out += [(a, True)] + [(q, False) for q in pieces(a, a + (corner - a) * k, b + (corner - b) * k, b)]
    return contour(*zip(*out))

def draw_percent(pen, name):
    shapes, adv = pen.keep(name, pen.upper(name)); return [c if all(c[1]) else oval(c) for c in shapes], adv

def draw_sterling(pen, name):
    shapes, adv = pen.keep(name, pen.upper(name)); foot = np.array(shapes[1][0]); lo, hi = foot.min(0), foot.max(0); top = foot[1][1]
    return [shapes[0], contour([P(lo[0], 0), P(lo[0], top), P(hi[0], top), P(hi[0], 0)], [True] * 4), shapes[2]], adv

def pieces(a, b, c, d):
    """The control points of a run of quadratics that follow a cubic closely. The points between them are implied, so the run stays smooth."""
    out = []
    for i in range(PIECES):
        t, h = i / PIECES, 1 / PIECES; at = lambda t: (1 - t) ** 3 * a + 3 * t * (1 - t) ** 2 * b + 3 * t * t * (1 - t) * c + t ** 3 * d
        way = lambda t: 3 * ((1 - t) ** 2 * (b - a) + 2 * t * (1 - t) * (c - b) + t * t * (d - c))
        out.append((3 * (at(t) + way(t) * h / 3) - at(t) + 3 * (at(t + h) - way(t + h) * h / 3) - at(t + h)) / 4)
    out[0], out[-1] = a + inter.unit(b - a) * ((out[0] - a) @ inter.unit(b - a)), d + inter.unit(c - d) * ((out[-1] - d) @ inter.unit(c - d)); return out      # level and upright at the ends

def dots(font):
    """Keep every round dot a circle at every weight; Inter's grow wider than they are tall as they get heavier. Enlarge them and the commas and quotes if asked, and give them the room they take."""
    src = inter.Source(font); glyf = font["glyf"]; order = font.getGlyphOrder(); new, wider = {}, {}
    for n in order:
        if glyf[n].isComposite() or glyf[n].numberOfContours < 1 or n in ("registered", "placeofinterestsign"): continue
        ms, ctrl = src.masters(n); ends = [0, *(e + 1 for e in ctrl.endPts)]; out = [m.copy() for m in ms]; size = {"quoteleft": COMMAS, "quoteright": COMMAS}.get(n); hit = False
        for a, b in zip(ends, ends[1:]):
            q = ms[0][a:b]; w, h = np.ptp(q, 0); nxt = np.roll(q, -1, 0); solid = (q[:, 0] * nxt[:, 1] - nxt[:, 0] * q[:, 1]).sum() < 0
            if not size and not (solid and abs(w - h) < 15 and 200 < w < 290 and not all(f & 1 for f in ctrl.flags[a:b])): continue
            hit = True; low = abs(ms[0][a:b, 1].min() + 13) < 6
            for m in out:
                q = m[a:b]; lo, hi = q.min(0), q.max(0); span = hi - lo; round_ = np.sqrt(span.prod()) / span if not size else 1      # the same ink, as a circle
                q = (lo + hi) / 2 + (q - (lo + hi) / 2) * round_ * (size or DOTS)
                q[:, 1] += 0 if size else hi[1] - q[:, 1].max() if "down" in n else lo[1] - q[:, 1].min(); m[a:b] = q      # a dot keeps its distance from the letter it belongs to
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
            "cv01", "cv02", "cv03", "cv04", "cv06", "cv07", "cv08", "cv09", "cv10", "ss03"]

def build(path):
    font = TTFont(path, recalcTimestamp=False)
    for n in font.getGlyphOrder(): font["gvar"].variations.get(n)
    alternates(font)
    opt = subset.Options(); opt.layout_features = sorted(FEATURES); opt.name_IDs = ["*"]; opt.notdef_outline = True; opt.glyph_names = True; opt.drop_tables += ["DSIG"]
    s = subset.Subsetter(opt); s.populate(unicodes=[u for u in inter.UNICODES if u != 0x2132]); s.subset(font)
    src = inter.Source(font); low, cap, rigid = inter.classify(font); glyf = font["glyf"]; order = font.getGlyphOrder()
    pens = [Pen(src, o, w, low, cap, rigid) for o, w in M]; old = {n: [m[-3, 0] for m in src.masters(n)[0]] for n in order}; drawn, plain = {}, set()
    DRAW = open_ends(font, pens)
    for n in order:
        if n not in FLAT and (glyf[n].isComposite() or glyf[n].numberOfContours == 0): continue
        draw = DRAW.get(n) or (lambda pen, n: pen.keep(n, pen.lower(n))) if n in low else DRAW.get(n) or (lambda pen, n: pen.keep(n, pen.upper(n))) if n in cap else DRAW.get(n)
        if not draw:                         # punctuation, signs and accents keep up with the letters, in the same space
            own = [src.at(n, o, SMALL if raised(n) and (o, w) == (1, 0) else sturdy(o, w)).copy() for o, w in M]
            for p, adv in zip(own, old[n]): p[:-4, 0] += (adv - p[-3, 0]) / 2; p[-3, 0] = adv
            drawn[n] = [pen.keep(n, p) for pen, p in zip(pens, own)]; plain.add(n); continue
        if draw: drawn[n] = [draw(pen, n) for pen in pens]
        if n in JOINED:                                  # the sides of a tail stand straight
            for shapes, _ in drawn[n]:
                pts, on = shapes[-1]
                for i, a in enumerate(pts):
                    b = pts[i - 1]
                    if on[i] and on[i - 1] and 0 < abs(a[0] - b[0]) < .06 * abs(a[1] - b[1]): a[0] = b[0] = (a[0] + b[0]) / 2

    # Accented letters follow the letter they are built on.
    parts = {n: [c.glyphName for c in glyf[n].components] for n in order if glyf[n].isComposite() and n not in drawn}
    new = {n: [d[1] for d in ds] for n, ds in drawn.items()}; advance = lambda n, i: new[n][i] if n in new else old[n][i]
    font.setGlyphOrder(order); middle = lambda n: (getattr(glyf[n], "xMin", 0) + getattr(glyf[n], "xMax", 0)) / 2; before = {n: middle(n) for n in drawn}
    for n, ds in drawn.items(): inter.write_outline(font, n, ds if n in plain else straight(rounder(n, ds)) if n in low | cap and n not in pens[0].figures else rounder(n, ds))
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
                        elif q[j, 1] > -200 and not any(b in c for b in below) and base in drawn and base not in plain and src.masters(base)[0][i][:-4, 1].max() > 1300: q[j, 1] += mix(ASC, pens[i].o) - 1490
                    if (n in low or base in low) and c not in low and not any(b in c for b in below) and src.masters(base)[0][i][:-4, 1].max() < 1300: q[j, 1] += pens[i].xh - INTER_X(pens[i].o)      # dots and accents come down with the letter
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
    model_names(font); crossbars(font); open_pairs(font); closer(font); lower_accents(font); spacing(font); dots(font); match_bars(font); flush(font); even_weights(font); ligatures(font); finish(font, FAMILY); return font

def spacing(font):
    src = inter.Source(font); glyf = font["glyf"]; cm = font.getBestCmap()
    marks = {g for g, c in font["GDEF"].table.GlyphClassDef.classDefs.items() if c == 3}
    still = {g for g in font.getGlyphOrder() if g in marks or font["hmtx"][g][0] == 0} | {cm[u] for u in (0x5F, 0x2014, 0x2015) if u in cm}
    lead = lambda n: lead(glyf[n].components[0].glyphName) if glyf[n].isComposite() else KIN[n] if n in KIN else {"ampersand": "&", "uni0237": "j"}.get(n.split(".")[0], n.split(".")[0])
    full = {n: [m.copy() for m in src.masters(n)[0]] for n in font.getGlyphOrder() if n not in still}; words = {cm[u] for u in (0x20, 0xA0)}
    sides = lambda ms: [(m[:-4, 0].min(), m[-3, 0] - m[:-4, 0].max()) for m in ms]
    fit = {b: [((rl + rr) / 2 - bl, (rl + rr) / 2 - br) for (bl, br), (rl, rr) in zip(sides(full[cm[ord(b)]]), sides(full[cm[ord(r)]]))] for b, r in SAME.items()}
    plain = lambda n: plain(glyf[n].components[0].glyphName) if glyf[n].isComposite() else None if any(t in n for t in (".sups", ".subs", ".numr", ".dnom", ".sinf")) else n.split(".")[0]
    def extra(n):
        out = fit.get(lead(n), [(0, 0)] * len(M))
        if plain(n) in FIT:
            (l, r), how = FIT[plain(n)]; k = lambda w: {"fade": 1 - max(0, w), "heavy": 1 - (1 - BLACK) * max(0, w)}.get(how, 1)
            out = [(a + mix(l, o) * k(w), b + mix(r, o) * k(w)) for (a, b), (o, w) in zip(out, M)]
        if n in OPEN_FIGURES: out = [(a + mix(OPEN_FIGURES[n][0], o), b + mix(OPEN_FIGURES[n][1], o)) for (a, b), (o, w) in zip(out, M)]
        return out
    E = {n: extra(n) for n in full}; hm = font["hmtx"]
    dl_ = lambda g, i: E[g][i][0] if g in E else 0; dr_ = lambda g, i: E[g][i][1] if g in E else 0
    for n, ms in full.items():
        parts = glyf[n].components if glyf[n].isComposite() else []
        follows = any(a or b for a, b in E[n])
        if not parts:
            if follows:
                for m, (dl, dr) in zip(ms, E[n]): m[-3, 0] += dl + dr; m[:-4, 0] += dl
            continue
        if not follows and not any(dl_(c.glyphName, i) for c in parts for i in range(len(M))): continue
        for i, m in enumerate(ms):
            if not follows:                              # a figure in a table, a circled figure, a sign: every part stays where it was
                for j, c in enumerate(parts): m[j, 0] -= dl_(c.glyphName, i)
                continue
            want, cur, last = {}, None, None             # a letter built from parts: each part moves with the letter it belongs to, left to right
            for j, c in enumerate(parts):
                g = c.glyphName
                if g in still: want[j] = want[cur] if cur is not None else 0
                elif cur is None: want[j] = dl_(g, i); cur = last = j
                elif c.x + getattr(glyf[g], "xMin", 0) >= parts[cur].x + getattr(glyf[parts[cur].glyphName], "xMax", 0) - 20: want[j] = want[cur] + dr_(g_ := parts[cur].glyphName, i) + dl_(g, i); cur = last = j
                else: want[j] = want[cur]; last = j if any(a or b for a, b in E.get(g, [])) else last      # a letter joined to it, as e in œ, keeps its own right side
                m[j, 0] += want[j] - dl_(g, i)
            m[-3, 0] += want[last] + dr_(parts[last].glyphName, i)
    for n, ms in full.items():
        for m, (o, w) in zip(ms, M):
            k = 1 - (1 - BLACK) * max(0, w); d = round(mix(LETTERS, o) * k * (LESS if lead(n) in DIAGONALS else 1) + (mix(WORDS, o) * k + mix(BLACK_WORDS, o) * max(0, w) + mix(LIGHT_WORDS, o) * max(0, -w) if n in words else 0)); m[-3, 0] += d
            if n.split(".")[0] in AFTER[0] and not {"tf", "numr", "dnom"} & {*n.split(".")}: m[-3, 0] += AFTER[1] * o * max(0, w)
            if glyf[n].isComposite():
                for j, c in enumerate(glyf[n].components): m[j, 0] += d / 2 if c.glyphName in still else 0
            else: m[:-4, 0] += d / 2
    table = [n for n, ms in full.items() if ".tf" in n and all(abs(m[-3, 0] - z[-3, 0]) < (40 if n.split(".")[0] in inter.DIGITS else 14) for m, z in zip(ms, full["zero.tf"]))]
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
                    if an and g not in still: an.XCoordinate += round(LETTERS[0] * (LESS if lead(g) in DIAGONALS else 1) / 2) + round(E[g][0][0] if g in E else 0)

def even_weights(font):
    wght = font["avar"].segments["wght"]
    for at, place in WEIGHTS.items(): wght[min(wght, key=lambda v: abs(v - at))] = place

LIGATURES = {0xFB00: "ff", 0xFB01: "fi", 0xFB02: "fl", 0xFB03: "ffi", 0xFB04: "ffl"}
def ligatures(font):
    """ﬁ, ﬂ and their kin as single characters, which text copied from a PDF can hold. Each is the same letters, spaced as they are when typed."""
    if not LIGATURES: return
    file = io.BytesIO(); font.save(file); small = TTFont(file); opt = subset.Options(); opt.layout_features = ["kern"]; opt.glyph_names = True
    s = subset.Subsetter(opt); s.populate(text="fil"); s.subset(small); file = io.BytesIO(); small.save(file); cm = font.getBestCmap(); glyf = font["glyf"]; made = {u: [] for u in LIGATURES}
    for o, w in M:
        one = instantiateVariableFont(TTFont(io.BytesIO(file.getvalue())), {"opsz": 14 + 18 * o, "wght": 400 + (500 if w > 0 else 300) * w}); gp = one["GPOS"].table if "GPOS" in one else None
        looks = [gp.LookupList.Lookup[i] for i in sorted({i for r in gp.FeatureList.FeatureRecord if r.FeatureTag == "kern" for i in r.Feature.LookupListIndex})] if gp else []
        def kern(a, b):
            total = 0
            for look in looks:
                for st in (getattr(t, "ExtSubTable", t) for t in look.SubTable):
                    if a not in st.Coverage.glyphs: continue
                    got = [st.Class1Record[st.ClassDef1.classDefs.get(a, 0)].Class2Record[st.ClassDef2.classDefs.get(b, 0)].Value1] if st.Format == 2 else [r.Value1 for r in st.PairSet[st.Coverage.glyphs.index(a)].PairValueRecord if r.SecondGlyph == b]
                    if got: total += getattr(got[0], "XAdvance", 0) or 0; break
            return total
        for u, text in LIGATURES.items():
            names_ = [cm[ord(c)] for c in text]; at = [0]
            for a, b in zip(names_, names_[1:] + [None]): at.append(at[-1] + one["hmtx"][a][0] + (kern(a, b) if b else 0))
            made[u].append(np.array([(x, 0) for x in at[:-1]] + [(0, 0), (at[-1], 0), (0, 0), (0, 0)], float))
    src = inter.Source(font); order = font.getGlyphOrder(); new = {u: t if t not in order else f"uni{u:04X}" for u, t in LIGATURES.items()}; font.setGlyphOrder(order + list(new.values())); gp = font["GPOS"].table
    for u, name in new.items():
        parts, at = [], [[] for _ in M]                      # an i is itself a stem and a dot: use those, since some software cannot draw parts within parts
        for j, n in enumerate(cm[ord(c)] for c in LIGATURES[u]):
            own = glyf[n].components if glyf[n].isComposite() else []; parts += [c.glyphName for c in own] or [n]
            for k in range(len(M)): at[k] += [made[u][k][j] + q for q in (src.masters(n)[0][k][:-4] if own else [np.zeros(2)])]
        full = [np.vstack(at[k] + [made[u][k][-4:]]) for k in range(len(M))]; g = Glyph(); g.numberOfContours = -1; g.components = []
        for n, (x, y) in zip(parts, full[0]): p = GlyphComponent(); p.glyphName, p.x, p.y, p.flags = n, int(round(x)), int(round(y)), 4; g.components.append(p)
        glyf[name] = g; g.recalcBounds(glyf); inter.write_deltas(font, name, full, [], full[0][-3, 0], g.xMin); font["GDEF"].table.GlyphClassDef.classDefs[name] = 2
        for t in font["cmap"].tables:
            if t.isUnicode(): t.cmap[u] = name
        first, last = cm[ord(LIGATURES[u][0])], cm[ord(LIGATURES[u][-1])]      # kerned with its neighbours as its first and last letters are
        for look in gp.LookupList.Lookup:
            for st in (getattr(t, "ExtSubTable", t) for t in look.SubTable):
                if st.__class__.__name__ != "PairPos": continue
                if st.Format == 1:                       # new letters come last in the font, so adding them at the end keeps each list in order
                    for ps in st.PairSet:
                        for r in [r for r in ps.PairValueRecord if r.SecondGlyph == first]: q = copy.deepcopy(r); q.SecondGlyph = name; ps.PairValueRecord.append(q); ps.PairValueCount = len(ps.PairValueRecord)
                    if last in st.Coverage.glyphs: st.PairSet.append(copy.deepcopy(st.PairSet[st.Coverage.glyphs.index(last)])); st.Coverage.glyphs.append(name); st.PairSetCount = len(st.PairSet)
                    continue
                if last in st.Coverage.glyphs: st.Coverage.glyphs.append(name); st.Coverage.glyphs.sort(key=font.getReverseGlyphMap(rebuild=True).get)
                for d, like in ((st.ClassDef1, last), (st.ClassDef2, first)):
                    if like in d.classDefs: d.classDefs[name] = d.classDefs[like]
    font["maxp"].numGlyphs = len(font.getGlyphOrder())

def flush(font):
    """Move the tick of Ґ to where its bar ends. In Inter's small text it stops 7 units short."""
    src = inter.Source(font); out = [m.copy() for m in src.masters("uni0490")[0]]; g = font["glyf"]["uni0490"]
    for m in out: m[:4, 0] += m[4, 0] - m[2, 0]
    g.coordinates = GlyphCoordinates([tuple(map(round, v)) for v in out[0][:-4]]); g.recalcBounds(font["glyf"]); inter.write_deltas(font, "uni0490", out, [], out[0][-3, 0], g.xMin)

def match_bars(font):
    """Give ђ the crossbar of ћ, which is lighter in Inter."""
    src = inter.Source(font); h, bar, place, own = (src.masters(n)[0] for n in ("h", "crossbar", "uni045B", "uni0452")); ends = src.masters("uni0452")[1].endPts; out = []
    for a, b, p, q in zip(h, bar, place, own):
        q = q.copy(); old = q[ends[1] + 1:ends[2] + 1]; new = b[:4] + p[1] + [q[:ends[1] + 1, 0][q[:ends[1] + 1, 1] > 1300].min() - a[:-4, 0].min(), 0]
        corner = lambda s: [tuple(np.round((v - s.min(0)) / np.ptp(s, 0))) for v in s]; order = [corner(new).index(c) for c in corner(old)]; q[ends[1] + 1:ends[2] + 1] = new[order]; out.append(q)
    g = font["glyf"]["uni0452"]; g.coordinates = GlyphCoordinates([tuple(map(round, v)) for v in out[0][:-4]]); g.recalcBounds(font["glyf"]); inter.write_deltas(font, "uni0452", out, [], out[0][-3, 0], g.xMin)

def lower_accents(font):
    """Accents typed after a letter sit on its x-height, which in headlines is lower than Inter's."""
    gp, gd = font["GPOS"].table, font["GDEF"].table; store = gd.VarStore; regions = store.VarRegionList.Region; axes = [a.axisTag for a in font["fvar"].axes]
    large = next(i for i, r in enumerate(regions) if tuple(a.PeakCoord for a in r.VarRegionAxis) == tuple(1.0 if t == "opsz" else 0.0 for t in axes))
    data = otTables.VarData(); data.VarRegionIndex = list(range(len(regions))); data.VarRegionCount = len(regions); data.Item = []; rows, outer = {}, len(store.VarData)
    for lk in gp.LookupList.Lookup:
        for st in lk.SubTable:
            st = getattr(st, "ExtSubTable", st)
            for g, rec in zip(st.BaseCoverage.glyphs, st.BaseArray.BaseRecord) if st.__class__.__name__ == "MarkBasePos" else []:
                for an in rec.BaseAnchor:
                    if not an or an.Format != 3 or not an.YDeviceTable or not 1050 < an.YCoordinate < 1200: continue
                    was = store.VarData[an.YDeviceTable.StartSize]; row = [0] * len(regions)
                    for r, v in zip(was.VarRegionIndex, was.Item[an.YDeviceTable.EndSize]): row[r] = v
                    if abs(row[large] - (1056 - 1118)) > 4: continue      # not on the x-height
                    an.YCoordinate += X_HEIGHT[0] - 1118; row[large] += X_HEIGHT[1] - 1056 - (X_HEIGHT[0] - 1118); key = tuple(row)
                    if key not in rows: rows[key] = len(data.Item); data.Item.append(row)
                    d = an.YDeviceTable = otTables.Device(); d.StartSize, d.EndSize, d.DeltaFormat = outer, rows[key], 0x8000
    if data.Item: data.ItemCount = len(data.Item); data.NumShorts = data.VarRegionCount; store.VarData.append(data); store.VarDataCount = len(store.VarData)
    glyf, rank = font["glyf"], font.getReverseGlyphMap()
    def middle(n): b = [x for x, _ in glyf[n].getCoordinates(glyf)[0]]; return (min(b) + max(b)) / 2
    for lk in gp.LookupList.Lookup:                      # Inter has no place for an accent on я and Ю, which carry stress marks as other vowels do, nor on some African letters, which carry tones
        for st in lk.SubTable:
            st = getattr(st, "ExtSubTable", st)
            if st.__class__.__name__ != "MarkBasePos": continue
            for new, like in (("uni044F", "uni0438"), ("uni042E", "uni0418"), ("upsilonlatin", "u"), ("Upsilon2", "U"), ("nlfthook", "n"), ("Nhook", "N"), ("Eturn", "E")):
                names = st.BaseCoverage.glyphs
                if new in names or like not in names: continue
                r = copy.deepcopy(st.BaseArray.BaseRecord[names.index(like)])
                for an in r.BaseAnchor:
                    if an: an.XCoordinate += round(middle(new) - middle(like))
                at = sum(rank[n] < rank[new] for n in names); names.insert(at, new); st.BaseArray.BaseRecord.insert(at, r); st.BaseArray.BaseCount = len(st.BaseArray.BaseRecord)
    scripts = {r.ScriptTag: r.Script for r in gp.ScriptList.ScriptRecord}; tag = lambda i: gp.FeatureList.FeatureRecord[i].FeatureTag
    marks = [i for i in scripts["latn"].DefaultLangSys.FeatureIndex if tag(i) in ("mark", "mkmk")]
    for name in ("cyrl", "grek"):                        # Inter attaches accents in Latin only
        for sys in [scripts[name].DefaultLangSys, *(r.LangSys for r in scripts[name].LangSysRecord)] if name in scripts else []:
            if sys and not any(tag(i) == "mark" for i in sys.FeatureIndex): sys.FeatureIndex = sorted({*sys.FeatureIndex, *marks}); sys.FeatureCount = len(sys.FeatureIndex)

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

# Pairs that would touch, most of them Greek and Cyrillic, and how much further apart they are here.
OPEN = {"ł9": 30, "T7": 40, "\\j": 14, "rł": 45, "ły": 50, "łv": 50, "łw": 55, "r“": 45, "r‘": 45, "ЇЇ": 265, "Її": 115, "ЇУ": 50, "УЇ": 70, "Уї": 70, "ХЇ": 50, "Хї": 60, "КЇ": 40, "ЖЇ": 40, "Жї": 40, "дј": 95, "Дј": 70, "Τζ": 60, "Γζ": 60, "Τξ": 40, "Γξ": 40, "ζϊ": 130, "Ζϊ": 90, "Εϊ": 90, "Σϊ": 90, "Ξϊ": 90, "ξϊ": 70}
def open_pairs(font):
    """Give single pairs more room than the group of letters they are kerned with."""
    gp = font["GPOS"].table; cm = font.getBestCmap(); first = font.getReverseGlyphMap(); new = {}
    index = next(i for fr in gp.FeatureList.FeatureRecord if fr.FeatureTag == "kern" for i in fr.Feature.LookupListIndex); look = gp.LookupList.Lookup[index]; subs = [getattr(st, "ExtSubTable", st) for st in look.SubTable]
    def now(a, b):
        for st in subs:
            if a not in st.Coverage.glyphs: continue
            if st.Format == 2: return st.Class1Record[st.ClassDef1.classDefs.get(a, 0)].Class2Record[st.ClassDef2.classDefs.get(b, 0)].Value1
            got = [r.Value1 for r in st.PairSet[st.Coverage.glyphs.index(a)].PairValueRecord if r.SecondGlyph == b]
            if got: return got[0]
    for pair, dx in OPEN.items():
        a, b = (cm[ord(c)] for c in pair); old = now(a, b); v = otTables.ValueRecord() if hasattr(otTables, "ValueRecord") else ValueRecord(); v.XAdvance = (getattr(old, "XAdvance", 0) or 0) + dx
        if getattr(old, "XAdvDevice", None): v.XAdvDevice = old.XAdvDevice
        new.setdefault(a, {})[b] = v
    st = otTables.PairPos(); st.Format = 1; st.Coverage = otTables.Coverage(); st.Coverage.glyphs = sorted(new, key=first.get); st.ValueFormat1, st.ValueFormat2, st.PairSet = 0x44, 0, []
    for a in st.Coverage.glyphs:
        ps = otTables.PairSet(); ps.PairValueRecord = []; st.PairSet.append(ps)
        for b in sorted(new[a], key=first.get): r = otTables.PairValueRecord(); r.SecondGlyph, r.Value1, r.Value2 = b, new[a][b], None; ps.PairValueRecord.append(r)
        ps.PairValueCount = len(ps.PairValueRecord)
    st.PairSetCount = len(st.PairSet)
    if look.LookupType == 9: ext = otTables.ExtensionPos(); ext.Format, ext.ExtensionLookupType, ext.ExtSubTable = 1, 2, st; st = ext
    look.SubTable.insert(0, st); look.SubTableCount = len(look.SubTable)

CLOSER = {}                                              # headlines only: how much nearer letters sit after t, f and r, and before f, matched to Inter's even spacing
for _c in "acdegoqs": CLOSER.update({"f" + _c: -33, "t" + _c: -14, "r" + _c: -12})     # the arm of f, r and the bar of t reach right, over an open space
for _c in "bhkmnpru": CLOSER.update({"f" + _c: -30, "t" + _c: -8, "r" + _c: -7})
for _c in "ijl": CLOSER.update({"t" + _c: -5, "r" + _c: -5})
for _c in "vwy": CLOSER.update({"r" + _c: 20, "t" + _c: 10})                          # the point of v, w and y would meet the end of r
for _c in "abcdeghijlmnopqsu": CLOSER.update({_c + "f": -26})                          # nothing before t: its left side is Inter's
for _c in ("tt", "ft", "tf", "ff", "rt", "rf"): CLOSER.pop(_c, None)
CLOSER.update({"tt": 68, "tf": 50, "ft": 25, "ff": 15, "fT": 25, "f7": 25, "T7": 130})   # two bars side by side keep about 40% of a stem between them
CLOSER.update(dict.fromkeys(("kx", "wt", "wf", "vt", "vf", "Ax", "xA", "AX", "XA", "Xx", "xX", "Kx", "kX", "kA", "kt", "kf", "kw", "kv"), 14))      # and points beside points
CLOSER.update({"\\j": 55, "\\y": 20, "’#": 20, "”#": 20, "’7": 22, "”7": 22, "#t": 35, "#f": 30})      # signs and quotes that would touch the next letter
for _c in "VWY\\": CLOSER["f" + _c] = 24               # headlines sit closer, so the arm of f keeps clear of V, W, Y and \\
THIN = {"tf": 45, "ff": 35, "tt": 15, "fV": 16, "fW": 18, "fX": 14, "#t": 25, "#f": 22, "f\\": 25}                    # Thin only, whose letters are drawn closer to their crossbars
APART = {"tf": 75, "ff": 65, "tt": 45, "ft": 35, "(j": 45, "[j": 74, "{j": 74, "jj": 42, "vv": 21, "vw": 28, "vy": 24, "wv": 22, "ww": 34, "wy": 20,
         "yv": 25, "yw": 32, "yy": 26, "kw": 44, "kx": 28, "xx": 24, "]j": 12, "kt": 29, "kf": 29, "t‘": 15, "t“": 15, "tł": 15, "Qj": 71, "Dł": 10,
         "Oł": 10, "Qł": 10, "O–": 10, "O—": 10, "Q–": 10, "Q—": 10, "6–": 30, "6—": 30, "–6": 30, "—6": 30, "k9": 35, "y9": 15, "v9": 15, "w9": 10,
         "6#": 10, "#9": 10, "97": 10, "T7": 80, "Q/": 32, "fT": 29, "f7": 29, "f1": 12, "FJ": 27, "k1": 21, "ky": 18, "QX": 48, "QA": 12, "&x": 40, "&A": 35, "&X": 33, ",j": 25, ";j": 25, "’#": 92, "”#": 92, "’7": 40, "”7": 40, "\\j": 75, "\\y": 25, "#t": 12, "#f": 10, "f\\": 15, "Tt": 17, "YW": 17, "xw": 17,
         "kA": 13, "kX": 13, "qj": 13, "WV": 11, "WY": 11, "VW": 11, "VY": 11, "YV": 11, "YY": 11, "VV": 11, "WW": 11, "xv": 10, "xy": 10, "XX": 9,
         "wf": 20, "wt": 20, "#w": 12, "KA": 7, "KX": 7, "D–": 6, "kv": 4}         # Black only, and Bold by about half: crossbars side by side move apart as they get heavier, or they run into each other
def closer(font):
    """Bring letters nearer to t, f and r in headlines. The change grows with the size of the type, and small text keeps its space."""
    if not CLOSER: return
    gp, gd = font["GPOS"].table, font["GDEF"].table; cm = font.getBestCmap(); ids = font.getReverseGlyphMap(); store = gd.VarStore; regions = store.VarRegionList.Region
    peak = lambda r: tuple(a.PeakCoord for a in r.VarRegionAxis); axes = [a.axisTag for a in font["fvar"].axes]; large, heavy = (next(i for i, r in enumerate(regions) if peak(r) == tuple(1.0 if t == tag else 0.0 for t in axes)) for tag in ("opsz", "wght")); light = next(i for i, r in enumerate(regions) if peak(r) == tuple(-1.0 if t == "wght" else 0.0 for t in axes))
    index = next(i for fr in gp.FeatureList.FeatureRecord if fr.FeatureTag == "kern" for i in fr.Feature.LookupListIndex); look = gp.LookupList.Lookup[index]; subs = [getattr(st, "ExtSubTable", st) for st in look.SubTable]
    like = {}
    for u, n in cm.items():
        d = unicodedata.normalize("NFD", chr(u))[0]
        if u < 0x250 or 0x1E00 <= u < 0x1F00: like.setdefault(d, set()).add(n)
    def now(a, b):
        for st in subs:
            if a not in st.Coverage.glyphs: continue
            if st.Format == 2: return st.Class1Record[st.ClassDef1.classDefs.get(a, 0)].Class2Record[st.ClassDef2.classDefs.get(b, 0)].Value1
            got = [r.Value1 for r in st.PairSet[st.Coverage.glyphs.index(a)].PairValueRecord if r.SecondGlyph == b]
            if got: return got[0]
    data = otTables.VarData(); data.VarRegionIndex = list(range(len(regions))); data.VarRegionCount = len(regions); data.Item = []; rows, outer, new = {}, len(store.VarData), {}
    for pair in {**CLOSER, **APART, **THIN}:
        for a in sorted(like.get(pair[0]) or {cm[ord(pair[0])]}):
            for b in sorted(like.get(pair[1]) or {cm[ord(pair[1])]}):
                old = now(a, b); row = [0] * len(regions); dev = getattr(old, "XAdvDevice", None)
                if dev: was = store.VarData[dev.StartSize]; [row.__setitem__(r, row[r] + v) for r, v in zip(was.VarRegionIndex, was.Item[dev.EndSize])]
                row[large] += CLOSER.get(pair, 0); row[heavy] += APART.get(pair, 0); row[light] += THIN.get(pair, 0); key = tuple(row)
                if key not in rows: rows[key] = len(data.Item); data.Item.append(list(row))
                v = ValueRecord(); v.XAdvance = getattr(old, "XAdvance", 0) or 0; d = v.XAdvDevice = otTables.Device(); d.StartSize, d.EndSize, d.DeltaFormat = outer, rows[key], 0x8000; new.setdefault(a, {})[b] = v
    data.ItemCount = len(data.Item); data.NumShorts = data.VarRegionCount; store.VarData.append(data); store.VarDataCount = len(store.VarData)
    st = otTables.PairPos(); st.Format = 1; st.Coverage = otTables.Coverage(); st.Coverage.glyphs = sorted(new, key=ids.get); st.ValueFormat1, st.ValueFormat2, st.PairSet = 0x44, 0, []
    for a in st.Coverage.glyphs:
        ps = otTables.PairSet(); ps.PairValueRecord = []; st.PairSet.append(ps)
        for b in sorted(new[a], key=ids.get): q = otTables.PairValueRecord(); q.SecondGlyph, q.Value1, q.Value2 = b, new[a][b], None; ps.PairValueRecord.append(q)
        ps.PairValueCount = len(ps.PairValueRecord)
    st.PairSetCount = len(st.PairSet)
    if look.LookupType == 9: ext = otTables.ExtensionPos(); ext.Format, ext.ExtensionLookupType, ext.ExtSubTable = 1, 2, st; st = ext
    look.SubTable.insert(0, st); look.SubTableCount = len(look.SubTable)

def names(font, family, note, version):
    """Name an upright font. italic.py renames its own."""
    nm = font["name"]; ps = family.replace(" ", ""); c = nm.getDebugName(0).split(". ")[0]
    for i, v in {0: f"{c}. {note}", 1: family, 2: "Regular", 3: f"{ps}-Regular-{version}", 4: family, 5: f"Version {version}; based on Inter 4.1", 6: ps + "-Regular", 16: family, 17: "Regular", 25: ps}.items():
        nm.removeNames(nameID=i); nm.setName(v, i, 3, 1, 0x409)
    nm.removeNames(nameID=7)
    for i, v in ((8, "Ollama"), (11, "https://ollama.com")): nm.removeNames(nameID=i); nm.setName(v, i, 3, 1, 0x409)      # who made this version; Rasmus Andersson stays as the designer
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
    font["OS/2"].sxHeight = X_HEIGHT[0]; inter.close(font)
