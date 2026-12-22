#!/usr/bin/env python3
"""Build every file in ../fonts from InterVariable.ttf. Takes about two minutes.

    uv run --with-requirements requirements.txt build.py
"""
import os, pathlib
from concurrent.futures import ProcessPoolExecutor
from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import OverlapMode, instantiateVariableFont
import italic, mono, ollama, rounded
HERE = pathlib.Path(__file__).parent; FONTS = HERE.parent / "fonts"
WEIGHTS = {100: "Thin", 200: "ExtraLight", 300: "Light", 400: "Regular", 500: "Medium", 600: "SemiBold", 700: "Bold", 800: "ExtraBold", 900: "Black"}
SIZES = {"": 16, " Display": 32}      # static files cannot change with size as the variable ones do, so there is one cut for text and one for headlines; Ollama Mono has only text

# For websites each font is cut into files by script, and a page downloads only the ones its text needs.
# Latin keeps Central European and Vietnamese with it, since letters in different files cannot be spaced against each other.
VIETNAMESE = {0x1A0, 0x1A1, 0x1AF, 0x1B0, *range(0x1EA0, 0x1EFA)}
def script(u):
    if u < 0x180 or 0x218 <= u < 0x21C or 0x300 <= u < 0x370 or u in (0x2BB, 0x2BC, 0x2C6, 0x2DA, 0x2DC) or u in VIETNAMESE or 0x2000 <= u < 0x2070 or u in (0x20AC, 0x2122, 0x2212, 0x2215, 0xFEFF, 0xFFFD) or 0x2190 <= u < 0x2194 or 0xFB00 <= u < 0xFB05: return "latin"
    if u < 0x370 or 0x1D00 <= u < 0x1DC0 or 0x1E00 <= u < 0x1F00: return "latin-ext"
    if 0x370 <= u < 0x400 or 0x1F00 <= u < 0x2000: return "greek"
    if 0x400 <= u < 0x530 or u == 0x2116: return "cyrillic"
    return "symbols"
SHARED = {"cyrillic": {0x300, 0x301, 0x306, 0x308}, "greek": {0x300, 0x301, 0x308, 0x313, 0x314, 0x342, 0x345}}      # accents typed after a letter, as in stressed Russian: in the letter's file too, or the two cannot be placed together

def web_files(job): return web(*job)
def static_file(job):
    font = static(*job); file = FONTS / "static" / f"{font['name'].getDebugName(6)}.ttf"; font.save(file); return file.name

def ranges(us):
    out, us = [], sorted(us)
    for u in us:
        if out and u == out[-1][1] + 1: out[-1][1] = u
        else: out.append([u, u])
    return ", ".join(f"U+{a:04X}" if a == b else f"U+{a:04X}-{b:04X}" for a, b in out)

def web(source, name, family, leaning):
    """The whole font for apps, and one file per script for websites, with the CSS that loads them."""
    font = TTFont(source, recalcTimestamp=False); font.flavor = "woff2"; font.save(FONTS / "web" / f"{name}{'-Italic' * leaning}.woff2"); css = []
    groups = {}
    for u in font.getBestCmap(): groups.setdefault(script(u), set()).add(u)
    for part, marks in SHARED.items():
        if part in groups: groups[part] |= marks & set(font.getBestCmap())
    for part in ("latin", "latin-ext", "greek", "cyrillic", "symbols"):
        if part not in groups: continue
        cut = TTFont(source, recalcTimestamp=False); opt = subset.Options(); opt.layout_features = ["*"]; opt.name_IDs = ["*"]; opt.notdef_outline = True; opt.flavor = "woff2"
        s = subset.Subsetter(opt); s.populate(unicodes=groups[part]); s.subset(cut); file = f"{name}{'-Italic' * leaning}-{part}.woff2"; cut.flavor = "woff2"; cut.save(FONTS / "web" / file)
        css.append(f'@font-face {{\n  font-family: "{family}";\n  src: url("{file}") format("woff2");\n  font-weight: 100 900;{chr(10) + "  font-style: italic;" if leaning else ""}\n  font-display: swap;\n  unicode-range: {ranges(groups[part])};\n}}\n')
    return css

def static(path, family, weight, style, leaning, size):
    """One weight as a font of its own, named so that older apps list it too."""
    font = TTFont(path, recalcTimestamp=False); at = {"opsz": size, "wght": weight}; font = instantiateVariableFont(font, {a.axisTag: at[a.axisTag] for a in font["fvar"].axes}, overlap=OverlapMode.REMOVE); nm = font["name"]; plain = style in ("Regular", "Bold")
    for t in ("STAT", "avar"):
        if t in font: del font[t]
    for i in (16, 17, 25): nm.removeNames(nameID=i)
    full = style if not leaning else "Italic" if style == "Regular" else f"{style} Italic"; ps = f"{family.replace(' ', '')}-{full.replace(' ', '')}"
    listed = f"{family} {style}"; listed = listed if len(listed) < 32 else listed.replace("Extra", "X")      # older Windows apps skip a family name over 31 characters
    own = {1: family if plain else listed, 2: full if plain else "Italic" if leaning else "Regular", 3: f"{ps}-{font['head'].fontRevision:.3f}", 4: family if full == "Regular" else f"{family} {full}", 6: ps}
    for i, v in {**own, **({} if plain else {16: family, 17: full})}.items(): nm.removeNames(nameID=i); nm.setName(v, i, 3, 1, 0x409)
    bold = style == "Bold"; font["OS/2"].usWeightClass = weight; font["OS/2"].recalcAvgCharWidth(font); font["head"].macStyle = bold | leaning << 1
    font["OS/2"].fsSelection = font["OS/2"].fsSelection & ~0b1100001 | bold << 5 | leaning | (not bold and not leaning) << 6
    return font

if __name__ == "__main__":
    for d in ("variable", "static", "web"): (FONTS / d).mkdir(parents=True, exist_ok=True)
    css = ["/* Ollama, Ollama Rounded and Ollama Mono, based on Inter. SIL Open Font License 1.1.\n   Each font comes in one file per script; a page downloads only the files its text needs. */\n"]
    sharp, soft, grid = (FONTS / f"variable/{n}-Variable.ttf" for n in ("Ollama", "OllamaRounded", "OllamaMono"))
    ollama.build(HERE / "InterVariable.ttf").save(sharp); print(sharp.name); rounded.build(sharp).save(soft); print(soft.name); mono.build(sharp).save(grid); print(grid.name)
    sources = []
    for path, family in ((sharp, "Ollama"), (soft, "Ollama Rounded"), (grid, "Ollama Mono")):
        name = family.replace(" ", ""); slanted = path.with_name(f"{name}-Italic-Variable.ttf"); (mono.lean(TTFont(path, recalcTimestamp=False), sharp) if path == grid else italic.build(path, family)).save(slanted); print(slanted.name)
        sources += [(path, name, family, False), (slanted, name, family, True)]
    with ProcessPoolExecutor() as pool:                  # the web and static files, all at once
        sheets = pool.map(web_files, sources); fonts = list(pool.map(static_file, [(p, f + cut, w, s, l, size) for p, _, f, l in sources for cut, size in SIZES.items() if not cut or f != "Ollama Mono" for w, s in WEIGHTS.items()]))
        css += [c for sheet in sheets for c in sheet]
    print(len(sources) * 6, "web files and", len(fonts), "static files")
    (FONTS / "web" / "ollama.css").write_text("\n".join(css))
