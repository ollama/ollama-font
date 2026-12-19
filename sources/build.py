#!/usr/bin/env python3
"""Build every file in ../fonts from InterVariable.ttf. Takes about two minutes.

    uv run --with-requirements requirements.txt build.py
"""
import pathlib
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import OverlapMode, instantiateVariableFont
import italic, mono, ollama, rounded
HERE = pathlib.Path(__file__).parent; FONTS = HERE.parent / "fonts"
WEIGHTS = {100: "Thin", 200: "ExtraLight", 300: "Light", 400: "Regular", 500: "Medium", 600: "SemiBold", 700: "Bold", 800: "ExtraBold", 900: "Black"}
SIZE = 20                      # the optical size of the static files, between text (14) and headlines (32)

def static(path, family, weight, style, leaning):
    """One weight as a font of its own, named so that older apps list it too."""
    font = TTFont(path, recalcTimestamp=False); at = {"opsz": SIZE, "wght": weight}; font = instantiateVariableFont(font, {a.axisTag: at[a.axisTag] for a in font["fvar"].axes}, overlap=OverlapMode.REMOVE); nm = font["name"]; plain = style in ("Regular", "Bold")
    for t in ("STAT", "avar"):
        if t in font: del font[t]
    for i in (16, 17, 25): nm.removeNames(nameID=i)
    full = style if not leaning else "Italic" if style == "Regular" else f"{style} Italic"; ps = f"{family.replace(' ', '')}-{full.replace(' ', '')}"
    own = {1: family if plain else f"{family} {style}", 2: full if plain else "Italic" if leaning else "Regular", 3: f"{ps}-{font['head'].fontRevision:.3f}", 4: family if full == "Regular" else f"{family} {full}", 6: ps}
    for i, v in {**own, **({} if plain else {16: family, 17: full})}.items(): nm.removeNames(nameID=i); nm.setName(v, i, 3, 1, 0x409)
    bold = style == "Bold"; font["OS/2"].usWeightClass = weight; font["head"].macStyle = bold | leaning << 1
    font["OS/2"].fsSelection = font["OS/2"].fsSelection & ~0b1100001 | bold << 5 | leaning | (not bold and not leaning) << 6
    return font

if __name__ == "__main__":
    for d in ("variable", "static", "web"): (FONTS / d).mkdir(parents=True, exist_ok=True)
    sharp, soft, grid = (FONTS / f"variable/{n}-Variable.ttf" for n in ("Ollama", "OllamaRounded", "OllamaMono"))
    ollama.build(HERE / "InterVariable.ttf").save(sharp); print(sharp.name); rounded.build(sharp).save(soft); print(soft.name); mono.build(sharp).save(grid); print(grid.name)
    for path, family in ((sharp, "Ollama"), (soft, "Ollama Rounded"), (grid, "Ollama Mono")):
        name = family.replace(" ", ""); slanted = path.with_name(f"{name}-Italic-Variable.ttf"); (mono.lean(TTFont(path, recalcTimestamp=False), sharp) if path == grid else italic.build(path, family)).save(slanted); print(slanted.name)
        for source, leaning in ((path, False), (slanted, True)):
            font = TTFont(source, recalcTimestamp=False); font.flavor = "woff2"; font.save(FONTS / "web" / f"{name}{'-Italic' * leaning}.woff2")
            for weight, style in WEIGHTS.items(): font = static(source, family, weight, style, leaning); font.save(FONTS / "static" / f"{font['name'].getDebugName(6)}.ttf")
        print(family, "web and static files")
