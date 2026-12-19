#!/usr/bin/env python3
"""Build every file in ../fonts from InterVariable.ttf. Takes about a minute.

    uv run --with-requirements requirements.txt build.py
"""
import pathlib
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import OverlapMode, instantiateVariableFont
import ollama, rounded
HERE = pathlib.Path(__file__).parent; FONTS = HERE.parent / "fonts"
WEIGHTS = {100: "Thin", 200: "ExtraLight", 300: "Light", 400: "Regular", 500: "Medium", 600: "SemiBold", 700: "Bold", 800: "ExtraBold", 900: "Black"}
SIZE = 20                      # the optical size of the static files, between text (14) and headlines (32)

def static(path, family, weight, style):
    """One weight as a font of its own, named so that older apps list it too."""
    font = instantiateVariableFont(TTFont(path, recalcTimestamp=False), {"opsz": SIZE, "wght": weight}, overlap=OverlapMode.REMOVE); nm = font["name"]; plain = style in ("Regular", "Bold")
    for t in ("STAT", "avar"):
        if t in font: del font[t]
    for i in (16, 17, 25): nm.removeNames(nameID=i)
    ps = f"{family.replace(' ', '')}-{style}"; own = {1: family if plain else f"{family} {style}", 2: style if plain else "Regular", 3: f"{ps}-{ollama.VERSION}", 4: family if style == "Regular" else f"{family} {style}", 6: ps}
    for i, v in {**own, **({} if plain else {16: family, 17: style})}.items(): nm.removeNames(nameID=i); nm.setName(v, i, 3, 1, 0x409)
    font["OS/2"].usWeightClass = weight; font["head"].macStyle = int(style == "Bold")
    font["OS/2"].fsSelection = font["OS/2"].fsSelection & ~0b1100001 | 1 << (5 if style == "Bold" else 6)
    return font

if __name__ == "__main__":
    for d in ("variable", "static", "web"): (FONTS / d).mkdir(parents=True, exist_ok=True)
    sharp, soft = FONTS / "variable/Ollama-Variable.ttf", FONTS / "variable/OllamaRounded-Variable.ttf"
    ollama.build(HERE / "InterVariable.ttf").save(sharp); print(sharp.name); rounded.build(sharp).save(soft); print(soft.name)
    for path, family in ((sharp, "Ollama"), (soft, "Ollama Rounded")):
        font = TTFont(path, recalcTimestamp=False); font.flavor = "woff2"; font.save(FONTS / "web" / f"{family.replace(' ', '')}.woff2")
        for weight, style in WEIGHTS.items(): static(path, family, weight, style).save(FONTS / "static" / f"{family.replace(' ', '')}-{style}.ttf")
        print(family, "web and static files")
