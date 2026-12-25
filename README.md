# Ollama

The typefaces of [Ollama](https://ollama.com).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="specimen-dark.png">
  <img alt="The alphabet in Ollama, Ollama Rounded and Ollama Mono" src="specimen.png">
</picture>

## Install

[Download the fonts](https://github.com/ollama/ollama-font/archive/refs/heads/main.zip) and install the files in `fonts/static`. Use Ollama Display and Ollama Rounded Display for headlines.

For a website, copy `fonts/web` and load `ollama.css`. Each page downloads only the scripts its text uses:

```css
font-family: "Ollama", sans-serif;
font-family: "Ollama Rounded", sans-serif;
font-family: "Ollama Mono", monospace;
```

## Build

```sh
cd sources
uv run --with-requirements requirements.txt build.py
```

## License

[SIL Open Font License 1.1](OFL.txt). Based on [Inter](https://github.com/rsms/inter) by Rasmus Andersson.
