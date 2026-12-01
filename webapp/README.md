# Website for Experiment 10 (showcase version)

A single-page website that explains the project, what we did, and the results. It is plain HTML, CSS and
JavaScript with **no build step, no install and no internet connection needed**.

## Open it

- Double-click `index.html`, or
- from this folder run `python -m http.server 8000` and open <http://localhost:8000>, or
- publish it with GitHub Pages: *Settings → Pages → Deploy from branch → `/webapp`* (or copy the folder to a `docs/` folder).

## What is on the page

1. **What we are trying to do** – the problem and the four research questions.
2. **What we did** – data, cleaning, the four models, how they were evaluated.
3. **Results** – interactive table (chrF++, spBLEU, TER, COMET; both directions) and three charts.
4. **What we found** – findings and limitations.
5. **Translator** – in this showcase version it is a preview only. The live translator needs the model, which runs
   on your own computer; see "Local app" below.

## Local app (with the live translator)

The local app is the same website plus a small FastAPI server that loads the fine-tuned model
([`AI-Coder-27/nlp-exp10-m3-nllb600m-11indic`](https://huggingface.co/AI-Coder-27/nlp-exp10-m3-nllb600m-11indic))
and translates in the browser. Its source is in [`webapp-local/`](../webapp-local/) (also shared as a zip). Copy or unzip that folder anywhere, then

```
Windows:        double-click run.bat
macOS / Linux:  bash run.sh
```

The first start creates a virtual environment, installs the requirements and downloads the model.
`run.bat --demo` / `bash run.sh --demo` starts the site without downloading the model (placeholder output), which is
handy for checking the UI.

## Updating the numbers

The charts and tables read `assets/data.js`, which is generated from `results/*.csv`:

```
python webapp/tools/build_data.py --results results --out webapp/assets/data.js
```

## Files

```
index.html          page structure and text
assets/style.css    light teal theme
assets/app.js       tables, findings, translator logic
assets/charts.js    small dependency-free SVG charts
assets/data.js      generated from results/*.csv
assets/config.js    mode: "static" (this version) or "live" (local app)
tools/build_data.py regenerates data.js
```
