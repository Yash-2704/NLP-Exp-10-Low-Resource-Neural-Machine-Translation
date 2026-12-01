# Indic NMT: local app (website + live translator)

The Experiment 10 website with a working translator. Everything runs on your own computer; nothing you type is sent
anywhere. The server only listens on `127.0.0.1`.

## Quick start

1. Install **Python 3.10 or newer** (<https://www.python.org/downloads/>). On Windows tick *Add python.exe to PATH*.
2. Unzip this folder anywhere.
3. Start it:
   - **Windows:** double-click `run.bat`
   - **macOS / Linux:** open a terminal in the folder and run `bash run.sh`

The first start creates a private environment in `.venv`, installs the requirements (a few minutes) and downloads the
translation model from Hugging Face (roughly 1.2–2.5 GB, once). Your browser opens at <http://127.0.0.1:8000>.
The status badge in the *Try the translator* section turns green (**Model ready**) when loading is done.
Later starts take a few seconds. Press `Ctrl+C` in the terminal window to stop.

Want to check the website first, without downloading the model? Run `run.bat --demo` (or `bash run.sh --demo`).
Translations are then placeholders and the badge says **Demo mode**.

## Speed: CPU or GPU

| Machine | What happens | Speed |
|---|---|---|
| NVIDIA GPU with a CUDA build of PyTorch | uses the GPU automatically | fastest |
| Apple Silicon Mac | uses the Apple GPU (`mps`) | fast |
| CPU only | works | slower; allow a few seconds per request |

The badge in the translator section tells you which device is in use.

**Windows with an NVIDIA GPU:** `pip` installs a CPU-only PyTorch by default there. To use the GPU, after the first run
finishes installing, run this in the app folder (take the exact command for your CUDA version from
<https://pytorch.org/get-started/locally/>):

```
.venv\Scripts\python.exe -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu124
```

## Options

```
run.bat --port 8080        use another port
run.bat --no-browser       do not open the browser automatically
run.bat --demo             UI only, no model
```

Environment variable `NMT_MODEL` can point to another checkpoint (a Hugging Face id or a local folder), for example
one of the other models from the experiment.

## Using the translator

- Pick a language, and use **⇄** to switch between English → language and language → English.
- Up to 1,000 characters and 20 lines per request; each line is translated on its own.
- **Meitei** must be typed in Meitei Mayek script. (The model works in Bengali script internally; the app converts
  both ways.)
- Quality differs a lot between languages. The line under the Translate button shows the test-set score of the
  selected direction. Bodo and Manipuri are among the strongest; Tagin and English→Nyishi are the weakest.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Python was not found` | Install Python 3.10+ and tick *Add to PATH*, then run again |
| Badge stays at *Loading model…* for a long time | The first download is large; look at the terminal window for progress |
| Badge says *Model failed to load* | Read the message next to it. Usually no internet on the first run, or low disk space |
| Page says *Server not reachable* | The terminal window was closed. Run `run.bat` / `run.sh` again |
| Port already in use | Start with `--port 8080` |
| Broken install | Delete the `.venv` folder and run again |

## What is inside

```
run.bat / run.sh     create .venv, install requirements, start the app
run.py               starts the server (uvicorn) and opens the browser
requirements.txt     fastapi, uvicorn, torch, transformers, sentencepiece, protobuf
app/main.py          API: /api/health, /api/languages, /api/translate, and serves the site
app/translator.py    loads the model, same encoding and decoding as the experiment's src/translate.py
app/meitei.py        Meitei Mayek <-> Bengali script conversion (from the experiment)
app/languages.py     language codes
static/              the website (HTML, CSS, JS, results data)
```

Model: M3, NLLB-200 distilled 600M fine-tuned on all 11 languages
([Hugging Face](https://huggingface.co/AI-Coder-27/nlp-exp10-m3-nllb600m-11indic)). It inherits the NLLB-200
license (CC-BY-NC-4.0, non-commercial).
