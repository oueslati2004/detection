# Arabic Emotion Detection — كشف المشاعر من النص العربي

Detects 6 emotions (**anger 😡 / joy 😀 / sadness 😢 / love ❤️ / fear 😨 / neutral 😐**)
from Arabic text. Full pipeline: web scraping -> model training -> Flask web app + REST API.

## Project structure
```
app/app.py            Flask web UI + REST API
src/scrape_data.py    Data collection (Lama tweets scraping, HF datasets, Arabic poems)
src/train_model.py    Arabic preprocessing + TF-IDF + Logistic Regression training
src/predict.py        Model loading & inference
data/emotions.csv     Collected dataset
models/               Trained model + metrics
.vscode/launch.json   Debug-safe VS Code launch configs
```

## Quick start
```bash
pip install -r requirements.txt
python -m src.scrape_data      # optional: refresh the dataset (~10-20 min for tweet scraping)
python -m src.train_model      # trains and saves models/emotion_model.joblib
python app/app.py              # open http://127.0.0.1:5000
```

## API
- `POST /api/predict` with `{"text": "..."}` -> top emotion + probability scores
- `POST /api/batch` with `{"texts": ["...", "..."]}`
- `GET /health`

## Running in VS Code without the debugpy crash

If you hit an internal traceback inside `debugpy/pydevd`
(`make_list_threads_message`, `on_threads_request`, ...), that is a known
**debugpy <-> Flask auto-reloader conflict**, not a bug in this app's code.
It happens when the debugger attaches while Flask spawns a second reloader
process, confusing pydevd's thread enumeration.

Fixes applied in this repo:
1. `app/app.py` now runs with `use_reloader=False` (the reloader is what
   breaks the debugger). Debug logging (`debug=True`) still works.
2. `.vscode/launch.json` provides ready-made, debug-safe configurations
   ("Arabic Emotion App (debug-safe)", "Train Model", "Scrape Data").
   Just pick one from Run and Debug and press F5.

General tips if you still see pydevd tracebacks:
- Update first: `pip install -U debugpy` (and update the VS Code Python
  extension). Most of these internal crashes are already fixed upstream.
- Don't attach two debuggers at once (e.g. "Run with Debugger" on an
  already-running server, or debugpy + another profiling/attach tool).
- Kill stale python processes holding port 5000:
  `taskkill /F /IM python.exe` (Windows) then relaunch.
- If it only happens when you pause/step during a request, keep
  `"justMyCode": true` (already set here) and avoid breakpoints inside
  threads created by Werkzeug.

## Model notes
- Dataset: scraped Lama distant-supervision tweets (Twitter syndication API),
  HuggingFace annotated Arabic tweets, and Arabic poem emotions, merged and
  label-mapped to the 6 core emotions (`LAMA_MAP` in `src/scrape_data.py`).
- Features: Arabic normalisation (diacritics/tatweel/letter unification),
  word 1-2 gram + char 2-5 gram TF-IDF, class-weighted Logistic Regression.
- Current holdout metrics: accuracy ~ 0.80, macro-F1 ~ 0.73.
  Re-run `scrape_data` after the `LAMA_MAP` fix for a larger, better-balanced
  set, then retrain to improve the minority classes (joy/neutral).
