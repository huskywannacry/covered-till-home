# Covered Till Home

Each shelter animal gets an estimate of how long it will wait for a home. The wait becomes a small, finite cost, and members and local businesses cover it. Built for the Kaggle hackathon "PetFinder.my - AI Fur Good".

**Live demo:** https://huskywannacry.github.io/covered-till-home/

**Status:** working demo. The model in `web/` was trained on the PetFinder.my adoption data from Kaggle. All payments are simulated and all animals on the site are invented.

| Path | What it is |
|---|---|
| `fundml/` | data loading, features, model, baselines, validation grouped by rescuer, money-split test, export |
| `web/` | static site; the model runs in the browser (`logic.js`) |
| `notebook/` | builds the Kaggle notebook from the same source (`build.py --run` also runs every cell) |
| `video/` | records the demo video by driving the real site |
| `tests/` | Python tests, plus Node tests that check the browser model against Python |

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m fundml.model --data synthetic   # or: --data real, with data/raw/train.csv from Kaggle
.venv/bin/python -m pytest -q tests && node --test tests/web.test.mjs
python3 -m http.server 8000 -d web                  # then open http://localhost:8000
```

Never commit `data/`: the competition data must not be redistributed.
