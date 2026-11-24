"""Write models/<model_id>.stats.json: what a model's training inputs looked
like, for the drift metrics (psi_<input>). seed_models reads it into
model_versions.training_stats.

A real model's statistics should come from MLModel with the model, for the one
wrist it was trained on. The demo models have no training data, so this makes a
stand-in from an MLModel training table (Data_Pipeline/data/processed/
hourly_features.csv), with both wrists' hours pooled. The file stays out of git
with the model files, because it is worked out from the dataset.

Usage:
    python -m scripts.make_training_stats ../MLModel/Data_Pipeline/data/processed/hourly_features.csv \\
        parkinsons-risk-demo-v1 parkinsons-risk-demo-v2
"""
import csv
import json
import sys
from pathlib import Path

from app.model_metrics import training_stats
from app.phone_models import MODELS_DIR, WRIST_FEATURES

if len(sys.argv) < 3:
    sys.exit("Usage: python -m scripts.make_training_stats <hourly_features.csv> <model_id> [<model_id> ...]")
table, model_ids = Path(sys.argv[1]), sys.argv[2:]

# Each wrist with usable data is one wrist-hour, as the phone model reads one wrist
columns = {name: [] for name in WRIST_FEATURES}
with table.open(newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        for wrist in ("L", "R"):
            # Only a wrist the pipeline marked ok for that hour. An hour with one
            # wrist missing still gives the other.
            if row.get(f"{wrist}_status") != "ok":
                continue
            for name in WRIST_FEATURES:
                value = row.get(f"{wrist}_{name}")
                # An empty cell is a missing value; training_stats leaves it out,
                # as it does NaN and infinity
                columns[name].append(float(value) if value else None)

stats = training_stats(columns, f"{table.name}, both wrists pooled (a stand-in for the demo models)")
# The same statistics go to every model named, since the demo versions read the
# same 7 inputs. Run seed_models afterwards: it fills in training_stats only for
# registered models that have none, so a model that already has statistics keeps
# its old ones even after this file changes.
MODELS_DIR.mkdir(exist_ok=True)
for model_id in model_ids:
    path = MODELS_DIR / f"{model_id}.stats.json"
    path.write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")
    print(f"{path}: {stats['rows']} wrist-hours, {len(stats['features'])} inputs")
