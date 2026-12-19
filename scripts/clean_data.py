"""Run the cleaning pipeline: raw CSV -> data/processed/*.csv + reports/cleaning_log.json."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vrv import data  # noqa: E402

if __name__ == "__main__":
    clean_all, lux, log = data.run_pipeline()
    data.save_outputs(clean_all, lux, log)
    summary = {k: v for k, v in log.items() if k != "removed_rows"}
    print(json.dumps(summary, indent=2))
    print("removed rows:", json.dumps(log["removed_rows"], indent=1))
