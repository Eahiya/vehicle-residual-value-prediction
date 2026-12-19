"""Assign luxury rows to train/validation/calibration/test and save the assignment."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from vrv import config as C  # noqa: E402
from vrv.split import assign_splits  # noqa: E402

if __name__ == "__main__":
    lux = pd.read_csv(C.LUXURY_CLEAN)
    lux["split"] = assign_splits(lux).values
    lux.to_csv(C.SPLITS_CSV, index=False)
    sizes = lux["split"].value_counts().to_dict()
    (C.REPORTS / "split_sizes.json").write_text(json.dumps(sizes, indent=2))
    print(sizes)
    print(pd.crosstab(lux["brand"], lux["split"]))
