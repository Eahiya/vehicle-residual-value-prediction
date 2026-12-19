"""Run every sql/*.sql query with DuckDB on the processed data; save results to reports/sql/."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import duckdb  # noqa: E402

from vrv import config as C  # noqa: E402


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"CREATE VIEW luxury AS SELECT * FROM read_csv_auto('{C.LUXURY_CLEAN.as_posix()}')")
    con.execute(f"CREATE VIEW all_cars AS SELECT * FROM read_csv_auto('{C.ALL_CLEAN.as_posix()}')")
    return con


if __name__ == "__main__":
    out = C.REPORTS / "sql"
    out.mkdir(parents=True, exist_ok=True)
    con = connect()
    for f in sorted((ROOT / "sql").glob("*.sql")):
        df = con.execute(f.read_text()).df()
        df.to_csv(out / f"{f.stem}.csv", index=False)
        print(f"\n== {f.stem} ({len(df)} rows)\n{df.to_string(index=False)}")
