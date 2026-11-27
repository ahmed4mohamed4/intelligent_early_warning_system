
from pathlib import Path
import duckdb


SOURCE_DIR = Path ("data/processed/")
OUTPUT_DIR = Path ("data/parquet/")

con = duckdb.connect ()

csv_files = sorted (SOURCE_DIR.rglob ("*.csv"))
for csv_file in csv_files:
    relative_path = csv_file.relative_to (SOURCE_DIR)
    parquet_file = OUTPUT_DIR / relative_path.with_suffix (".parquet")

    if parquet_file.exists ():
        print (f"Skipping (already exists): {relative_path}")
        continue

    parquet_file.parent.mkdir (parents= True, exist_ok= True)

    print (f"Converting: {relative_path}")

    source = str (csv_file.resolve ()).replace ("'", "''")
    destination = str (parquet_file.resolve ()).replace ("'", "''")

    con.execute (f"""
        COPY (
            SELECT *
            FROM read_csv_auto(
                '{source}',
                sample_size = -1
            )
        )
        TO '{destination}'
        (FORMAT PARQUET, COMPRESSION ZSTD);
    """)

    print (f"Saved: {parquet_file}")

con.close ()
print (f"\nCompleted. Found {len (csv_files)} CSV files.")