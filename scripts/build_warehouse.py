import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import duckdb
from src.warehouse import load_sources, order_fact, warehouse_tables, ROOT


def main():
    sources = load_sources()
    tables = warehouse_tables(sources, order_fact(sources))
    path = ROOT / 'data/processed/warehouse.duckdb'
    path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(path)) as db:
        for name, frame in tables.items():
            db.register('input_frame', frame)
            db.execute(f'CREATE OR REPLACE TABLE {name} AS SELECT * FROM input_frame')
            db.unregister('input_frame')
    print(f'{len(tables)} tables written to {path}')

if __name__ == '__main__':
    main()
