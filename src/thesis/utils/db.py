"""Generic sqlite helpers (save/load a DataFrame as a table), shared across datasets.

This is the index pattern every dataset pipeline uses: preprocess -> sqlite
index (index.db) -> torch Dataset over the index (see thesis.utils.dataset).
"""

import sqlite3
from pathlib import Path
from typing import Literal

import pandas as pd


def save_db(
    df: pd.DataFrame,
    db_path: Path | str,
    table: str,
    if_exists: Literal["fail", "replace", "append"] = "replace",
    index: bool = False,
    verbose: bool = False,
) -> None:
    """Save DataFrame to sqlite3 db as specified table.
    NOTE : default behaviour is to replace the table if it exists."""
    if len(df.columns) == 0:
        print(f"Cannot save empty df ->\n{df}")
        return

    with sqlite3.connect(str(db_path)) as conn:
        df.to_sql(table, conn, if_exists=if_exists, index=index)
    if verbose:
        print(df)
        print(df.columns)
        print(f"Saved to => {table} => {db_path}")


def load_db(
    db_path: Path | str,
    table: str,
    verbose: bool = False,
    where: str | None = None,
) -> pd.DataFrame:
    """Read sqlite3 db, return rows from the table, optionally filtered by a SQL
    `where` clause (without the WHERE keyword), e.g. `where="split = 'val'"`."""
    query = f"SELECT * from '{table}'" + (f" WHERE {where}" if where else "")
    with sqlite3.connect(str(db_path)) as conn:
        df = pd.read_sql_query(query, conn)
    if verbose:
        print(df)
        print(df.columns)
    return df
