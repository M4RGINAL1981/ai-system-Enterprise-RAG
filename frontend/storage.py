import os, sqlite3 
import pandas as pd

def init_db(db_path: str = "/data/rag_history.db"):
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
   
    con = sqlite3.connect(db_path)
    cur = con.cursor()

    cur.execute("""CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        requested_at TEXT,
        role TEXT,
        item_id TEXT,
        department TEXT,
        question TEXT,
        status TEXT,
        score REAL,
        decision TEXT,
        source TEXT,
        model_version TEXT,
        trace_id TEXT,
        server_ms REAL,
        client_ms REAL,
        error_code TEXT,
        operator_review TEXT)""")
    con.commit()
    con.close()

def save_record(row: dict, db_path: str = "/data/rag_history.db") -> int:
    cols = [
        "requested_at", "role", "item_id", "department", "question",
        "status", "score", "decision", "source", "model_version",
        "trace_id", "server_ms", "client_ms", "error_code", "operator_review",
    ]
    placeholders = ", ".join(["?"] * len(cols))
    values = [row.get(c) for c in cols]

    with sqlite3.connect(db_path) as con:
        cur = con.execute(f"INSERT INTO history ({', '.join(cols)}) VALUES ({placeholders})", values)
        return cur.lastrowid

def update_review(record_id: int, review: str, db_path: str = "/data/rag_history.db"):
    with sqlite3.connect(db_path) as con:
        con.execute("UPDATE history SET operator_review = ? WHERE id = ?", (review, record_id))
        

def load_history(limit: int = 100, db_path: str = "/data/rag_history.db") -> pd.DataFrame:
    with sqlite3.connect(db_path) as con:
        return pd.read_sql_query("SELECT * FROM history ORDER BY id DESC LIMIT ?", con, params=(limit,))

def clear_history(db_path: str = "/data/rag_history.db"):
    with sqlite3.connect(db_path) as con:
        con.execute("DELETE FROM history")