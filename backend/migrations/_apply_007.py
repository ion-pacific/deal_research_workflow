"""One-shot apply for 007_logs_ai_usage.sql. Reads DATABASE_URL from the
deal_cloud_enhancer .env file (same pattern as _apply_006.py). Idempotent.

Usage:
    python _apply_007.py
"""
import os
from pathlib import Path

import psycopg2
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
# Walk up so this also works from a git worktree.
for parent in ROOT.parents:
    if (parent / "deal_cloud_enhancer" / ".env").exists():
        load_dotenv(parent / "deal_cloud_enhancer" / ".env")
        break

sql = (ROOT / "007_logs_ai_usage.sql").read_text(encoding="utf-8")

conn = psycopg2.connect(os.environ["DATABASE_URL"])
try:
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()
    print("MIGRATION APPLIED")
    with conn.cursor() as cur:
        cur.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'logs' ORDER BY 1"
        )
        print([r[0] for r in cur.fetchall()])
finally:
    conn.close()
