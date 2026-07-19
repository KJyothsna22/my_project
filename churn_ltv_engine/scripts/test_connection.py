"""
test_connection.py — Verify Supabase PostgreSQL connection.

Usage:
    python scripts/test_connection.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.database.connection import test_connection, engine
from sqlalchemy import inspect


def main():
    print("\n" + "=" * 55)
    print("  Testing Supabase Connection")
    print("=" * 55)
    print(f"\n  Host : aws-0-ap-southeast-1.pooler.supabase.com:6543")
    print(f"  User : postgres.xozbrmbkgxvcnwsyupnz")
    print(f"  DB   : postgres")
    print(f"  SSL  : required\n")

    print("  Connecting ...", end=" ", flush=True)
    ok = test_connection()

    if ok:
        print("[OK]  Connected!\n")
        inspector = inspect(engine)
        tables = inspector.get_table_names()
        if tables:
            print(f"  Existing tables: {', '.join(tables)}")
        else:
            print("  No tables yet -- run: python scripts/setup_db.py")
    else:
        print("[FAIL] Check your .env DATABASE_URL.")
        sys.exit(1)


if __name__ == "__main__":
    main()
