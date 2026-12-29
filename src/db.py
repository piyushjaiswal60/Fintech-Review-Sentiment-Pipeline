import os
import psycopg2
from dotenv import load_dotenv

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

def get_connection():
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError("DATABASE_URL missing. Copy .env.example to .env and add your Supabase Session Pooler URI.")
    try:
        return psycopg2.connect(url, sslmode=os.getenv("DB_SSLMODE", "require"), connect_timeout=20)
    except Exception as exc:
        raise RuntimeError("Supabase connection failed. Verify the Session Pooler URI, password, host and port.") from exc
