from src.db import get_connection

if __name__ == "__main__":
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("select current_database(), current_user")
            print("Supabase PostgreSQL connection successful:", cur.fetchone())
