from src.db import get_connection

def main():
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM public.reviews")
            raw_count = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM public.fact_review_sentiment")
            scored_count = cur.fetchone()[0]
            cur.execute("SELECT aspect_name, COUNT(*) FROM public.fact_review_sentiment GROUP BY aspect_name ORDER BY COUNT(*) DESC")
            aspects = cur.fetchall()
    print("\nSUPABASE PIPELINE STATUS")
    print(f"Raw reviews    : {raw_count}")
    print(f"Scored reviews : {scored_count}")
    print(f"Awaiting NLP   : {raw_count-scored_count}")
    print("\nAspect distribution:")
    for name, count in aspects:
        print(f"{name}: {count}")

if __name__ == "__main__":
    main()
