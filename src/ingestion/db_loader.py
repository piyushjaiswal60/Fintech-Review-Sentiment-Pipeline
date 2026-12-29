"""Idempotent review ingestion into Supabase PostgreSQL."""
import logging
import psycopg2.extras

from src.db import get_connection

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


def load_reviews(reviews):
    """Insert only previously unseen Google Play review IDs.

    The primary key on public.reviews.review_id plus ON CONFLICT DO NOTHING
    makes repeated pipeline runs safe. The return value is the exact number
    of rows inserted, including when the input contains more than 100 rows.
    """
    if not reviews:
        logging.info("No reviews supplied for insertion.")
        return 0

    rows = []
    for review in reviews:
        review_id = review.get("reviewId")
        content = review.get("content")
        if not review_id or not content:
            logging.warning("Skipping review without reviewId or content.")
            continue

        rows.append((
            review_id,
            review.get("userName"),
            content,
            review.get("score"),
            review.get("at"),
            review.get("appVersion"),
            review.get("thumbsUpCount", 0) or 0,
            review.get("replyContent"),
            review.get("repliedAt"),
        ))

    if not rows:
        logging.info("No valid reviews to insert.")
        return 0

    query = """
        INSERT INTO public.reviews
            (review_id, user_name, content, score, at, app_version,
             thumbs_up_count, reply_content, replied_at)
        VALUES %s
        ON CONFLICT (review_id) DO NOTHING
        RETURNING review_id
    """

    # fetch=True collects RETURNING rows across execute_values pages.
    # This avoids relying on cursor.rowcount, which only reports the last page
    # when execute_values executes multiple pages.
    with get_connection() as conn:
        with conn.cursor() as cur:
            inserted_rows = psycopg2.extras.execute_values(
                cur,
                query,
                rows,
                page_size=100,
                fetch=True,
            )

    inserted_count = len(inserted_rows)
    duplicate_count = len(rows) - inserted_count
    logging.info(
        "Review ingestion complete: %s inserted, %s already existed/skipped.",
        inserted_count,
        duplicate_count,
    )
    return inserted_count
