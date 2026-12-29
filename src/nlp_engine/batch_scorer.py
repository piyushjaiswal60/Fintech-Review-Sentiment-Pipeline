"""Incremental/resumable scoring and safe in-place reprocessing.

Normal mode: process only reviews without a fact row.
Pilot mode: --reprocess --limit 100 updates the newest 100 reviews.
Full rebuild: --reprocess updates all existing fact rows in committed batches.
"""

import argparse
import logging
import os
from collections import Counter

import psycopg2.extras

from src.db import get_connection
from src.nlp_engine.sentiment_model import NLPProcessor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


def _fetch_reviews(reprocess=False, limit=None):
    sql = """
        SELECT r.review_id, r.content
        FROM public.reviews r
    """
    params = []

    if not reprocess:
        sql += """
            LEFT JOIN public.fact_review_sentiment f
                ON f.review_id = r.review_id
            WHERE f.review_id IS NULL
        """

    sql += " ORDER BY r.at DESC NULLS LAST, r.review_id "
    if limit is not None:
        sql += " LIMIT %s"
        params.append(int(limit))

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchall()
    finally:
        conn.close()


def process_unscored_reviews(batch_size=None, reprocess=False, limit=None):
    batch_size = int(batch_size or os.getenv("NLP_BATCH_SIZE", "4"))
    if batch_size < 1:
        raise ValueError("NLP_BATCH_SIZE must be at least 1.")
    if limit is not None and int(limit) < 1:
        raise ValueError("--limit must be at least 1.")

    reviews = _fetch_reviews(reprocess=reprocess, limit=limit)
    if not reviews:
        logging.info("No reviews selected. The NLP backlog is empty.")
        return 0

    logging.info(
        "Selected %s reviews for %s.",
        len(reviews),
        "reprocessing" if reprocess else "new/unscored processing",
    )

    nlp = NLPProcessor()
    total_written = 0
    aspect_counts = Counter()
    sentiment_counts = Counter()
    conn = get_connection()

    try:
        for start in range(0, len(reviews), batch_size):
            batch = reviews[start:start + batch_size]
            values = []

            for review_id, content in batch:
                result = nlp.analyze_review(content)
                if result is None:
                    result = {
                        "aspect": "Overall Experience & Usability",
                        "sentiment_score": 0.0,
                        "sentiment_label": "NEUTRAL",
                        "aspect_confidence": 0.0,
                        "is_severity_high": False,
                        "review_length": 0,
                    }

                values.append((
                    review_id,
                    result["aspect"],
                    result["sentiment_score"],
                    result["sentiment_label"],
                    result["aspect_confidence"],
                    result["is_severity_high"],
                    result["review_length"],
                ))
                aspect_counts[result["aspect"]] += 1
                sentiment_counts[result["sentiment_label"]] += 1

            with conn.cursor() as cur:
                psycopg2.extras.execute_values(
                    cur,
                    """
                    INSERT INTO public.fact_review_sentiment
                        (review_id, aspect_name, sentiment_score, sentiment_label,
                         aspect_confidence, is_severity_high, review_length)
                    VALUES %s
                    ON CONFLICT (review_id) DO UPDATE SET
                        aspect_name = EXCLUDED.aspect_name,
                        sentiment_score = EXCLUDED.sentiment_score,
                        sentiment_label = EXCLUDED.sentiment_label,
                        aspect_confidence = EXCLUDED.aspect_confidence,
                        is_severity_high = EXCLUDED.is_severity_high,
                        review_length = EXCLUDED.review_length,
                        processed_at = NOW()
                    """,
                    values,
                    page_size=batch_size,
                )

            conn.commit()
            total_written += len(batch)
            logging.info(
                "Completed %s/%s reviews; batch size=%s.",
                min(start + len(batch), len(reviews)),
                len(reviews),
                len(batch),
            )

        logging.info("NLP processing finished. Rows inserted/updated: %s.", total_written)
        logging.info("Aspect distribution in this run: %s", dict(aspect_counts))
        logging.info("Sentiment distribution in this run: %s", dict(sentiment_counts))
        return total_written

    except Exception:
        conn.rollback()
        logging.exception(
            "NLP processing failed. Previously committed batches are safe; rerun the command to retry."
        )
        raise
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description="Score Google Pay reviews with NLP.")
    parser.add_argument(
        "--reprocess",
        action="store_true",
        help="Recompute and update existing fact rows instead of only scoring unscored reviews.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most N reviews; use with --reprocess for a pilot run.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override NLP_BATCH_SIZE (default: value from .env, usually 4).",
    )
    args = parser.parse_args()

    process_unscored_reviews(
        batch_size=args.batch_size,
        reprocess=args.reprocess,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
