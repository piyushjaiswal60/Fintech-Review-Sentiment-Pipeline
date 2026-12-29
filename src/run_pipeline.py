"""End-to-end Google Pay review ETL runner."""
import logging
import os

from src.ingestion.playstore_scraper import fetch_reviews
from src.ingestion.db_loader import load_reviews
from src.nlp_engine.batch_scorer import process_unscored_reviews

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - PIPELINE - %(levelname)s - %(message)s",
)


def main():
    app_id = os.getenv("PLAY_STORE_APP_ID", "com.google.android.apps.nbu.paisa.user")
    review_count = int(os.getenv("REVIEW_COUNT", "50"))

    logging.info("Fetching up to %s latest reviews for %s.", review_count, app_id)
    reviews = fetch_reviews(app_id, review_count=review_count)

    if reviews:
        inserted = load_reviews(reviews)
        logging.info(
            "Ingestion finished: %s new reviews inserted; duplicates were skipped.",
            inserted,
        )
    else:
        logging.warning("No new reviews were fetched. Continuing to process any existing backlog.")

    # Always run the scorer, even when scraping returns no new reviews.
    # It will process only rows missing from fact_review_sentiment.
    processed = process_unscored_reviews()
    logging.info("Pipeline complete. New sentiment rows inserted: %s.", processed)


if __name__ == "__main__":
    main()
