import argparse
import json
from pathlib import Path
from src.ingestion.playstore_scraper import fetch_reviews
from src.ingestion.db_loader import load_reviews
from src.nlp_engine.batch_scorer import process_unscored_reviews

def main():
    parser = argparse.ArgumentParser(description="Fetch and score a larger Google Pay review batch.")
    parser.add_argument("--count", type=int, default=500)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    reviews = fetch_reviews("com.google.android.apps.nbu.paisa.user", review_count=args.count)
    if not reviews:
        raise SystemExit("No reviews fetched.")
    backup = Path("data") / f"backup_{len(reviews)}_reviews.json"
    backup.parent.mkdir(parents=True, exist_ok=True)
    backup.write_text(json.dumps(reviews, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("Backup:", backup)
    print("New raw rows:", load_reviews(reviews))
    print("NLP rows processed:", process_unscored_reviews())

if __name__ == "__main__":
    main()
