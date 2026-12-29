import csv
import logging
import os
from google_play_scraper import Sort, reviews

logging.basicConfig(level=logging.INFO, format='\n%(asctime)s - EXPORTER - %(message)s')

def export_reviews_to_csv(app_package="com.google.android.apps.nbu.paisa.user", count=200, output_file="sample_reviews1.csv"):
    """Fetches app reviews and exports them to a CSV file."""
    logging.info(f"Fetching {count} latest reviews for {app_package}...")
    
    try:
        # Fetch reviews from the Google Play Store
        raw_reviews, _ = reviews(
            app_package,
            lang='en',
            country='in',
            sort=Sort.NEWEST,
            count=count
        )
        
        if not raw_reviews:
            logging.warning("No reviews found.")
            return

        logging.info(f"Successfully fetched {len(raw_reviews)} reviews. Writing to CSV...")

        # Define the exact headers based on our updated schema
        headers = [
            'reviewId', 'userName', 'content', 'score', 'at', 
            'appVersion', 'thumbsUpCount', 'replyContent', 'repliedAt'
        ]

        # Ensure output directory exists (if you want to save it inside a specific folder)
        os.makedirs("data", exist_ok=True)
        filepath = os.path.join("data", output_file)

        # Write to CSV
        with open(filepath, mode='w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=headers)
            writer.writeheader()
            
            for review in raw_reviews:
                # Map the raw review data to our schema, handling missing fields gracefully
                writer.writerow({
                    'reviewId': review.get('reviewId'),
                    'userName': review.get('userName'),
                    'content': review.get('content'),
                    'score': review.get('score'),
                    'at': review.get('at'),
                    # Match the robust version logic from playstore_scraper.py
                    'appVersion': review.get('appVersion') or review.get('reviewCreatedVersion', 'Unknown'),
                    'thumbsUpCount': review.get('thumbsUpCount', 0),
                    'replyContent': review.get('replyContent'),
                    'repliedAt': review.get('repliedAt')
                })
                
        logging.info(f"SUCCESS: Exported reviews to {filepath}")

    except Exception as e:
        logging.error(f"Failed to export reviews: {e}")

if __name__ == "__main__":
    # You can change the count here if you want a larger sample size
    export_reviews_to_csv(count=200)