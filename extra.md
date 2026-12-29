Test Supabase connection:
python test_db.py

Test the NLP models:
python -m src.nlp_engine.test_review

Run the complete pipeline:
python -m src.run_pipeline

Verify the results:
python -m src.check_db_status

Increase the dataset:
python -m src.bulk_backfill --count 5000