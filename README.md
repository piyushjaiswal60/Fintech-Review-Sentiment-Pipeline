# Fintech Review Sentiment Pipeline

Fetches Google Pay Play Store reviews, stores raw data in Supabase PostgreSQL, classifies each review into an aspect, and writes sentiment results to a fact table.

## Requirements
- Windows 10/11, Python 3.10 64-bit
- Supabase project
- Internet connection (Play Store requests and first-time Hugging Face model download)

## A. Configure Supabase
1. Create a project at https://supabase.com.
2. In the project dashboard, open **Connect** and select **Session pooler**. Copy its PostgreSQL connection URI. For a local Windows Python app, this is a practical choice where a direct connection may require IPv6.
3. Replace the password placeholder in the URI with your database password. URL-encode special characters in the password (`@` becomes `%40`, `#` becomes `%23`, `/` becomes `%2F`).
4. Open **SQL Editor** in Supabase and run all of `schema.sql`. This creates `public.reviews` and `public.fact_review_sentiment`.
5. Copy `.env.example` to `.env` in the project root and set `DATABASE_URL` to your Session Pooler URI. Keep `DB_SSLMODE=require`.
6. Keep `.env` private. Never commit it or share your database password/service-role key.

Example URI shape only:
`postgresql://postgres.PROJECT_REF:PASSWORD@aws-0-REGION.pooler.supabase.com:5432/postgres`

## B. Install on Windows
Open PowerShell in the extracted project folder (the folder containing `requirements.txt`).

Check Python:
```powershell
py -3.10 --version
```
Create and activate the environment:
```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
```
If activation is blocked:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```
Install packages:
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cpu
```
The last command installs the CPU-only PyTorch build. It is suitable for an initial laptop run; it may take a while to download.

## C. Configure `.env`
```powershell
Copy-Item .env.example .env
notepad .env
```
Paste your actual Supabase Session Pooler URI after `DATABASE_URL=`. Do not paste it into chat or GitHub.

## D. Run in this exact order
All commands are from the project root with `.venv` activated.

1. Test Supabase:
```powershell
python test_db.py
```
Expected: `Supabase PostgreSQL connection successful`.

2. Run the pipeline:
```powershell
python -m src.run_pipeline
```
Default is 50 reviews. On first run, the two Hugging Face models download. The zero-shot aspect model is CPU-intensive; the first NLP processing may take several minutes.

3. Check counts:
```powershell
python -m src.check_db_status
```

Run the pipeline again using the same command. Existing review IDs are ignored, and already-scored reviews are skipped.

## E. Increase the data volume
Start with 50 reviews. When successful, edit `REVIEW_COUNT=200` in `.env`, then run again. For a larger batch:
```powershell
python -m src.bulk_backfill --count 500
```
Do not start with 5,000 on a laptop: CPU zero-shot classification can be slow. `NLP_BATCH_SIZE=4` is a conservative starting point; reduce to 1 or 2 if memory is limited.

## F. Inspect the Supabase data
In Supabase **Table Editor**, open:
- `public.reviews` — raw Play Store review data
- `public.fact_review_sentiment` — sentiment and aspect predictions

Example SQL:
```sql
select count(*) from public.reviews;
select count(*) from public.fact_review_sentiment;
select aspect_name, sentiment_label, count(*)
from public.fact_review_sentiment
group by aspect_name, sentiment_label
order by aspect_name, sentiment_label;
```

## Troubleshooting
- `DATABASE_URL missing`: ensure the file is named exactly `.env` and is in the project root.
- `password authentication failed`: reset/check the Supabase database password and update the URI.
- Hostname resolution or timeout: recopy the Session Pooler URI from Supabase Connect; check internet/firewall.
- `relation reviews does not exist`: run `schema.sql` in Supabase SQL Editor.
- `ModuleNotFoundError`: activate `.venv`, confirm terminal is at project root, and run `pip install -r requirements.txt`.
- PowerShell activation blocked: use the execution-policy commands above.
- Slow NLP: first run downloads model files; reduce `REVIEW_COUNT` and `NLP_BATCH_SIZE`.

## Important notes
- Apache Airflow has been removed from the local Windows requirements. The original DAG contained `/path/to/project` placeholders and was not a runnable local setup.
- This is a sentiment analytics pipeline, not a fraud detector or payment-risk decision system. Review model outputs before drawing business conclusions.
