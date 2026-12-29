create table if not exists public.reviews (
    review_id text primary key,
    user_name text,
    content text not null,
    score smallint check (score between 1 and 5),
    at timestamptz,
    app_version text,
    thumbs_up_count integer not null default 0,
    reply_content text,
    replied_at timestamptz,
    created_at timestamptz not null default now()
);
create table if not exists public.fact_review_sentiment (
    review_id text primary key references public.reviews(review_id) on delete cascade,
    aspect_name text not null,
    sentiment_score double precision not null,
    sentiment_label text not null check (sentiment_label in ('POSITIVE','NEGATIVE','NEUTRAL')),
    aspect_confidence double precision not null,
    is_severity_high boolean not null default false,
    review_length integer not null default 0,
    processed_at timestamptz not null default now()
);
create index if not exists idx_reviews_at on public.reviews(at);
create index if not exists idx_fact_aspect on public.fact_review_sentiment(aspect_name);
create index if not exists idx_fact_severity on public.fact_review_sentiment(is_severity_high);
