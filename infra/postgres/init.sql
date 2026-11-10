-- Serving tables of the dashboard (docs/04-he-thong.md §5). Delta Lake keeps the full history.
CREATE DATABASE airflow;

CREATE TABLE sessions (
    session_id   text PRIMARY KEY,
    channel_code text,
    group_name   text,
    title        text,
    started_ms   bigint,
    last_ms      bigint,
    ended        boolean NOT NULL DEFAULT false
);

CREATE TABLE claims (
    claim_id      text PRIMARY KEY,
    session_id    text NOT NULL,
    utterance_id  text NOT NULL,
    start_ms      bigint NOT NULL,
    end_ms        bigint NOT NULL,
    text          text NOT NULL,
    aspect        text NOT NULL,
    risk          text NOT NULL,
    risk_score    double precision,
    product       text,
    product_score double precision,
    pinned        text,
    rules         text[] NOT NULL DEFAULT '{}',
    basis         text[] NOT NULL DEFAULT '{}',
    emitted_ms    bigint,
    transcribed_ms bigint,
    claimed_ms    bigint,
    judged_ms     bigint,
    vision        text  -- the VLM's reading of the frame (T3), a code or NONE, when the tracker was unsure
);
CREATE INDEX claims_session ON claims (session_id, start_ms);

CREATE TABLE alerts (
    alert_id     text PRIMARY KEY,
    kind         text NOT NULL,
    session_id   text NOT NULL,
    product      text,
    risk         text,
    claim_ids    text[] NOT NULL,
    texts        text[] NOT NULL,
    rules        text[] NOT NULL DEFAULT '{}',
    basis        text[] NOT NULL DEFAULT '{}',
    utterance_id text,
    start_ms     bigint,
    end_ms       bigint,
    emitted_ms   bigint,
    created_ms   bigint,
    vision       text,
    status       text NOT NULL DEFAULT 'open',  -- open, confirmed, dismissed
    reviewed_at  timestamptz,
    note         text
);
CREATE INDEX alerts_open ON alerts (status, created_ms DESC);

-- Its own table: an assessment can arrive before the sink has written its alert.
CREATE TABLE assessments (
    alert_id    text PRIMARY KEY,
    risk        text,
    reason      text,  -- unreviewed draft
    reviewed_reason text,  -- the reviewed reason of the closest claim of the same level
    reviewed_claim  text,
    source      text,  -- how the explanation was made: precedent, on_request (no draft asked yet), pending (LLM draft
                       -- queued), llm, template
    t2_risk     text,
    vote_risk   text,
    agree       boolean,
    articles    jsonb NOT NULL DEFAULT '[]',
    precedents  jsonb NOT NULL DEFAULT '[]',
    emitted_ms  bigint,
    assessed_ms bigint,  -- level, articles and precedents sent
    drafted_ms  bigint,  -- the LLM's sentence (or the template) sent
    requested_ms bigint  -- a moderator asked for the sentence (DRAFT_MODE=on_demand)
);

CREATE TABLE keyframes (
    session_id text NOT NULL,
    t_ms       bigint NOT NULL,
    image_path text NOT NULL,
    PRIMARY KEY (session_id, t_ms)
);

-- T5 viewer signals: one row per comment (comment text, never the author).
CREATE TABLE signals (
    comment_id  text PRIMARY KEY,
    session_id  text NOT NULL,
    t_ms        bigint NOT NULL,
    text        text,
    intent      text NOT NULL,
    product     text,
    emitted_ms  bigint,
    signaled_ms bigint
);
CREATE INDEX signals_session ON signals (session_id, t_ms);
