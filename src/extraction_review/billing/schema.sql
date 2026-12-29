CREATE SCHEMA IF NOT EXISTS credit_meter;
CREATE TABLE IF NOT EXISTS credit_meter.rates (
    operation text PRIMARY KEY,
    credits_per_page bigint NOT NULL CHECK (credits_per_page >= 0),
    revision bigint NOT NULL DEFAULT 1,
    updated_at timestamptz NOT NULL DEFAULT now()
);
INSERT INTO credit_meter.rates(operation, credits_per_page) VALUES
 ('parsing',1),('extraction',1),('split',1),('scrutiny',1),
 ('template_generation',1),('translation',1),('typed_copy',1)
ON CONFLICT DO NOTHING;
CREATE TABLE IF NOT EXISTS credit_meter.wallets (
    id uuid PRIMARY KEY,
    organization_id text NOT NULL,
    owner_type text NOT NULL CHECK (owner_type IN ('user','team')),
    owner_id text NOT NULL,
    balance bigint NOT NULL DEFAULT 0 CHECK (balance >= 0),
    reserved bigint NOT NULL DEFAULT 0 CHECK (reserved >= 0 AND reserved <= balance),
    UNIQUE (organization_id, owner_type, owner_id)
);
CREATE TABLE IF NOT EXISTS credit_meter.usage (
    id uuid PRIMARY KEY,
    wallet_id uuid NOT NULL REFERENCES credit_meter.wallets(id),
    organization_id text NOT NULL,
    user_id text NOT NULL,
    team_id text,
    job_id text NOT NULL,
    operation text NOT NULL REFERENCES credit_meter.rates(operation),
    resource_id text NOT NULL,
    pages bigint NOT NULL CHECK (pages > 0),
    credits_per_page bigint NOT NULL CHECK (credits_per_page >= 0),
    rate_revision bigint NOT NULL,
    credits bigint NOT NULL CHECK (credits = pages * credits_per_page),
    status text NOT NULL CHECK (status IN ('reserved','consumed','released')),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (organization_id, job_id, operation, resource_id)
);
CREATE INDEX IF NOT EXISTS usage_user ON credit_meter.usage(organization_id,user_id,created_at DESC);
CREATE INDEX IF NOT EXISTS usage_team ON credit_meter.usage(organization_id,team_id,created_at DESC);
CREATE TABLE IF NOT EXISTS credit_meter.ledger (
    id uuid PRIMARY KEY,
    wallet_id uuid NOT NULL REFERENCES credit_meter.wallets(id),
    usage_id uuid REFERENCES credit_meter.usage(id),
    delta bigint NOT NULL,
    balance_after bigint NOT NULL,
    reference text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE(wallet_id, reference)
);
