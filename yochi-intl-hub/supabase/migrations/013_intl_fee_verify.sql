-- Fee terms verified against the executed agreements: one run per market,
-- with each finding (match / difference / new term) awaiting a decision.
create table intl.fee_verifications (
  id            uuid primary key default gen_random_uuid(),
  market_id     uuid not null references intl.markets(id) on delete cascade,
  status        text not null default 'running' check (status in ('running','done','failed')),
  document_title text,
  document_url  text,
  executed      boolean,                     -- false = only drafts / unsigned found
  findings      jsonb not null default '[]', -- [{id, fee_type, kind: match|difference|new|missing, hub, agreement, clause, quote, decision}]
  notes         text,
  error         text,
  created_by    uuid references intl.profiles(id),
  created_at    timestamptz not null default now(),
  finished_at   timestamptz
);
create index on intl.fee_verifications(market_id, created_at desc);
alter table intl.fee_verifications enable row level security;
create policy fv_read on intl.fee_verifications for select using (intl.can_see_market(market_id));
grant select on intl.fee_verifications to authenticated;
grant all on intl.fee_verifications to service_role;

alter table intl.fee_terms add column source_url text, add column source_quote text, add column verified_at timestamptz;
