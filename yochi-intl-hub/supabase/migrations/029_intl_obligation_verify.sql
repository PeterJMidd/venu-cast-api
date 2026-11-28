-- Compliance deadlines verified against the official rules and our entities' own facts.
-- One run per market: the research agent checks each obligation (does it apply,
-- how often, the due-date rule, the next due date) with a source; each finding
-- waits for a person to accept it (re-dates the calendar) or keep the Hub's date.
alter table intl.obligations
  add column due_rule     text,          -- the rule in words, e.g. "15th of the 2nd month after the payment"
  add column verified_at  timestamptz,
  add column verified_by  text,
  add column source_url   text,
  add column source_quote text,
  add column entity_facts text;          -- e.g. "FYE 30 June (ACRA profile); GST quarterly (IRAS letter)"

create table intl.obligation_verifications (
  id           uuid primary key default gen_random_uuid(),
  market_id    uuid references intl.markets(id) on delete cascade,   -- null = group-wide obligations
  status       text not null default 'running' check (status in ('queued','running','done','failed')),
  findings     jsonb not null default '[]',  -- [{id, obligation_id, title, kind: match|difference|not_applicable|uncertain|new, hub, official, decision}]
  notes        text,
  error        text,
  created_by   uuid references intl.profiles(id),
  created_at   timestamptz not null default now(),
  started_at   timestamptz,
  finished_at  timestamptz
);
create index on intl.obligation_verifications(market_id, created_at desc);
alter table intl.obligation_verifications enable row level security;
create policy ov_read on intl.obligation_verifications for select
  using (intl.is_user() and (market_id is null or intl.can_see_market(market_id)));
grant select on intl.obligation_verifications to authenticated;
grant all on intl.obligation_verifications to service_role;
