-- Keeping the Hub in step with SharePoint "1.International Confidential" (incl. the
-- Signed Agreements Tracker): a daily inventory of every file, and an AI review of each
-- new or changed file that files it in the Documents register and proposes Hub updates
-- (obligations, actions, issues, fee checks, market details, contacts, knowledge) for a
-- person to accept in Decisions.
create table intl.source_files (
  item_id       text primary key,              -- Graph drive item id
  path          text not null,                 -- relative to 1.International Confidential
  name          text not null,
  top_folder    text,
  market_id     uuid references intl.markets(id) on delete set null,
  size          bigint,
  ctag          text,                          -- content tag: changes when the content changes
  modified_at   timestamptz,
  modified_by   text,
  web_url       text,
  first_seen    timestamptz not null default now(),
  changed_at    timestamptz,                   -- when the Hub noticed a content change
  review_status text not null default 'baseline'
                check (review_status in ('baseline','new','changed','queued','reviewing','reviewed','skipped','failed')),
  priority      int not null default 50,       -- lower = sooner
  reviewed_at   timestamptz,
  review_id     uuid,
  document_id   uuid references intl.documents(id) on delete set null,
  error         text,
  deleted_at    timestamptz
);
create index on intl.source_files (review_status, priority);
alter table intl.source_files enable row level security;
create policy sf_read on intl.source_files for select using (intl.is_user() and (market_id is null or intl.can_see_market(market_id)));
grant select on intl.source_files to authenticated;
grant all on intl.source_files to service_role;

create table intl.source_reviews (
  id          uuid primary key default gen_random_uuid(),
  item_id     text not null references intl.source_files(item_id) on delete cascade,
  market_id   uuid references intl.markets(id) on delete set null,
  file_name   text not null,
  web_url     text,
  summary     text,
  findings    jsonb not null default '[]',   -- [{id, kind, title, detail, evidence, due, frequency, severity, field, value, decision}]
  created_at  timestamptz not null default now()
);
create index on intl.source_reviews (created_at desc);
alter table intl.source_reviews enable row level security;
create policy sr_read on intl.source_reviews for select using (intl.is_user() and (market_id is null or intl.can_see_market(market_id)));
grant select on intl.source_reviews to authenticated;
grant all on intl.source_reviews to service_role;

create table intl.source_runs (
  id          uuid primary key default gen_random_uuid(),
  started_at  timestamptz not null default now(),
  finished_at timestamptz,
  files       int, new_files int, changed int, removed int, error text
);
alter table intl.source_runs enable row level security;
create policy srun_read on intl.source_runs for select using (intl.is_user());
grant select on intl.source_runs to authenticated;
grant all on intl.source_runs to service_role;
