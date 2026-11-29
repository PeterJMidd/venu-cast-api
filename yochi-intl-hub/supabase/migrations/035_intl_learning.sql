-- Learning loop: each morning the Hub reads what people did with its output (plans rewritten, drafts
-- discarded, email proposals dismissed or adjusted, document/compliance findings accepted or set aside)
-- and keeps "house rules" that every later plan, draft, email triage and document review follows.

create table intl.learned_rules (
  id           uuid primary key default gen_random_uuid(),
  scope        text not null check (scope in ('plans','drafts','email_triage','documents','compliance','general')),
  market_id    uuid references intl.markets(id) on delete cascade,      -- null = every market
  stream       text references intl.streams(code),                      -- null = every stream
  rule         text not null,
  evidence     text,                                                     -- what people did that taught it
  signals      int not null default 1,                                   -- times the behaviour was seen
  status       text not null default 'active' check (status in ('active','retired')),
  source       text not null default 'learned' check (source in ('learned','person')),
  last_seen_at timestamptz not null default now(),
  changed_by   uuid references intl.profiles(id),
  created_at   timestamptz not null default now(),
  updated_at   timestamptz not null default now()
);
create index on intl.learned_rules(status, scope);

create table intl.learning_runs (
  id          uuid primary key default gen_random_uuid(),
  started_at  timestamptz not null default now(),
  finished_at timestamptz,
  signals     jsonb,          -- counts by kind
  new_rules   int not null default 0,
  reinforced  int not null default 0,
  retired     int not null default 0,
  task_notes  int not null default 0,
  summary     text,
  error       text
);

-- learned task notes are told apart from notes a person wrote
alter table intl.action_guidance add column if not exists source text not null default 'person' check (source in ('person','learned'));

-- when a draft was used or discarded (the learning loop reads the last day's)
alter table intl.email_drafts add column if not exists decided_at timestamptz;
create or replace function intl.draft_decided() returns trigger language plpgsql as $$
begin
  if new.status is distinct from old.status and new.status in ('used','discarded') then new.decided_at := now(); end if;
  return new;
end $$;
drop trigger if exists email_drafts_decided on intl.email_drafts;
create trigger email_drafts_decided before update on intl.email_drafts for each row execute function intl.draft_decided();

alter table intl.learned_rules enable row level security;
alter table intl.learning_runs enable row level security;
create policy lr_read on intl.learned_rules for select using (intl.is_admin());
create policy lr_update on intl.learned_rules for update using (intl.is_admin());
create policy lr_insert on intl.learned_rules for insert with check (intl.is_admin());
create policy lrun_read on intl.learning_runs for select using (intl.is_admin());
grant select, insert, update on intl.learned_rules to authenticated;
grant select on intl.learning_runs to authenticated;
