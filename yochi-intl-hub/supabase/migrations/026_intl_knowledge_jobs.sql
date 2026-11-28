-- Playbooks written by the research agent on request: one job per topic.
create table intl.knowledge_jobs (
  id           uuid primary key default gen_random_uuid(),
  topic        text not null,
  country      text,
  market_id    uuid references intl.markets(id) on delete set null,
  status       text not null default 'running' check (status in ('queued','running','done','failed')),
  knowledge_id uuid references intl.knowledge(id) on delete set null,
  error        text,
  created_by   uuid references intl.profiles(id),
  created_at   timestamptz not null default now(),
  finished_at  timestamptz
);
alter table intl.knowledge_jobs enable row level security;
create policy kj_read on intl.knowledge_jobs for select using (intl.is_user());
grant select on intl.knowledge_jobs to authenticated;
grant all on intl.knowledge_jobs to service_role;
alter table intl.knowledge_jobs add column started_at timestamptz, add column attempts int not null default 0;
