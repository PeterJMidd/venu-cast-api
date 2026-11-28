-- "Do it" for every open action: a batch queues one execute run per action;
-- a worker runs a few at a time. The agent only prepares (drafts, documents,
-- follow-ups) - it never sends email.
create table intl.agent_batches (
  id          uuid primary key default gen_random_uuid(),
  mode        text not null default 'execute',
  total       int not null default 0,
  cancelled   boolean not null default false,
  created_by  uuid references intl.profiles(id),
  created_at  timestamptz not null default now()
);
alter table intl.agent_batches enable row level security;
create policy ab_read on intl.agent_batches for select using (intl.is_user());
grant select on intl.agent_batches to authenticated;
grant all on intl.agent_batches to service_role;

alter table intl.agent_runs add column batch_id uuid references intl.agent_batches(id) on delete set null;
alter table intl.agent_runs drop constraint agent_runs_status_check;
alter table intl.agent_runs add constraint agent_runs_status_check check (status in ('queued','running','done','failed'));
create index on intl.agent_runs(status, created_at) where status = 'queued';
