-- Hub health: every scheduled job records each run (ok or not), so a job that silently stops - or keeps failing -
-- shows on the Health page and in the 7am update. sync_log stays the detailed history; this is one row per job.
create table intl.job_heartbeats (
  job          text primary key,
  cadence_min  int not null,                 -- how often it should run
  last_start   timestamptz,
  last_finish  timestamptz,
  last_ok      boolean,
  last_error   text,
  last_stats   jsonb,
  last_ok_at   timestamptz,
  runs         int not null default 0,
  failures     int not null default 0,       -- consecutive failures
  updated_at   timestamptz not null default now()
);
alter table intl.job_heartbeats enable row level security;
create policy jh_read on intl.job_heartbeats for select using (intl.is_admin());
grant select on intl.job_heartbeats to authenticated;
grant all on intl.job_heartbeats to service_role;
