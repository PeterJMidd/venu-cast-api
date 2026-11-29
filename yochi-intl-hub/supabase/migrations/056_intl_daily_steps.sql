-- The morning job's heavy work as a queue of steps. One request has an 800-second limit, and the AI steps (learning,
-- tidy-ups, proposal fold + stale check, document fold, recommendations, plan refreshes, reviews) together take longer,
-- so the morning job plans the day's steps and /api/cron/steps works through them one at a time, in order.
create table intl.daily_steps (
  id           bigserial primary key,
  run_date     date not null,                -- the Melbourne day the steps belong to
  seq          int not null,                 -- run order
  step         text not null,                -- e.g. 'learning', 'review:<market id>'
  status       text not null default 'pending' check (status in ('pending', 'running', 'done', 'failed', 'skipped')),
  attempts     int not null default 0,
  started_at   timestamptz,
  finished_at  timestamptz,
  error        text,
  stats        jsonb,
  created_at   timestamptz not null default now(),
  unique (run_date, step)
);
create index daily_steps_pending on intl.daily_steps (status, run_date, seq);
alter table intl.daily_steps enable row level security;
create policy ds_read on intl.daily_steps for select using (intl.is_admin());
grant select on intl.daily_steps to authenticated;
grant all on intl.daily_steps to service_role;
grant usage, select on sequence intl.daily_steps_id_seq to service_role;
