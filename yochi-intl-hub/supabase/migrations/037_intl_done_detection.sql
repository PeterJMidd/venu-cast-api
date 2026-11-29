-- Done detection: when new evidence lands on an open task (a linked email, a document, an update from Asana
-- or a person), the Hub judges whether the task is now complete. Clear evidence closes the task (with the
-- evidence as a comment, reversible); anything less certain, and every task tied to a compliance deadline
-- (which needs filing details and a copy), waits in Decisions as "Tasks that look done".
create table intl.completion_checks (
  id           uuid primary key default gen_random_uuid(),
  action_id    uuid not null references intl.actions(id) on delete cascade,
  verdict      text not null check (verdict in ('done','partly')),
  confidence   text not null check (confidence in ('high','medium')),
  evidence     text not null,                 -- what shows it is done (quote / summary)
  evidence_url text,                          -- email or document link
  evidence_date date,
  remaining    text,                          -- for 'partly': what is still left
  status       text not null default 'pending' check (status in ('auto_closed','pending','accepted','kept','reopened')),
  decided_by   uuid references intl.profiles(id),
  decided_at   timestamptz,
  created_at   timestamptz not null default now()
);
create index on intl.completion_checks(status);
create index on intl.completion_checks(action_id, created_at desc);

-- the last time the detector looked at a task (it only re-reads tasks with newer evidence)
alter table intl.actions add column if not exists done_checked_at timestamptz;

alter table intl.completion_checks enable row level security;
create policy cc_read on intl.completion_checks for select using (intl.is_admin() or intl.can_see_action(action_id));
grant select on intl.completion_checks to authenticated;
grant all on intl.completion_checks to service_role;
