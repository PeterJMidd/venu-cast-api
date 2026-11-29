-- Task tidy-ups: each morning the Hub looks over all open tasks for duplicates, tasks filed under the wrong
-- market or stream, tasks with no due date, and owners that don't fit the team split, and proposes one-click
-- fixes in Decisions. Nothing changes until a person accepts (merging a duplicate moves its history across).
create table intl.hygiene_findings (
  id              uuid primary key default gen_random_uuid(),
  kind            text not null check (kind in ('duplicate','wrong_market','no_due','no_stream','wrong_owner')),
  action_id       uuid not null references intl.actions(id) on delete cascade,
  other_action_id uuid references intl.actions(id) on delete cascade,     -- duplicate: the task to keep
  market_id       uuid references intl.markets(id) on delete set null,    -- wrong_market: the right one
  stream          text references intl.streams(code),
  assignee_id     uuid references intl.profiles(id) on delete set null,
  due_date        date,
  reason          text not null,
  status          text not null default 'pending' check (status in ('pending','applied','dismissed')),
  decided_by      uuid references intl.profiles(id),
  decided_at      timestamptz,
  created_at      timestamptz not null default now()
);
create unique index hygiene_one_pending on intl.hygiene_findings(kind, action_id) where status = 'pending';

alter table intl.hygiene_findings enable row level security;
create policy hf_read on intl.hygiene_findings for select using (intl.is_admin());
grant select on intl.hygiene_findings to authenticated;
grant all on intl.hygiene_findings to service_role;
