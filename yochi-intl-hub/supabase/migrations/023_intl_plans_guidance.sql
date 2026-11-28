-- Plans are kept as versions (the agent's, and every edit a person makes), and
-- people's guidance on a task is kept as notes. Nothing is overwritten: the
-- agent always works from the latest plan plus every guidance note, and
-- guidance from similar tasks in the same market and stream, so learning builds.
create table intl.action_plans (
  id          uuid primary key default gen_random_uuid(),
  action_id   uuid not null references intl.actions(id) on delete cascade,
  body        text not null,
  source      text not null default 'agent' check (source in ('agent','edited')),
  run_id      uuid references intl.agent_runs(id) on delete set null,
  created_by  uuid references intl.profiles(id),
  created_at  timestamptz not null default now(),
  updated_at  timestamptz not null default now()
);
create index on intl.action_plans(action_id, created_at desc);

create table intl.action_guidance (
  id          uuid primary key default gen_random_uuid(),
  action_id   uuid not null references intl.actions(id) on delete cascade,
  body        text not null,
  created_by  uuid references intl.profiles(id),
  created_at  timestamptz not null default now(),
  updated_at  timestamptz not null default now()
);
create index on intl.action_guidance(action_id, created_at);

alter table intl.action_plans enable row level security;
alter table intl.action_guidance enable row level security;
create policy ap_read on intl.action_plans for select using (intl.can_see_action(action_id));
create policy ap_insert on intl.action_plans for insert with check (intl.can_write() and intl.can_see_action(action_id));
create policy ap_update on intl.action_plans for update using (intl.can_write() and intl.can_see_action(action_id) and source = 'edited' and created_by = auth.uid());
create policy ag_read on intl.action_guidance for select using (intl.can_see_action(action_id));
create policy ag_insert on intl.action_guidance for insert with check (intl.can_write() and intl.can_see_action(action_id));
create policy ag_update on intl.action_guidance for update using (intl.can_write() and intl.can_see_action(action_id) and created_by = auth.uid());
grant select, insert, update on intl.action_plans, intl.action_guidance to authenticated;
grant all on intl.action_plans, intl.action_guidance to service_role;

-- existing agent plans become version 1
insert into intl.action_plans (action_id, body, source, run_id, created_by, created_at, updated_at)
select action_id, output, 'agent', id, created_by, coalesce(finished_at, created_at), coalesce(finished_at, created_at)
from intl.agent_runs where mode = 'propose' and status = 'done' and output is not null;
