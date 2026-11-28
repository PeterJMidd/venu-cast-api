-- =====================================================================
-- Task agent: plans, research runs, email drafts (never sent), routines,
-- and recurring actions.
-- =====================================================================

-- one row per agent run on an action
create table intl.agent_runs (
  id          uuid primary key default gen_random_uuid(),
  action_id   uuid not null references intl.actions(id) on delete cascade,
  mode        text not null check (mode in ('propose','research','execute','routine')),
  question    text,
  status      text not null default 'running' check (status in ('running','done','failed')),
  output      text,                         -- markdown
  sources     jsonb not null default '[]',  -- [{kind,title,url}]
  steps       jsonb not null default '[]',  -- tool calls made, for transparency
  created_by  uuid references intl.profiles(id),
  created_at  timestamptz not null default now(),
  finished_at timestamptz,
  error       text
);
create index on intl.agent_runs(action_id, created_at desc);

-- email drafts the agent prepares. NEVER sent by the system: a person opens
-- the draft in Outlook (pre-filled compose window) and sends it themselves.
create table intl.email_drafts (
  id          uuid primary key default gen_random_uuid(),
  action_id   uuid references intl.actions(id) on delete cascade,
  run_id      uuid references intl.agent_runs(id) on delete set null,
  to_addresses text,
  cc_addresses text,
  subject     text not null,
  body        text not null,
  status      text not null default 'draft' check (status in ('draft','used','discarded')),
  created_at  timestamptz not null default now()
);

-- recurring AI routines attached to an action (e.g. "every month, check the
-- SG royalty was invoiced and summarise") - result posted as an update
create table intl.routines (
  id          uuid primary key default gen_random_uuid(),
  action_id   uuid not null references intl.actions(id) on delete cascade,
  name        text not null,
  instruction text not null,
  cadence     text not null check (cadence in ('daily','weekly','monthly','quarterly')),
  next_run_on date not null default current_date,
  is_active   boolean not null default true,
  last_run_at timestamptz,
  created_by  uuid references intl.profiles(id),
  created_at  timestamptz not null default now()
);

-- recurring actions: when one is completed the next instance is created
alter table intl.actions
  add column recurrence text not null default 'none'
    check (recurrence in ('none','weekly','monthly','quarterly','annual')),
  add column recurrence_parent_id uuid references intl.actions(id) on delete set null;

alter table intl.agent_runs   enable row level security;
alter table intl.email_drafts enable row level security;
alter table intl.routines     enable row level security;

create policy ar_read   on intl.agent_runs for select using (intl.can_see_action(action_id));
create policy ed_read   on intl.email_drafts for select using (intl.can_see_action(action_id));
create policy ed_write  on intl.email_drafts for update using (intl.can_write() and intl.can_see_action(action_id));
create policy ed_delete on intl.email_drafts for delete using (intl.can_write() and intl.can_see_action(action_id));
create policy rt_read   on intl.routines for select using (intl.can_see_action(action_id));
create policy rt_write  on intl.routines for all
  using (intl.can_write() and intl.can_see_action(action_id))
  with check (intl.can_write() and intl.can_see_action(action_id));

grant select, insert, update, delete on intl.agent_runs, intl.email_drafts, intl.routines to authenticated;
grant all on intl.agent_runs, intl.email_drafts, intl.routines to service_role;

create or replace function intl.spawn_recurrence() returns trigger
language plpgsql security definer set search_path = intl, public as $$
declare step interval;
begin
  if new.status = 'done' and old.status is distinct from 'done' and new.recurrence <> 'none' then
    step := case new.recurrence when 'weekly' then interval '7 days' when 'monthly' then interval '1 month'
                                when 'quarterly' then interval '3 months' else interval '1 year' end;
    if not exists (select 1 from intl.actions where recurrence_parent_id = new.id) then
      insert into intl.actions(market_id, stream, title, description, priority, assignee_id, assignee_text,
                               requested_by, due_date, source, recurrence, recurrence_parent_id, sync_dirty)
      values (new.market_id, new.stream, new.title, new.description, new.priority, new.assignee_id, new.assignee_text,
              new.requested_by, coalesce(new.due_date, current_date) + step, 'system', new.recurrence, new.id, true);
    end if;
  end if;
  return new;
end $$;
create trigger trg_spawn_recurrence after update of status on intl.actions
  for each row execute function intl.spawn_recurrence();
