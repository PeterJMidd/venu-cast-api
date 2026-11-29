-- Waiting on others: what each open task is blocked on (an adviser, a partner, a bank, or someone at Yochi),
-- since when, and when to chase. Set by the done-detection pass (same read of the evidence); each morning the
-- Hub prepares a chase DRAFT for external parties that have gone quiet (never sent), and escalates after 3 chases.
create table intl.waits (
  id           uuid primary key default gen_random_uuid(),
  action_id    uuid not null references intl.actions(id) on delete cascade,
  party_type   text not null check (party_type in ('external','internal')),
  party_name   text not null,
  party_email  text,
  firm_id      uuid references intl.firms(id) on delete set null,
  profile_id   uuid references intl.profiles(id) on delete set null,   -- internal: who at Yochi
  waiting_for  text not null,
  since        date not null,
  last_heard   date,
  chase_after  date not null,
  chases       int not null default 0,
  last_draft_id uuid references intl.email_drafts(id) on delete set null,
  status       text not null default 'waiting' check (status in ('waiting','escalate','resolved')),
  resolved_at  timestamptz,
  created_at   timestamptz not null default now(),
  updated_at   timestamptz not null default now()
);
create unique index waits_one_open on intl.waits(action_id) where status <> 'resolved';
create index on intl.waits(status, chase_after);

alter table intl.waits enable row level security;
create policy waits_read on intl.waits for select using (intl.is_admin() or intl.can_see_action(action_id));
create policy waits_update on intl.waits for update using (intl.can_write() and intl.can_see_action(action_id));
grant select, update on intl.waits to authenticated;
grant all on intl.waits to service_role;
