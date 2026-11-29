-- Outlook calendar subscriptions: each person can create a private feed link (iCalendar) that Outlook polls.
--   mine: my open tasks with dates, plus compliance deadlines I own or that sit on my tasks
--   team: every compliance deadline, meeting and milestone in the markets I can see, plus my tasks
-- The link is the credential, so only a SHA-256 hash of the token is stored; a new link replaces the old one,
-- and a link stops working the moment it is revoked or its owner is deactivated. Read-only; nothing is sent.
create table intl.calendar_feeds (
  id           uuid primary key default gen_random_uuid(),
  user_id      uuid not null references intl.profiles(id) on delete cascade,
  scope        text not null check (scope in ('mine','team')),
  token_hash   text not null unique,
  created_at   timestamptz not null default now(),
  last_used_at timestamptz,
  revoked_at   timestamptz
);
create unique index calendar_feeds_one_live on intl.calendar_feeds(user_id, scope) where revoked_at is null;

alter table intl.calendar_feeds enable row level security;
create policy cf_own on intl.calendar_feeds for select using (user_id = auth.uid() and intl.is_user());
grant select on intl.calendar_feeds to authenticated;
grant all on intl.calendar_feeds to service_role;
