-- Contact tidy-up: people are linked to their firm by email domain (and take the firm's contact type), and likely
-- duplicates (same person entered twice - e.g. "Adam (Aprio)" and "Adam Tucker, Aprio") are proposed as merges in
-- Decisions. Nothing is merged until a person accepts; a merge keeps every market link and fills blank details.
create table intl.contact_merges (
  id          uuid primary key default gen_random_uuid(),
  keep_id     uuid not null references intl.contacts(id) on delete cascade,
  drop_id     uuid references intl.contacts(id) on delete set null,   -- null once merged away (the record stays)
  drop_name   text,
  reason      text not null,
  status      text not null default 'pending' check (status in ('pending','merged','dismissed')),
  decided_by  text,
  decided_at  timestamptz,
  created_at  timestamptz not null default now(),
  unique (keep_id, drop_id)
);
alter table intl.contact_merges enable row level security;
create policy cm_read on intl.contact_merges for select using (intl.is_admin());
grant select on intl.contact_merges to authenticated;
grant all on intl.contact_merges to service_role;
