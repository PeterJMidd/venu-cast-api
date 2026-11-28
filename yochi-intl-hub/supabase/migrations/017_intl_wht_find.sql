-- The research agent looks for withholding tax certificates in SharePoint and
-- the international email log, and proposes a link per credit note. Nothing is
-- recorded until an admin accepts the suggestion.
create table intl.wht_searches (
  id          uuid primary key default gen_random_uuid(),
  status      text not null default 'running' check (status in ('running','done','failed')),
  found       int not null default 0,
  notes       text,
  error       text,
  created_by  uuid references intl.profiles(id),
  created_at  timestamptz not null default now(),
  finished_at timestamptz
);
alter table intl.wht_searches enable row level security;
create policy whs_read on intl.wht_searches for select using (intl.is_admin());
grant select on intl.wht_searches to authenticated;
grant all on intl.wht_searches to service_role;

alter table intl.wht_items add column suggestion jsonb;  -- {url, title, reason, confidence, search_id}
