-- The research agent looks in SharePoint for copies of filings that are past due
-- or marked filed without a copy, and proposes one per deadline. Nothing is
-- recorded until someone accepts it on the Registers page.
create table intl.compliance_searches (
  id          uuid primary key default gen_random_uuid(),
  status      text not null default 'running' check (status in ('running','done','failed')),
  checked     int not null default 0,
  found       int not null default 0,
  notes       text,
  error       text,
  created_by  uuid references intl.profiles(id),
  created_at  timestamptz not null default now(),
  finished_at timestamptz
);
alter table intl.compliance_searches enable row level security;
create policy cs_read on intl.compliance_searches for select using (intl.is_user());
grant select on intl.compliance_searches to authenticated;
grant all on intl.compliance_searches to service_role;

alter table intl.events add column suggestion jsonb;  -- {url, title, reference, filed_on, confidence, reason, search_id}
