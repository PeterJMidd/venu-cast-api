-- Live email feed: Power Automate drops each new inbox email as a JSON file
-- in SharePoint; the Hub reads the folder every 5 minutes. One row per file
-- so nothing is processed twice (the Hub can read but not delete there).
create table intl.email_drop_files (
  file_id      text primary key,
  file_name    text,
  created_at   timestamptz,
  processed_at timestamptz not null default now(),
  outcome      text not null   -- 'update' | 'suggestion' | 'info' | 'ignored' | 'skipped' | 'error'
);
alter table intl.email_drop_files enable row level security;
create policy edf_admin on intl.email_drop_files for select using (intl.is_admin());
grant select on intl.email_drop_files to authenticated;
grant all on intl.email_drop_files to service_role;

alter table intl.email_items add column action_id uuid references intl.actions(id) on delete set null;
