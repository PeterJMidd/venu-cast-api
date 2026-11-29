-- @mentions in task comments, posted to Asana as real mentions (Asana notifies the person).
--  * asana_users: everyone in the Asana workspace who can be tagged (refreshed by the Asana sync)
--  * comments.mentions: who a comment tags [{gid, name}]; the body keeps "@Name"
create table intl.asana_users (
  gid          text primary key,
  name         text not null,
  email        text,
  refreshed_at timestamptz not null default now()
);
alter table intl.asana_users enable row level security;
create policy au_read on intl.asana_users for select using (intl.is_user());
grant select on intl.asana_users to authenticated;
grant all on intl.asana_users to service_role;

alter table intl.comments add column mentions jsonb not null default '[]';
alter table intl.comments add column asana_error text;
