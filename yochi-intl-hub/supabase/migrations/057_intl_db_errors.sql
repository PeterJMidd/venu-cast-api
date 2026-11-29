-- Failed database calls made by the Hub's jobs. Most writes don't check their result (a failed insert or update just
-- returns an error nobody reads), so the service-role client records every failed call here, and Health shows them.
-- Only the table, the kind of call and the database's message are kept - never the values sent.
create table intl.db_errors (
  id        bigserial primary key,
  at        timestamptz not null default now(),
  method    text not null,              -- GET / POST / PATCH / DELETE (read, insert/upsert, update, delete)
  target    text not null,              -- table or rpc name
  status    int not null,
  code      text,                       -- PostgREST / Postgres error code, e.g. 42703, 23505
  message   text
);
create index db_errors_at on intl.db_errors (at desc);
alter table intl.db_errors enable row level security;
create policy dbe_read on intl.db_errors for select using (intl.is_admin());
grant select on intl.db_errors to authenticated;
grant all on intl.db_errors to service_role;
grant usage, select on sequence intl.db_errors_id_seq to service_role;
