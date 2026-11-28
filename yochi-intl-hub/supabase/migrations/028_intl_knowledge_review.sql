-- Playbooks that keep themselves current.
--  * every knowledge page has a review date and a review cycle (playbooks 90 days);
--    the daily job queues overdue playbooks for a re-check against current sources
--  * every change to a page's text (hand edit, lesson, re-check) keeps the old text
--    in knowledge_versions, so nothing is ever lost
alter table intl.knowledge
  add column reviewed_at       timestamptz,
  add column review_every_days int,
  add column last_change_note  text;

update intl.knowledge set reviewed_at = updated_at, review_every_days = 90 where category = 'playbook';

create table intl.knowledge_versions (
  id           uuid primary key default gen_random_uuid(),
  knowledge_id uuid not null references intl.knowledge(id) on delete cascade,
  title        text not null,
  body         text not null,
  sources      jsonb,
  saved_by     uuid references intl.profiles(id),
  saved_at     timestamptz not null default now()
);
create index on intl.knowledge_versions (knowledge_id, saved_at desc);
alter table intl.knowledge_versions enable row level security;
create policy kv_read on intl.knowledge_versions for select using (intl.is_user());
grant select on intl.knowledge_versions to authenticated;
grant all on intl.knowledge_versions to service_role;

-- a playbook written before this change carried its earlier version appended to the body
-- ("_Earlier version_"): move that tail into the version history
do $$
declare k record; cut int;
begin
  for k in select id, body, title, updated_by, updated_at from intl.knowledge where body like '%_Earlier version_%' loop
    cut := position(E'\n\n---\n_Earlier version_' in k.body);
    if cut > 0 then
      insert into intl.knowledge_versions (knowledge_id, title, body, saved_by, saved_at)
      values (k.id, k.title, substr(k.body, cut + length(E'\n\n---\n_Earlier version_\n\n')), k.updated_by, k.updated_at - interval '1 second');
      update intl.knowledge set body = left(k.body, cut - 1) where id = k.id;
    end if;
  end loop;
end $$;

create or replace function intl.knowledge_keep_version() returns trigger language plpgsql security definer set search_path = intl, public as $$
begin
  if new.body is distinct from old.body or new.title is distinct from old.title then
    insert into intl.knowledge_versions (knowledge_id, title, body, sources, saved_by, saved_at)
    values (old.id, old.title, old.body, to_jsonb(old.sources), old.updated_by, old.updated_at);
    new.updated_at := now();
  end if;
  return new;
end $$;
create trigger knowledge_keep_version before update on intl.knowledge
  for each row execute function intl.knowledge_keep_version();

-- re-check jobs share the playbook queue
alter table intl.knowledge_jobs add column kind text not null default 'write' check (kind in ('write','refresh'));
