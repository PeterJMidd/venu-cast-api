-- =====================================================================
-- Yo-Chi International Hub — security: helpers, RLS, triggers, audit
--
-- Model:
--   * Every read/write needs an ACTIVE profile AND a two-factor session
--     (JWT aal = 'aal2'). Password-only sessions see nothing, even if the
--     UI were bypassed.
--   * admin  : everything, incl. raw email layer + restricted documents
--   * member : read/write within their markets (or all, if all_markets)
--   * viewer : read-only within their markets
--   * Group-wide rows (market_id null) are visible to every active user.
-- =====================================================================

-- ---------- helpers ------------------------------------------------------
create or replace function intl.me() returns intl.profiles
language sql stable security definer set search_path = intl, public as $$
  select p.* from intl.profiles p where p.id = auth.uid() and p.is_active
$$;

create or replace function intl.mfa_ok() returns boolean
language sql stable as $$
  select coalesce(auth.jwt() ->> 'aal', '') = 'aal2'
$$;

create or replace function intl.is_user() returns boolean
language sql stable security definer set search_path = intl, public as $$
  select intl.mfa_ok() and exists (select 1 from intl.profiles where id = auth.uid() and is_active)
$$;

create or replace function intl.is_admin() returns boolean
language sql stable security definer set search_path = intl, public as $$
  select intl.mfa_ok() and exists (select 1 from intl.profiles
                                   where id = auth.uid() and is_active and role = 'admin')
$$;

create or replace function intl.can_write() returns boolean
language sql stable security definer set search_path = intl, public as $$
  select intl.mfa_ok() and exists (select 1 from intl.profiles
                                   where id = auth.uid() and is_active and role in ('admin','member'))
$$;

create or replace function intl.can_see_market(mid uuid) returns boolean
language sql stable security definer set search_path = intl, public as $$
  select case
    when not intl.is_user() then false
    when mid is null then true
    else exists (select 1 from intl.profiles p
                 where p.id = auth.uid() and p.is_active
                   and (p.role = 'admin' or p.all_markets
                        or exists (select 1 from intl.market_access a
                                   where a.user_id = p.id and a.market_id = mid)))
  end
$$;

create or replace function intl.can_see_action(aid uuid) returns boolean
language sql stable security definer set search_path = intl, public as $$
  select exists (select 1 from intl.actions a where a.id = aid and intl.can_see_market(a.market_id))
$$;

-- ---------- grants -------------------------------------------------------
grant usage on schema intl to authenticated, service_role;
grant select, insert, update, delete on all tables in schema intl to authenticated;
grant all on all tables in schema intl to service_role;
grant usage, select on all sequences in schema intl to authenticated, service_role;
grant execute on all functions in schema intl to authenticated, service_role;
revoke all on schema intl from anon;

-- ---------- RLS ---------------------------------------------------------
do $$
declare t text;
begin
  foreach t in array array['profiles','markets','market_access','streams','checklist_templates',
    'template_items','checklist_items','actions','comments','issues','obligations','events',
    'documents','document_links','contacts','contact_markets','knowledge','email_items',
    'proposals','fee_terms','asana_projects','sync_log','notify_outbox','audit_log','questions']
  loop
    execute format('alter table intl.%I enable row level security', t);
  end loop;
end $$;

-- profiles: every user sees the directory (needed to assign work); only
-- admins change people. Self-edit of name/digest goes through a trigger guard.
create policy profiles_read  on intl.profiles for select using (intl.is_user());
create policy profiles_self  on intl.profiles for update using (id = auth.uid() and intl.is_user());
create policy profiles_admin on intl.profiles for all using (intl.is_admin()) with check (intl.is_admin());

create policy markets_read  on intl.markets for select using (intl.can_see_market(id));
create policy markets_write on intl.markets for update using (intl.can_write() and intl.can_see_market(id));
create policy markets_admin on intl.markets for all using (intl.is_admin()) with check (intl.is_admin());

create policy access_read  on intl.market_access for select using (user_id = auth.uid() or intl.is_admin());
create policy access_admin on intl.market_access for all using (intl.is_admin()) with check (intl.is_admin());

create policy streams_read on intl.streams for select using (intl.is_user());
create policy tpl_read  on intl.checklist_templates for select using (intl.is_user());
create policy tpl_admin on intl.checklist_templates for all using (intl.is_admin()) with check (intl.is_admin());
create policy tpli_read  on intl.template_items for select using (intl.is_user());
create policy tpli_admin on intl.template_items for all using (intl.is_admin()) with check (intl.is_admin());

-- market-scoped tables: read if you can see the market, write if member+
create policy chk_read  on intl.checklist_items for select using (intl.can_see_market(market_id));
create policy chk_write on intl.checklist_items for all
  using (intl.can_write() and intl.can_see_market(market_id))
  with check (intl.can_write() and intl.can_see_market(market_id));

create policy act_read  on intl.actions for select using (intl.can_see_market(market_id));
create policy act_write on intl.actions for all
  using (intl.can_write() and intl.can_see_market(market_id))
  with check (intl.can_write() and intl.can_see_market(market_id));

create policy cmt_read   on intl.comments for select using (intl.can_see_action(action_id));
create policy cmt_insert on intl.comments for insert
  with check (intl.is_user() and author_id = auth.uid() and intl.can_see_action(action_id));
create policy cmt_own    on intl.comments for update using (author_id = auth.uid() and intl.is_user());
create policy cmt_admin  on intl.comments for delete using (intl.is_admin());

create policy iss_read  on intl.issues for select using (intl.can_see_market(market_id));
create policy iss_write on intl.issues for all
  using (intl.can_write() and intl.can_see_market(market_id))
  with check (intl.can_write() and intl.can_see_market(market_id));

create policy obl_read  on intl.obligations for select using (intl.can_see_market(market_id));
create policy obl_write on intl.obligations for all
  using (intl.can_write() and intl.can_see_market(market_id))
  with check (intl.can_write() and intl.can_see_market(market_id));

create policy evt_read  on intl.events for select using (intl.can_see_market(market_id));
create policy evt_write on intl.events for all
  using (intl.can_write() and intl.can_see_market(market_id))
  with check (intl.can_write() and intl.can_see_market(market_id));

create policy doc_read  on intl.documents for select
  using (intl.can_see_market(market_id) and (not restricted or intl.is_admin()));
create policy doc_write on intl.documents for all
  using (intl.can_write() and intl.can_see_market(market_id) and (not restricted or intl.is_admin()))
  with check (intl.can_write() and intl.can_see_market(market_id) and (not restricted or intl.is_admin()));

create policy dl_read  on intl.document_links for select using (intl.can_see_action(action_id));
create policy dl_write on intl.document_links for all
  using (intl.can_write() and intl.can_see_action(action_id))
  with check (intl.can_write() and intl.can_see_action(action_id));

-- contacts + knowledge are shared reference material for every user
create policy con_read  on intl.contacts for select using (intl.is_user() and (approved or intl.is_admin()));
create policy con_write on intl.contacts for all using (intl.can_write()) with check (intl.can_write());
create policy cm_read   on intl.contact_markets for select using (intl.is_user());
create policy cm_write  on intl.contact_markets for all using (intl.can_write()) with check (intl.can_write());

create policy kn_read  on intl.knowledge for select using (intl.can_see_market(market_id));
create policy kn_write on intl.knowledge for all
  using (intl.can_write() and intl.can_see_market(market_id))
  with check (intl.can_write() and intl.can_see_market(market_id));

create policy fee_read  on intl.fee_terms for select using (intl.can_see_market(market_id));
create policy fee_admin on intl.fee_terms for all using (intl.is_admin()) with check (intl.is_admin());

-- raw email + proposals: admin only (others see the resulting actions)
create policy em_admin  on intl.email_items for all using (intl.is_admin()) with check (intl.is_admin());
create policy pr_admin  on intl.proposals   for all using (intl.is_admin()) with check (intl.is_admin());

create policy ap_admin  on intl.asana_projects for all using (intl.is_admin()) with check (intl.is_admin());
create policy sl_admin  on intl.sync_log    for select using (intl.is_admin());
create policy no_admin  on intl.notify_outbox for select using (intl.is_admin());
create policy au_admin  on intl.audit_log   for select using (intl.is_admin());

create policy q_own   on intl.questions for select using (asked_by = auth.uid() or intl.is_admin());
create policy q_ask   on intl.questions for insert with check (intl.is_user() and asked_by = auth.uid());

-- ---------- triggers ----------------------------------------------------
create or replace function intl.touch_updated_at() returns trigger
language plpgsql as $$ begin new.updated_at := now(); return new; end $$;

do $$
declare t text;
begin
  foreach t in array array['markets','checklist_items','actions','issues','contacts','knowledge'] loop
    execute format('create trigger trg_touch before update on intl.%I
                    for each row execute function intl.touch_updated_at()', t);
  end loop;
end $$;

-- only admins may change role / market scope / active flag (incl. on self)
create or replace function intl.guard_profile() returns trigger
language plpgsql security definer set search_path = intl, public as $$
begin
  if coalesce(auth.role(),'service_role') <> 'service_role' and not intl.is_admin() then
    if new.role is distinct from old.role or new.all_markets is distinct from old.all_markets
       or new.is_active is distinct from old.is_active or new.email is distinct from old.email then
      raise exception 'Only an admin can change role, access or status';
    end if;
  end if;
  return new;
end $$;
create trigger trg_guard_profile before update on intl.profiles
  for each row execute function intl.guard_profile();

-- actions: completion stamp + mark for Asana push when a PERSON edits
create or replace function intl.action_bookkeeping() returns trigger
language plpgsql as $$
begin
  if new.status = 'done' and (tg_op = 'INSERT' or old.status is distinct from 'done') then
    new.completed_at := coalesce(new.completed_at, now());
  elsif new.status <> 'done' then
    new.completed_at := null;
  end if;
  -- service_role writes (the sync itself) set sync_dirty explicitly
  if coalesce(auth.role(),'service_role') <> 'service_role' then
    if tg_op = 'INSERT' then
      new.sync_dirty := true;
    elsif (new.title, new.description, new.status, new.due_date, new.assignee_id)
          is distinct from (old.title, old.description, old.status, old.due_date, old.assignee_id) then
      new.sync_dirty := true;
    end if;
    if tg_op = 'INSERT' then new.created_by := coalesce(new.created_by, auth.uid()); end if;
  end if;
  return new;
end $$;
create trigger trg_action_bookkeeping before insert or update on intl.actions
  for each row execute function intl.action_bookkeeping();

create or replace function intl.checklist_bookkeeping() returns trigger
language plpgsql as $$
begin
  if new.status = 'done' and (tg_op = 'INSERT' or old.status is distinct from 'done') then
    new.done_at := now();
  elsif new.status <> 'done' then
    new.done_at := null;
  end if;
  return new;
end $$;
create trigger trg_checklist_bookkeeping before insert or update on intl.checklist_items
  for each row execute function intl.checklist_bookkeeping();

-- assignment -> email queue (sent by the notify job; never to yourself)
create or replace function intl.queue_assignment() returns trigger
language plpgsql security definer set search_path = intl, public as $$
begin
  if new.assignee_id is not null
     and (tg_op = 'INSERT' or new.assignee_id is distinct from old.assignee_id)
     and new.assignee_id is distinct from auth.uid() then
    insert into intl.notify_outbox(kind, user_id, action_id, actor_id)
    values ('assigned', new.assignee_id, new.id, auth.uid());
  end if;
  return new;
end $$;
create trigger trg_queue_assignment after insert or update of assignee_id on intl.actions
  for each row execute function intl.queue_assignment();

-- comment -> notify assignee (unless they wrote it); comments from people
-- on Asana-linked actions are pushed to Asana by the sync job
create or replace function intl.queue_comment() returns trigger
language plpgsql security definer set search_path = intl, public as $$
declare a intl.actions;
begin
  select * into a from intl.actions where id = new.action_id;
  if a.assignee_id is not null and a.assignee_id is distinct from new.author_id then
    insert into intl.notify_outbox(kind, user_id, action_id, actor_id, payload)
    values ('comment', a.assignee_id, a.id, new.author_id, jsonb_build_object('comment_id', new.id));
  end if;
  return new;
end $$;
create trigger trg_queue_comment after insert on intl.comments
  for each row execute function intl.queue_comment();

-- append-only audit trail
create or replace function intl.audit() returns trigger
language plpgsql security definer set search_path = intl, public as $$
begin
  insert into intl.audit_log(table_name, row_id, op, actor_id, old_row, new_row)
  values (tg_table_name,
          coalesce((case when tg_op = 'DELETE' then old.id else new.id end)::text, null),
          tg_op, auth.uid(),
          case when tg_op in ('UPDATE','DELETE') then to_jsonb(old) end,
          case when tg_op in ('INSERT','UPDATE') then to_jsonb(new) end);
  return coalesce(new, old);
end $$;

do $$
declare t text;
begin
  foreach t in array array['profiles','markets','checklist_items','actions','issues',
                           'documents','contacts','knowledge','fee_terms','obligations','proposals'] loop
    execute format('create trigger trg_audit after insert or update or delete on intl.%I
                    for each row execute function intl.audit()', t);
  end loop;
end $$;

-- audit_log is append-only even for admins
create or replace function intl.audit_immutable() returns trigger
language plpgsql as $$ begin raise exception 'audit_log is append-only'; end $$;
create trigger trg_audit_immutable before update or delete on intl.audit_log
  for each row execute function intl.audit_immutable();

-- new auth user -> Hub profile, ONLY for users invited by the Hub
-- (invite metadata carries app = 'intl-hub'), so this is safe even if the
-- Supabase project is ever shared with another app.
create or replace function intl.handle_new_user() returns trigger
language plpgsql security definer set search_path = intl, public as $$
begin
  if coalesce(new.raw_user_meta_data ->> 'app', '') = 'intl-hub' then
    insert into intl.profiles(id, email, full_name, organisation, role, all_markets)
    values (new.id, lower(new.email),
            new.raw_user_meta_data ->> 'full_name',
            new.raw_user_meta_data ->> 'organisation',
            coalesce(new.raw_user_meta_data ->> 'role', 'member'),
            coalesce((new.raw_user_meta_data ->> 'all_markets')::boolean, false))
    on conflict (id) do nothing;
  end if;
  return new;
end $$;
create trigger intl_on_auth_user_created after insert on auth.users
  for each row execute function intl.handle_new_user();

-- ---------- utilities ---------------------------------------------------
-- copy a checklist template into a market (skips items it already has)
create or replace function intl.apply_template(p_market uuid, p_template text) returns int
language plpgsql security definer set search_path = intl, public as $$
declare n int;
begin
  if coalesce(auth.role(),'service_role') <> 'service_role' and not intl.can_write() then
    raise exception 'not allowed';
  end if;
  insert into intl.checklist_items(market_id, stream, title, guidance, sort)
  select p_market, ti.stream, ti.title, ti.guidance, ti.sort
  from intl.template_items ti
  join intl.checklist_templates t on t.id = ti.template_id and t.name = p_template
  where not exists (select 1 from intl.checklist_items c
                    where c.market_id = p_market and c.title = ti.title);
  get diagnostics n = row_count;
  return n;
end $$;

-- roll recurring obligations forward into dated calendar events
create or replace function intl.generate_events(p_months int default 15) returns int
language plpgsql security definer set search_path = intl, public as $$
declare o record; d date; step interval; n int := 0; horizon date := current_date + (p_months || ' months')::interval;
begin
  for o in select * from intl.obligations where is_active loop
    step := case o.frequency when 'monthly' then interval '1 month'
                             when 'quarterly' then interval '3 months'
                             when 'annual' then interval '1 year' else null end;
    d := o.first_due;
    -- skip forward to the first occurrence no more than 2 months in the past
    while step is not null and d < current_date - interval '2 months' loop d := d + step; end loop;
    loop
      exit when d > horizon;
      insert into intl.events(market_id, title, kind, starts_on, obligation_id)
      values (o.market_id, o.title, case when o.title ilike '%P&L meeting%' then 'pnl_meeting' else 'deadline' end,
              d, o.id)
      on conflict (obligation_id, starts_on) do nothing;
      if found then n := n + 1; end if;
      exit when step is null;
      d := d + step;
    end loop;
  end loop;
  return n;
end $$;

grant execute on all functions in schema intl to authenticated, service_role;

-- ---------- storage: private bucket for document copies ------------------
insert into storage.buckets (id, name, public) values ('intl-docs', 'intl-docs', false)
on conflict (id) do nothing;

-- a stored file is readable only if its documents row is visible to you
-- (same market scope + restricted rule as the documents table)
create or replace function intl.can_read_object(p_name text) returns boolean
language sql stable security definer set search_path = intl, public as $$
  select exists (select 1 from intl.documents d
                 where d.storage_path = p_name
                   and intl.can_see_market(d.market_id)
                   and (not d.restricted or intl.is_admin()))
$$;
grant execute on function intl.can_read_object(text) to authenticated;

create policy "intl docs read" on storage.objects for select
  using (bucket_id = 'intl-docs' and intl.can_read_object(name));
create policy "intl docs write" on storage.objects for insert
  with check (bucket_id = 'intl-docs' and intl.can_write());
create policy "intl docs delete" on storage.objects for delete
  using (bucket_id = 'intl-docs' and intl.is_admin());
