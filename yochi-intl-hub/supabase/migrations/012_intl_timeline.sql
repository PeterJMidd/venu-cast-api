-- Market history: a readable timeline built from the audit log and updates.
-- The raw audit log stays admin-only; this function returns plain-English
-- events for ONE market, only to people who can see that market.
create or replace function intl.market_timeline(p_market uuid, p_limit int default 150)
returns table (at timestamptz, kind text, summary text, actor text)
language sql stable security definer set search_path = intl, public as $$
  with allowed as (select intl.can_see_market(p_market) as ok, intl.is_admin() as admin),
  ev as (
    -- actions
    select l.at, 'action' as kind,
      case
        when l.op = 'INSERT' then 'Action created: ' || (l.new_row->>'title')
        when (l.old_row->>'status') is distinct from (l.new_row->>'status') then
          'Action "' || (l.new_row->>'title') || '": ' || replace(coalesce(l.old_row->>'status','?'),'_',' ') || ' → ' || replace(l.new_row->>'status','_',' ')
        when (l.old_row->>'assignee_id') is distinct from (l.new_row->>'assignee_id') then
          'Action "' || (l.new_row->>'title') || '" reassigned to ' || coalesce((select coalesce(p.full_name, p.email) from intl.profiles p where p.id::text = l.new_row->>'assignee_id'), 'nobody')
        when (l.old_row->>'due_date') is distinct from (l.new_row->>'due_date') then
          'Action "' || (l.new_row->>'title') || '" due date ' || coalesce(l.old_row->>'due_date','none') || ' → ' || coalesce(l.new_row->>'due_date','none')
        else null end as summary,
      l.actor_id
    from intl.audit_log l
    where l.table_name = 'actions' and coalesce(l.new_row->>'market_id', l.old_row->>'market_id') = p_market::text
    union all
    -- checklist
    select l.at, 'checklist',
      case when (l.old_row->>'status') is distinct from (l.new_row->>'status') then
        'Checklist "' || (l.new_row->>'title') || '": ' || replace(coalesce(l.old_row->>'status','?'),'_',' ') || ' → ' || replace(l.new_row->>'status','_',' ')
      when (l.old_row->>'owner_id') is distinct from (l.new_row->>'owner_id') then
        'Checklist "' || (l.new_row->>'title') || '" owner set to ' || coalesce((select coalesce(p.full_name, p.email) from intl.profiles p where p.id::text = l.new_row->>'owner_id'), 'nobody')
      else null end,
      l.actor_id
    from intl.audit_log l
    where l.table_name = 'checklist_items' and l.op = 'UPDATE' and (l.new_row->>'market_id') = p_market::text
    union all
    -- issues
    select l.at, 'issue',
      case when l.op = 'INSERT' then 'Issue raised (' || (l.new_row->>'severity') || '): ' || (l.new_row->>'title')
           when (l.old_row->>'status') is distinct from (l.new_row->>'status') then
             'Issue "' || (l.new_row->>'title') || '": ' || (l.old_row->>'status') || ' → ' || (l.new_row->>'status')
             || case when l.new_row->>'resolution' is not null and (l.new_row->>'status') = 'resolved' then ' — ' || (l.new_row->>'resolution') else '' end
           else null end,
      l.actor_id
    from intl.audit_log l
    where l.table_name = 'issues' and coalesce(l.new_row->>'market_id', l.old_row->>'market_id') = p_market::text
    union all
    -- documents (restricted ones only for admins)
    select l.at, 'document', 'Document added: ' || (l.new_row->>'title'), l.actor_id
    from intl.audit_log l, allowed a
    where l.table_name = 'documents' and l.op = 'INSERT' and (l.new_row->>'market_id') = p_market::text
      and (coalesce((l.new_row->>'restricted')::boolean, false) = false or a.admin)
    union all
    -- market stage / status
    select l.at, 'market',
      case when (l.old_row->>'stage') is distinct from (l.new_row->>'stage') then
             'Market stage: ' || replace(l.old_row->>'stage','_',' ') || ' → ' || replace(l.new_row->>'stage','_',' ')
           when (l.old_row->>'rag') is distinct from (l.new_row->>'rag') then
             'Overall status: ' || (l.old_row->>'rag') || ' → ' || (l.new_row->>'rag')
           else null end,
      l.actor_id
    from intl.audit_log l
    where l.table_name = 'markets' and l.op = 'UPDATE' and (l.new_row->>'id') = p_market::text
    union all
    -- updates / email notes on this market's actions
    select c.created_at, case when c.author_text like 'Email from%' then 'email' else 'update' end,
      coalesce(c.author_text, 'Update') || ' on "' || a.title || '": ' || left(regexp_replace(c.body, '[*_#]', '', 'g'), 220),
      c.author_id
    from intl.comments c join intl.actions a on a.id = c.action_id
    where a.market_id = p_market
  )
  select ev.at, ev.kind, ev.summary,
         coalesce((select coalesce(p.full_name, p.email) from intl.profiles p where p.id = ev.actor_id), 'System')
  from ev, allowed
  where allowed.ok and ev.summary is not null
  order by ev.at desc
  limit greatest(1, least(p_limit, 500));
$$;
grant execute on function intl.market_timeline(uuid, int) to authenticated;
