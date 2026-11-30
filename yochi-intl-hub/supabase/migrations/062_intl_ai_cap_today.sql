-- A one-day override of the daily AI cap: app_flags 'ai_cap_today' = 'YYYY-MM-DD:<US$>' applies only on that
-- Melbourne date, so a raised cap can't silently carry over to the next day.
create or replace function intl.ai_gate() returns json
language sql stable security definer set search_path = intl, pg_temp as $$
  with today as (
    select (now() at time zone 'Australia/Melbourne')::date as d,
           (date_trunc('day', now() at time zone 'Australia/Melbourne')) at time zone 'Australia/Melbourne' as t
  ), over as (
    select split_part(value, ':', 2)::numeric as cap from intl.app_flags, today
    where key = 'ai_cap_today' and split_part(value, ':', 1) = today.d::text
  )
  select json_build_object(
    'paused', coalesce((select value = 'on' from intl.app_flags where key = 'ai_paused'), false),
    'cap', coalesce((select cap from over), (select value::numeric from intl.app_flags where key = 'ai_daily_cap_usd'), 0),
    'spent_today', coalesce((select sum(cost_usd) from intl.ai_usage, today where at >= today.t), 0)
  );
$$;
revoke all on function intl.ai_gate() from public;
grant execute on function intl.ai_gate() to service_role;
insert into intl.app_flags (key, value, note) values ('ai_cap_today', '2026-12-01:50', 'Peter raised 1-Dec-26 only, so the morning steps and email could catch up after the Run all overspend')
on conflict (key) do update set value = excluded.value, note = excluded.note, updated_at = now();
