-- A daily ceiling on the Hub's AI spend. lib/ai.ts asks intl.ai_gate() (at most once a minute per server) whether
-- AI calls may go ahead: not when 'ai_paused' is 'on', and not once today's metered spend (Melbourne day) reaches
-- 'ai_daily_cap_usd'. The cap resets at midnight Melbourne; raise or lower it in intl.app_flags.
insert into intl.app_flags (key, value, note) values ('ai_daily_cap_usd', '30', 'Daily AI spend ceiling in US$ (set 1-Dec-26)')
on conflict (key) do nothing;

create or replace function intl.ai_gate() returns json
language sql stable security definer set search_path = intl, pg_temp as $$
  with day_start as (
    select (date_trunc('day', now() at time zone 'Australia/Melbourne')) at time zone 'Australia/Melbourne' as t
  )
  select json_build_object(
    'paused', coalesce((select value = 'on' from intl.app_flags where key = 'ai_paused'), false),
    'cap', coalesce((select value::numeric from intl.app_flags where key = 'ai_daily_cap_usd'), 0),
    'spent_today', coalesce((select sum(cost_usd) from intl.ai_usage, day_start where at >= day_start.t), 0)
  );
$$;
revoke all on function intl.ai_gate() from public;
grant execute on function intl.ai_gate() to service_role;
