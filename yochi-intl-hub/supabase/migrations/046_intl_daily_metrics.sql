-- Progress trends: a snapshot of the Hub's key numbers each day, for the whole business ('ALL') and per market,
-- so the team can see whether it is getting on top of the work (open, overdue, at risk, done, decisions, waits).
-- Refreshed through the day (the latest run for a day wins). Market rows follow market visibility; the 'ALL' row
-- is for admins and people who see every market.
create table intl.daily_metrics (
  day         date not null,
  market_key  text not null,                 -- 'ALL' or the market's id
  metrics     jsonb not null,
  updated_at  timestamptz not null default now(),
  primary key (day, market_key)
);

alter table intl.daily_metrics enable row level security;
create policy dm_read on intl.daily_metrics for select using (
  intl.is_user() and case
    when market_key = 'ALL' then exists (select 1 from intl.profiles p where p.id = auth.uid() and p.is_active and (p.role = 'admin' or p.all_markets))
    else intl.can_see_market(market_key::uuid)
  end);
grant select on intl.daily_metrics to authenticated;
grant all on intl.daily_metrics to service_role;
