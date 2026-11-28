-- Monthly P&L meeting packs per market + weekly board briefing.

create table intl.pnl_packs (
  id          uuid primary key default gen_random_uuid(),
  market_id   uuid not null references intl.markets(id) on delete cascade,
  period      date not null,                 -- first day of the month
  currency    text,
  source      text,                          -- 'xero:11', 'toast', ...
  data        jsonb not null,                -- {months:[...], lines:[{key,label,values:[..]}], accounts:[...]}
  commentary  text,                          -- markdown: headline, drivers, questions, agenda
  generated_by uuid references intl.profiles(id),
  generated_at timestamptz not null default now(),
  unique (market_id, period)
);
alter table intl.pnl_packs enable row level security;
create policy pp_read on intl.pnl_packs for select using (intl.can_see_market(market_id));
grant select on intl.pnl_packs to authenticated;
grant all on intl.pnl_packs to service_role;

create table intl.briefings (
  id          uuid primary key default gen_random_uuid(),
  week_start  date not null unique,          -- Monday
  body        text not null,                 -- markdown
  sources     jsonb not null default '[]',
  generated_at timestamptz not null default now()
);
alter table intl.briefings enable row level security;
-- the weekly briefing covers every market; only users who see all markets read it
create policy br_read on intl.briefings for select using (
  intl.is_user() and exists (select 1 from intl.profiles p where p.id = auth.uid() and (p.role = 'admin' or p.all_markets)));
grant select on intl.briefings to authenticated;
grant all on intl.briefings to service_role;
