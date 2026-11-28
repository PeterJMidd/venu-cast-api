-- Store register per market, royalties per store, and royalty minimum checks.

create table intl.stores (
  id          uuid primary key default gen_random_uuid(),
  market_id   uuid not null references intl.markets(id) on delete cascade,
  name        text not null,
  aliases     text[] not null default '{}',   -- other names used on invoices / POS
  status      text not null default 'trading' check (status in ('pipeline','in_build','trading','closed')),
  opened_on   date,                            -- first trading day (agreement year starts here)
  closed_on   date,
  minimum_applies boolean not null default true,
  notes       text,
  created_at  timestamptz not null default now(),
  unique (market_id, name)
);
alter table intl.stores enable row level security;
create policy st_read  on intl.stores for select using (intl.can_see_market(market_id));
create policy st_write on intl.stores for all
  using (intl.can_write() and intl.can_see_market(market_id))
  with check (intl.can_write() and intl.can_see_market(market_id));
grant select, insert, update, delete on intl.stores to authenticated;
grant all on intl.stores to service_role;

create table intl.royalty_lines (
  id            uuid primary key default gen_random_uuid(),
  market_id     uuid not null references intl.markets(id) on delete cascade,
  store_id      uuid references intl.stores(id) on delete set null,
  period        date not null,
  outlet        text,
  basis         numeric(16,2),
  rate_pct      numeric(6,3),
  invoiced      numeric(16,2),
  currency      text,
  invoice_number text not null,
  checked_at    timestamptz not null default now(),
  unique (invoice_number, period, outlet)
);
alter table intl.royalty_lines enable row level security;
create policy rl_read on intl.royalty_lines for select using (intl.can_see_market(market_id));
grant select on intl.royalty_lines to authenticated;
grant all on intl.royalty_lines to service_role;

create table intl.minimum_checks (
  id            uuid primary key default gen_random_uuid(),
  market_id     uuid not null references intl.markets(id) on delete cascade,
  store_id      uuid not null references intl.stores(id) on delete cascade,
  year_start    date not null,          -- agreement year for this store
  minimum       numeric(16,2) not null,
  currency      text,
  royalty_to_date numeric(16,2),
  days_elapsed  int,
  prorata_due   numeric(16,2),
  projected     numeric(16,2),
  status        text not null check (status in ('on_track','at_risk','shortfall','too_early','n/a')),
  notes         text,
  checked_at    timestamptz not null default now(),
  unique (store_id, year_start)
);
alter table intl.minimum_checks enable row level security;
create policy mc_read on intl.minimum_checks for select using (intl.can_see_market(market_id));
grant select on intl.minimum_checks to authenticated;
grant all on intl.minimum_checks to service_role;

-- seed: stores seen on royalty invoices / POS, plus the known pipeline
insert into intl.stores (market_id, name, aliases, status, opened_on, notes)
select m.id, v.name, v.aliases::text[], v.status, v.opened::date, v.notes
from (values
  ('SG',     'Star Vista',      '{}', 'trading',  null,         'Opening date to confirm'),
  ('SG',     'Orchard Central', '{}', 'trading',  null,         'Opening date to confirm'),
  ('SG',     'Westgate',        '{}', 'trading',  '2026-09-01', 'First trading month Sep 2026 (confirm day)'),
  ('SG',     'Katong',          '{}', 'pipeline', null,         null),
  ('UK',     'Notting Hill',    '{"Notting Hill Gate"}', 'trading', '2026-08-01', 'Opening month Aug 2026 (confirm day)'),
  ('UK',     'Clapham',         '{}', 'pipeline', null,         null),
  ('US-TX',  'Lovers Lane',     '{"5710 West Lovers Lane, Suite 101"}', 'trading', '2026-10-01', 'Soft trading late Sep 2026'),
  ('US-TX',  'North Park',      '{}', 'in_build', null,         null),
  ('US-FL',  'Lincoln Road',    '{}', 'in_build', null,         null),
  ('US-FL',  'Coral Gables',    '{}', 'pipeline', null,         null),
  ('SEA-TH', 'CentralWorld',    '{"Central World"}', 'trading', '2026-10-23', 'First trading day per royalty invoice'),
  ('SEA-MY', 'TRX Kuala Lumpur','{"TRX","TRX KL"}', 'in_build', null, null)
) as v(code, name, aliases, status, opened, notes)
join intl.markets m on m.code = v.code;
