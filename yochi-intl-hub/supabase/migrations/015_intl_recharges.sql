-- Recharges: costs the Australian entities pay on a market's behalf are coded to a
-- re-bill account per market; recharge invoices to the partner clear it. What is
-- left in the account has not been recharged. Oldest costs are treated as
-- recovered first, so what remains open is the newest spend.

create table intl.recharge_accounts (
  org           int  not null,               -- Xero organisation in the lake
  org_name      text not null,
  account_code  text not null,
  label         text not null,
  market_id     uuid references intl.markets(id) on delete set null,  -- null = Yochi IP / group
  enabled       boolean not null default true,
  primary key (org, account_code)
);

create table intl.recharge_lines (
  id            bigserial primary key,
  org           int not null,
  account_code  text not null,
  market_id     uuid references intl.markets(id) on delete cascade,
  txn_date      date not null,
  source        text,
  contact       text,
  description   text,
  invoice_number text,
  amount        numeric(16,2) not null,      -- + cost incurred, - recovered (AUD)
  open_amount   numeric(16,2) not null default 0,  -- cost still not recharged
  age_days      int
);
create index on intl.recharge_lines(org, account_code);

create table intl.recharge_summary (
  org           int not null,
  account_code  text not null,
  market_id     uuid references intl.markets(id) on delete cascade,
  label         text not null,
  costs         numeric(16,2) not null default 0,
  recovered     numeric(16,2) not null default 0,
  unrecovered   numeric(16,2) not null default 0,
  aged_60       numeric(16,2) not null default 0,   -- unrecovered and older than 60 days
  oldest_open   date,
  last_recovery date,
  overdue_invoices int not null default 0,
  overdue_amount numeric(16,2) not null default 0,
  checked_at    timestamptz not null default now(),
  primary key (org, account_code)
);

create table intl.recharge_invoices (
  org           int not null,
  invoice_number text not null,
  market_id     uuid references intl.markets(id) on delete cascade,
  account_code  text,
  contact       text,
  invoice_date  date,
  due_date      date,
  currency      text,
  total         numeric(16,2),
  outstanding   numeric(16,2),
  status        text,
  description   text,
  primary key (org, invoice_number)
);

alter table intl.recharge_accounts enable row level security;
alter table intl.recharge_lines    enable row level security;
alter table intl.recharge_summary  enable row level security;
alter table intl.recharge_invoices enable row level security;
create policy ra_read on intl.recharge_accounts for select using (intl.is_user());
create policy ra_admin on intl.recharge_accounts for all using (intl.is_admin()) with check (intl.is_admin());
create policy rl_read on intl.recharge_lines    for select using (case when market_id is null then intl.is_admin() else intl.can_see_market(market_id) end);
create policy rs_read on intl.recharge_summary  for select using (case when market_id is null then intl.is_admin() else intl.can_see_market(market_id) end);
create policy ri_read on intl.recharge_invoices for select using (case when market_id is null then intl.is_admin() else intl.can_see_market(market_id) end);
grant select on intl.recharge_accounts, intl.recharge_lines, intl.recharge_summary, intl.recharge_invoices to authenticated;
grant insert, update, delete on intl.recharge_accounts to authenticated;
grant all on intl.recharge_accounts, intl.recharge_lines, intl.recharge_summary, intl.recharge_invoices to service_role;
grant usage on sequence intl.recharge_lines_id_seq to service_role;

-- FY27 Xero files: Embrace the Chi (14) and Marroarchi (16)
insert into intl.recharge_accounts (org, org_name, account_code, label, market_id)
select o.org, o.name, a.code, a.label, (select id from intl.markets where code = a.market)
from (values (14, 'Embrace the Chi Pty Ltd'), (16, 'Marroarchi Pty Ltd')) o(org, name)
cross join (values ('73004', 'Re-bills - USA Texas', 'US-TX'), ('73005', 'Re-bills - Singapore', 'SG'), ('73006', 'Re-bills - UK', 'UK'),
                   ('73010', 'Re-bills - USA Florida', 'US-FL'), ('73011', 'Re-bills - South East Asia', 'SEA'),
                   ('73009', 'Re-bills IP Pty (to Yochi IP)', null)) a(code, label, market);
