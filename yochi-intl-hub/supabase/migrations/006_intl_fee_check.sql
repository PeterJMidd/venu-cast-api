-- =====================================================================
-- Monthly fee & recharge check: what the agreements say vs what Yochi IP
-- invoiced (Xero org 15) vs the partner's own sales (their Xero / Toast).
-- =====================================================================

alter table intl.markets
  add column xero_contacts text[] not null default '{}',   -- contact names in Yochi IP's Xero
  add column sales_source text;                              -- 'xero:<org id>' | 'toast' | null

update intl.markets set xero_contacts = '{"Yochi Asia Pte Ltd"}', sales_source = 'xero:11' where code = 'SG';
update intl.markets set xero_contacts = '{"I Love Yochi Ltd"}',   sales_source = 'xero:8'  where code = 'UK';
update intl.markets set xero_contacts = '{"YoChi Texas, LLC"}',   sales_source = 'toast'   where code = 'US-TX';
update intl.markets set xero_contacts = '{"YOCHI Florida LLC"}'                             where code = 'US-FL';
update intl.markets set xero_contacts = '{"YOCHI SEA PTE. LTD."}'                           where code = 'SEA';
update intl.markets set xero_contacts = '{"The Infinity Saga Limited"}'                     where code = 'HK';

create table intl.fee_checks (
  id            uuid primary key default gen_random_uuid(),
  market_id     uuid not null references intl.markets(id) on delete cascade,
  period        date not null,                -- first day of the month checked
  fee_type      text not null default 'royalty',
  currency      text,
  partner_sales numeric(16,2),                -- from the partner's own books
  invoiced_basis numeric(16,2),               -- sales stated on the invoices
  rate_pct      numeric(6,3),                 -- rate in the agreement
  invoice_rate_pct numeric(6,3),              -- rate stated on the invoices
  expected      numeric(16,2),                -- partner_sales x agreement rate
  invoiced      numeric(16,2),                -- invoice subtotals (original currency)
  paid          numeric(16,2),
  withheld      numeric(16,2),                -- credited (e.g. withholding tax)
  outstanding   numeric(16,2),
  invoice_numbers text,
  status        text not null check (status in ('ok','check','variance','missing','overdue','pending','info')),
  notes         text,
  checked_at    timestamptz not null default now(),
  unique (market_id, period, fee_type)
);
alter table intl.fee_checks enable row level security;
create policy fc_read on intl.fee_checks for select using (intl.can_see_market(market_id));
grant select on intl.fee_checks to authenticated;
grant all on intl.fee_checks to service_role;

-- one-off fees (franchise, territory, development, design) as invoiced
create table intl.fee_invoices (
  invoice_number text primary key,
  market_id     uuid references intl.markets(id) on delete cascade,
  contact       text,
  invoice_date  date,
  due_date      date,
  status        text,
  currency      text,
  subtotal      numeric(16,2),
  paid          numeric(16,2),
  credited      numeric(16,2),
  outstanding   numeric(16,2),
  account       text,
  description   text,
  checked_at    timestamptz not null default now()
);
alter table intl.fee_invoices enable row level security;
create policy fi_read on intl.fee_invoices for select using (intl.can_see_market(market_id));
grant select on intl.fee_invoices to authenticated;
grant all on intl.fee_invoices to service_role;

-- issues raised by automated checks carry a key so they are updated, not duplicated
alter table intl.issues add column source_ref text unique;
