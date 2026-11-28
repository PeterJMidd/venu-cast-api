-- Withholding tax deducted by partners from Yochi IP invoices (Xero 835
-- Withholding Tax Receivable): one row per credit note, with its certificate
-- and whether the foreign income tax offset has been claimed. Australian FITO
-- cannot be carried forward, so an unclaimed credit is lost at year end.
create table intl.wht_items (
  org            int  not null,
  credit_note    text not null,
  market_id      uuid references intl.markets(id) on delete set null,
  contact        text,
  txn_date       date not null,
  period         date,                 -- royalty month the deduction relates to
  outlet         text,
  description    text,
  amount_aud     numeric(16,2) not null,
  amount_ccy     numeric(16,2),
  currency       text,
  income_year    text not null,        -- Australian income year, e.g. FY27
  -- kept across refreshes
  certificate_status text not null default 'missing' check (certificate_status in ('missing','requested','received')),
  certificate_url text,
  certificate_ref text,
  claimed        boolean not null default false,
  note           text,
  updated_by     text,
  refreshed_at   timestamptz not null default now(),
  primary key (org, credit_note)
);
create index on intl.wht_items(market_id);
alter table intl.wht_items enable row level security;
create policy wht_read on intl.wht_items for select using (intl.can_see_market(market_id));
grant select on intl.wht_items to authenticated;
grant all on intl.wht_items to service_role;
