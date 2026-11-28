-- Up-front and milestone fees from the executed agreements, matched to Yochi IP's
-- Xero invoices: what has been billed, what is outstanding, what is not billed yet.

-- invoices now cover every non-royalty income line (49050 franchise income and
-- 21100 income received in advance), credit notes, and invoice headers from
-- before line detail exists in the lake (matched by amount only).
alter table intl.fee_invoices add column kind text not null default 'one_off'
  check (kind in ('one_off','advance','credit','header_only'));

create table intl.fee_schedule (
  id            uuid primary key default gen_random_uuid(),
  market_id     uuid not null references intl.markets(id) on delete cascade,
  key           text not null unique,             -- market:fee_type:amount:currency:clause
  fee_type      text not null,
  label         text not null,
  amount        numeric(16,2) not null,
  currency      text,
  due_rule      text,
  clause        text,
  pattern       text not null default 'one_off'
                check (pattern in ('one_off','per_store','conditional','total')),
  source        text not null default 'agreement' check (source in ('agreement','hub')),
  document_url  text,
  -- matching (refreshed by the fee check)
  matched       text[] not null default '{}',     -- invoice numbers found automatically
  billed        numeric(16,2) not null default 0,
  paid          numeric(16,2) not null default 0,
  outstanding   numeric(16,2) not null default 0,
  status        text not null default 'not_found'
                check (status in ('billed','part','not_found','info')),
  -- admin decisions (kept across refreshes)
  linked        text[] not null default '{}',     -- invoice numbers linked by hand
  state         text check (state in ('not_due','waived','n_a')),
  note          text,
  decided_by    text,
  is_current    boolean not null default true,    -- false once no longer in the latest agreement read
  refreshed_at  timestamptz not null default now()
);
create index on intl.fee_schedule(market_id);
alter table intl.fee_schedule enable row level security;
create policy fs_read on intl.fee_schedule for select using (intl.can_see_market(market_id));
grant select on intl.fee_schedule to authenticated;
grant all on intl.fee_schedule to service_role;
