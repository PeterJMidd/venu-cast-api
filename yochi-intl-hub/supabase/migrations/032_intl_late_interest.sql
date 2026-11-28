-- Late-payment interest on partner invoices.
--  * late_payment_terms: per market, what the executed agreement says (rate, compounding,
--    when royalties are due), with the clause quoted; used only once a person confirms it
--  * fee_invoices: royalty invoices are now held too (kind 'royalty'), with the
--    contractual due date and the interest accrued, refreshed daily
create table intl.late_payment_terms (
  market_id     uuid primary key references intl.markets(id) on delete cascade,
  status        text not null default 'searching' check (status in ('searching','proposed','confirmed','none_found','failed')),
  rate_pct      numeric(7,3),                 -- per year
  rate_basis    text,                         -- e.g. "RBA cash rate + 4%" when the rate floats
  compounding   text check (compounding in ('simple','monthly','daily')),
  royalty_due_day int check (royalty_due_day between 1 and 31),  -- day of the month after the sales month
  fee_due_rule  text,                         -- other fees, in words
  clause_ref    text,
  quote         text,
  document_title text,
  document_url  text,
  notes         text,
  error         text,
  searched_at   timestamptz,
  confirmed_by  text,
  confirmed_at  timestamptz
);
alter table intl.late_payment_terms enable row level security;
create policy lpt_read on intl.late_payment_terms for select using (intl.can_see_market(market_id));
grant select on intl.late_payment_terms to authenticated;
grant all on intl.late_payment_terms to service_role;

alter table intl.fee_invoices drop constraint if exists fee_invoices_kind_check;
alter table intl.fee_invoices add constraint fee_invoices_kind_check
  check (kind in ('one_off','advance','credit','header_only','royalty'));
alter table intl.fee_invoices
  add column period            date,          -- royalty: the sales month
  add column contract_due_date date,          -- when the agreement says it is due (may be earlier than Xero's)
  add column days_late         int,
  add column interest_accrued  numeric(16,2),
  add column interest_note     text,
  add column chase_action_id   uuid references intl.actions(id) on delete set null;
