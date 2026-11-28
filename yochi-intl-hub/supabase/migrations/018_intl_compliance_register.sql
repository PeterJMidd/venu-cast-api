-- Compliance register: every statutory / tax filing deadline (an event raised
-- from an obligation) is tracked to completion with a copy of what was filed.

-- each deadline occurrence: status, when filed, reference and the copy
alter table intl.events
  add column status    text not null default 'open' check (status in ('open','in_progress','filed','not_required')),
  add column filed_on  date,
  add column filed_by  text,
  add column reference text,
  add column period_label text,
  add column document_id uuid references intl.documents(id) on delete set null;
create index on intl.events(obligation_id, status);

-- what each obligation is, who it's lodged with, and what copy we keep
alter table intl.obligations
  add column entity    text,      -- legal entity that files
  add column authority text,      -- IRAS, HMRC, IRS, ATO, ACRA, Companies House...
  add column evidence  text,      -- the copy to keep on file
  add column needs_copy boolean not null default true;

-- documents: filing evidence types
alter table intl.documents drop constraint documents_doc_type_check;
alter table intl.documents add constraint documents_doc_type_check check (doc_type in
  ('agreement','invoice','approval','filing','certificate','declaration','due_diligence','bank','board','corporate','plan','correspondence','other'));

-- describe the existing obligations (dates still flagged for adviser verification)
update intl.obligations set authority = v.authority, entity = v.entity, evidence = v.evidence, needs_copy = v.copy
from (values
  ('UK VAT return', 'HMRC', 'I Love Yochi Ltd', 'VAT return submission receipt', true),
  ('UK CT61 return (royalty withholding)', 'HMRC', 'I Love Yochi Ltd', 'CT61 return and payment confirmation (WHT on royalties to Yochi IP)', true),
  ('UK CT600 corporate tax return', 'HMRC', 'I Love Yochi Ltd', 'CT600 submission receipt and computation', true),
  ('Companies House confirmation statement', 'Companies House', 'I Love Yochi Ltd', 'Confirmation statement filing receipt', true),
  ('Florida annual report (Sunbiz)', 'Florida Division of Corporations', 'Yochi Florida LLC', 'Annual report filing receipt', true),
  ('Florida sales tax return', 'Florida Department of Revenue', 'Yochi Florida LLC', 'Sales tax return confirmation', true),
  ('Federal partnership / corporate return', 'IRS', 'YoChi Texas, LLC', 'Filed return (1065 / 1120) and acceptance', true),
  ('Texas franchise tax report', 'Texas Comptroller', 'YoChi Texas, LLC', 'Franchise tax report / no-tax-due confirmation', true),
  ('Forms 1042 / 1042-S — US payers file and deposit', 'IRS', 'US payers (Texas, Florida)', 'Form 1042-S copies showing tax withheld for Yochi IP', true),
  ('Delaware LLC annual tax (Yochi USA LLC)', 'Delaware Division of Corporations', 'Yochi USA LLC', 'Annual tax payment receipt', true),
  ('Singapore S45 withholding — e-file and pay 10%', 'IRAS', 'Yochi Asia Pte Ltd', 'S45 acknowledgement and payment slip (WHT on royalties to Yochi IP)', true),
  ('Singapore GST F5 return', 'IRAS', 'Yochi Asia Pte Ltd', 'GST F5 acknowledgement', true),
  ('Singapore Form C corporate tax return', 'IRAS', 'Yochi Asia Pte Ltd', 'Form C acknowledgement and notice of assessment', true),
  ('ACRA annual return', 'ACRA', 'Yochi Asia Pte Ltd', 'Annual return filing receipt (BizFile)', true),
  ('International dealings schedule with FY26 returns', 'ATO', 'Yochi IP Pty Ltd', 'Lodged schedule with the FY26 company return', true)
) v(title, authority, entity, evidence, copy)
where intl.obligations.title = v.title;
update intl.obligations set needs_copy = false
where title ilike '%P&L meeting%' or title ilike '%royalty%' or title ilike '%invoic%' or title ilike '%P&Ls%' or title ilike '%annual review%';

-- statutory items not yet in the calendar (dates to be confirmed with advisers)
insert into intl.obligations (market_id, stream, title, description, frequency, first_due, owner_text, entity, authority, evidence, needs_verification)
select (select id from intl.markets where code = v.market), v.stream, v.title, v.descr, v.freq, v.due::date, v.owner, v.entity, v.authority, v.evidence, true
from (values
  ('UK', 'statutory', 'UK annual accounts filed at Companies House', 'Statutory accounts due 9 months after the financial year end.', 'annual', '2027-03-31', 'In-market accountant', 'I Love Yochi Ltd', 'Companies House', 'Filed accounts and filing receipt'),
  ('SG', 'statutory', 'Singapore AGM and financial statements', 'AGM within 6 months of year end; financial statements laid before members (audit unless exempt).', 'annual', '2027-06-30', 'Company secretary', 'Yochi Asia Pte Ltd', 'ACRA', 'Signed financial statements and AGM minutes / resolution'),
  ('SEA', 'statutory', 'Yochi SEA Pte Ltd ACRA annual return', 'Annual return lodged via BizFile after the AGM.', 'annual', '2027-06-30', 'Company secretary', 'Yochi SEA Pte Ltd', 'ACRA', 'Annual return filing receipt'),
  ('SEA', 'tax', 'Yochi SEA Pte Ltd Form C / C-S corporate tax return', 'Singapore corporate income tax return for the master franchisee.', 'annual', '2027-11-30', 'In-market accountant', 'Yochi SEA Pte Ltd', 'IRAS', 'Form C acknowledgement and notice of assessment'),
  ('SEA', 'tax', 'SEA S45 withholding on royalties to Yochi IP', 'Payer files S45 and pays WHT by the 15th of the second month after each royalty payment.', 'monthly', '2026-12-15', 'Finance', 'Yochi SEA Pte Ltd', 'IRAS', 'S45 acknowledgement and payment slip'),
  ('US', 'tax', 'Form 5472 / pro forma 1120 (foreign-owned US LLC)', 'Information return for a foreign-owned disregarded entity, if applicable.', 'annual', '2027-04-15', 'US accountant', 'Yochi USA LLC', 'IRS', 'Filed Form 5472 and pro forma 1120'),
  (null, 'tax', 'Yochi IP: foreign income tax offset claimed in the company return', 'Claim every foreign WHT credit for the income year - FITO cannot be carried forward. Reconcile to the WHT register.', 'annual', '2027-10-31', 'Blue Rock', 'Yochi IP Pty Ltd', 'ATO', 'Lodged return with the FITO workings and WHT register export')
) v(market, stream, title, descr, freq, due, owner, entity, authority, evidence)
where not exists (select 1 from intl.obligations o where o.title = v.title);

-- a done action means the deadline was met; carry that across once
update intl.events e set status = 'filed', filed_on = coalesce(a.completed_at::date, e.starts_on)
from intl.actions a where e.action_id = a.id and a.status = 'done' and e.status = 'open';

select intl.generate_events();

-- keep the deadline and its action in step
create or replace function intl.sync_event_from_action() returns trigger
language plpgsql security definer set search_path = intl, public as $$
begin
  if new.status = 'done' and old.status is distinct from 'done' then
    update intl.events set status = 'filed', filed_on = coalesce(filed_on, coalesce(new.completed_at::date, current_date))
    where action_id = new.id and status in ('open','in_progress');
  end if;
  return new;
end $$;
create trigger actions_sync_event after update of status on intl.actions
for each row execute function intl.sync_event_from_action();

create or replace function intl.sync_action_from_event() returns trigger
language plpgsql security definer set search_path = intl, public as $$
begin
  if new.action_id is not null and new.status in ('filed','not_required') and old.status is distinct from new.status then
    update intl.actions set status = case when new.status = 'filed' then 'done' else 'cancelled' end
    where id = new.action_id and status not in ('done','cancelled');
  end if;
  return new;
end $$;
create trigger events_sync_action after update of status on intl.events
for each row execute function intl.sync_action_from_event();
