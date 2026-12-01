-- Market entry audit, part 2 (next to the law-and-lodgements checklist in 064):
--  * DOCUMENTS: every document a market entry should hold - formation, governance, agreements, property, IP,
--    licences and registrations, banking, insurance, finance, plans, employment - with its SharePoint link,
--    whether it is executed, and any issue to note. Rows with status not_found are documents we should hold but
--    could not find saved.
--  * SETUP: advisers (accountant, tax, legal, company secretary, auditor, payroll, bank, insurance), systems
--    (accounting, POS, inventory, payroll, rostering, payments, loyalty, reporting to Yo-Chi, food safety, banking)
--    and operations (sites, registered office, officers, insurance in force).
-- Drafted by a review of the SharePoint records (scripts/docaudit-load.ts); people correct the status and tick
-- REVIEWED. Every change is in audit_log.

create table intl.audit_records (
  id            uuid primary key default gen_random_uuid(),
  market_id     uuid references intl.markets(id) on delete cascade,   -- null = group (Australian entities)
  section       text not null check (section in ('documents','setup')),
  category      text not null check (category in (
                  'formation','governance','agreements','property','ip','regulatory','banking','insurance','finance','plans','employment',
                  'advisers','systems','operations')),
  title         text not null,
  counterparty  text,                       -- documents: other party / authority; setup: provider (firm or product)
  doc_date      date,
  status        text not null check (status in (
                  'executed','part_signed','unsigned','draft','superseded','not_found','not_needed','unclear',   -- documents
                  'in_place','partial','missing','unknown')),                                                   -- setup ('not_needed' shared)
  sharepoint_path text,                     -- relative to 1.International Confidential
  url           text,                       -- SharePoint link
  issues        text,                       -- what to act on
  notes         text,                       -- supporting detail (key terms, where the signature was seen, who runs it)
  reviewed      boolean not null default false,   -- a person has checked this row
  reviewed_by   text,
  reviewed_at   timestamptz,
  issue_cleared boolean not null default false,   -- the issue has been dealt with
  cleared_by    text,
  cleared_at    timestamptz,
  source        text not null default 'review' check (source in ('review','manual')),
  sort          int not null default 100,
  created_at    timestamptz not null default now(),
  updated_at    timestamptz not null default now(),
  constraint audit_records_url_chk check (url is null or url ~* '^https://')
);
create unique index audit_records_one on intl.audit_records (coalesce(market_id, '00000000-0000-0000-0000-000000000000'::uuid), section, category, lower(title));
create index on intl.audit_records (market_id, section, category, sort);

-- the review's overall read of each market's records
create table intl.audit_record_reviews (
  id          uuid primary key default gen_random_uuid(),
  market_id   uuid references intl.markets(id) on delete cascade,
  summary     text not null,
  reviewed_on date not null default current_date,
  created_at  timestamptz not null default now()
);
create index on intl.audit_record_reviews (market_id, created_at desc);

create or replace function intl.audit_records_stamp() returns trigger
language plpgsql security definer set search_path = intl, public as $$
declare who text := coalesce((select coalesce(full_name, email) from intl.profiles where id = auth.uid()), 'the Hub');
begin
  new.updated_at := now();
  if new.reviewed and not coalesce(old.reviewed, false) then new.reviewed_by := who; new.reviewed_at := now(); end if;
  if not new.reviewed then new.reviewed_by := null; new.reviewed_at := null; end if;
  if new.issue_cleared and not coalesce(old.issue_cleared, false) then new.cleared_by := who; new.cleared_at := now(); end if;
  if not new.issue_cleared then new.cleared_by := null; new.cleared_at := null; end if;
  return new;
end $$;
create trigger trg_audit_records_stamp before insert or update on intl.audit_records for each row execute function intl.audit_records_stamp();
create trigger trg_audit after insert or update or delete on intl.audit_records for each row execute function intl.audit();

alter table intl.audit_records enable row level security;
create policy audrec_read   on intl.audit_records for select using (intl.can_see_market(market_id));
create policy audrec_insert on intl.audit_records for insert with check (intl.can_write() and intl.can_see_market(market_id));
create policy audrec_update on intl.audit_records for update
  using (intl.can_write() and intl.can_see_market(market_id))
  with check (intl.can_write() and intl.can_see_market(market_id));
create policy audrec_delete on intl.audit_records for delete using (intl.is_admin());
grant select, insert, update, delete on intl.audit_records to authenticated;
grant all on intl.audit_records to service_role;

alter table intl.audit_record_reviews enable row level security;
create policy audrev_read on intl.audit_record_reviews for select using (intl.can_see_market(market_id));
grant select on intl.audit_record_reviews to authenticated;
grant all on intl.audit_record_reviews to service_role;
