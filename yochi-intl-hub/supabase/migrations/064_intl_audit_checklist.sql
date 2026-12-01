-- Market audit checklist: for every market (and the group), what the law requires of our entities - tax, company law,
-- payroll and employment, accounting and audit, licences and regulatory, and agreements - as a tick-box list:
-- LODGED (done with the authority / partner), CHECKED (someone reviewed it) and SAVED (a copy is in SharePoint, linked).
-- The research agent drafts each market's list (lib/auditchecklist.ts); people tick it. Every change is in audit_log.
-- (064: 063 is used by an unmerged branch.)

create table intl.audit_items (
  id            uuid primary key default gen_random_uuid(),
  market_id     uuid references intl.markets(id) on delete cascade,   -- null = group (Australian entities, international side)
  area          text not null check (area in ('tax','company','payroll','accounting','regulatory','agreements')),
  title         text not null,
  detail        text,                        -- what is required, in plain words
  legal_basis   text,                        -- the law or rule, quoted briefly
  source_url    text,                        -- official source for the rule
  authority     text,                        -- IRAS, HMRC, IRS, Companies House, ACRA, the partner ...
  entity        text,                        -- which legal entity it applies to
  owed_by       text not null default 'us' check (owed_by in ('us','partner')),
  frequency     text not null default 'annual' check (frequency in ('once','monthly','quarterly','half_yearly','annual','ongoing')),
  period        text,                        -- the period the ticks cover: "FY2026", "Nov-26", "On incorporation"
  due_date      date,
  evidence      text,                        -- what copy must be kept in SharePoint
  applies       text not null default 'yes' check (applies in ('yes','uncertain','na')),
  na_reason     text,
  confidence    text not null default 'medium' check (confidence in ('high','medium','low')),
  -- the three ticks (who and when are stamped by the trigger below)
  lodged        boolean not null default false,
  lodged_on     date,
  lodged_by     text,
  checked       boolean not null default false,
  checked_by    text,
  checked_at    timestamptz,
  saved         boolean not null default false,
  saved_url     text,
  saved_name    text,
  saved_by      text,
  saved_at      timestamptz,
  notes         text,
  -- the Hub's best match for the saved copy, from the SharePoint index, waiting for a person to confirm
  suggested_url    text,
  suggested_name   text,
  suggested_reason text,
  obligation_id uuid references intl.obligations(id) on delete set null,
  run_id        uuid,
  source        text not null default 'research' check (source in ('research','manual')),
  sort          int not null default 100,
  created_at    timestamptz not null default now(),
  updated_at    timestamptz not null default now()
);
create unique index audit_items_one on intl.audit_items (coalesce(market_id, '00000000-0000-0000-0000-000000000000'::uuid), area, lower(title));
create index on intl.audit_items (market_id, area, sort);

-- one research run per market: queued by a person, worked by the agents cron
create table intl.audit_runs (
  id          uuid primary key default gen_random_uuid(),
  market_id   uuid references intl.markets(id) on delete cascade,
  status      text not null default 'queued' check (status in ('queued','running','done','failed')),
  research    text,
  added       int not null default 0,
  updated     int not null default 0,
  error       text,
  created_by  uuid references intl.profiles(id),
  created_at  timestamptz not null default now(),
  started_at  timestamptz,
  finished_at timestamptz
);
create index on intl.audit_runs (market_id, created_at desc);

-- who ticked what, and when: stamped from the signed-in person (service-role writes keep what they set)
create or replace function intl.audit_items_stamp() returns trigger
language plpgsql security definer set search_path = intl, public as $$
declare who text := coalesce((select coalesce(full_name, email) from intl.profiles where id = auth.uid()), new.lodged_by, 'the Hub');
begin
  new.updated_at := now();
  if new.lodged and not coalesce(old.lodged, false) then new.lodged_by := coalesce(nullif(new.lodged_by, old.lodged_by), who); new.lodged_on := coalesce(new.lodged_on, current_date); end if;
  if not new.lodged then new.lodged_by := null; new.lodged_on := null; end if;
  if new.checked and not coalesce(old.checked, false) then new.checked_by := who; new.checked_at := now(); end if;
  if not new.checked then new.checked_by := null; new.checked_at := null; end if;
  if new.saved and not coalesce(old.saved, false) then new.saved_by := who; new.saved_at := now(); end if;
  if not new.saved then new.saved_by := null; new.saved_at := null; end if;
  return new;
end $$;
create trigger trg_audit_items_stamp before update on intl.audit_items for each row execute function intl.audit_items_stamp();
create trigger trg_audit after insert or update or delete on intl.audit_items for each row execute function intl.audit();

alter table intl.audit_items enable row level security;
create policy aud_read  on intl.audit_items for select using (intl.can_see_market(market_id));
create policy aud_write on intl.audit_items for update
  using (intl.can_write() and intl.can_see_market(market_id))
  with check (intl.can_write() and intl.can_see_market(market_id));
grant select, update on intl.audit_items to authenticated;
grant all on intl.audit_items to service_role;

alter table intl.audit_runs enable row level security;
create policy audr_read on intl.audit_runs for select using (intl.is_user() and (market_id is null or intl.can_see_market(market_id)));
grant select on intl.audit_runs to authenticated;
grant all on intl.audit_runs to service_role;
