-- Did the team agree with the Hub's recommendation? One row each time a person decides an item the Hub had
-- recommended on (document findings, compliance dates, urgent problems, fee terms, suggested contacts). Kept even
-- when the item itself goes (a set-aside contact is deleted). Feeds the learning loop (disagreements teach) and the
-- Learning page's "how good are the recommendations" table.
create table intl.rec_outcomes (
  id             uuid primary key default gen_random_uuid(),
  source         text not null check (source in ('document','compliance','urgent','fee','contact')),
  item_ref       text not null,                 -- e.g. review id:finding id, contact id
  market_id      uuid references intl.markets(id) on delete set null,
  title          text not null,
  rec_action     text not null check (rec_action in ('accept','keep')),
  rec_confidence text not null,
  rec_reason     text,
  decision       text not null check (decision in ('accept','keep')),
  agreed         boolean generated always as (rec_action = decision) stored,
  decided_by     text,                          -- the person's name
  decided_at     timestamptz not null default now()
);
create index on intl.rec_outcomes (decided_at desc);
alter table intl.rec_outcomes enable row level security;
create policy ro_read on intl.rec_outcomes for select using (intl.is_admin());
grant select on intl.rec_outcomes to authenticated;
grant all on intl.rec_outcomes to service_role;
