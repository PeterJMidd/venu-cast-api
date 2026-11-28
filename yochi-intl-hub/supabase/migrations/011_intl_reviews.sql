-- Monthly market reviews (one per market per month) and the group review
-- across all markets (market_id null).
create table intl.market_reviews (
  id          uuid primary key default gen_random_uuid(),
  market_id   uuid references intl.markets(id) on delete cascade,   -- null = group review
  period      date not null,                                        -- first day of the month
  rag         text check (rag in ('green','amber','red')),
  body        text not null,                                        -- markdown
  data        jsonb not null default '{}',                          -- the facts it was written from
  generated_by uuid references intl.profiles(id),
  generated_at timestamptz not null default now()
);
create unique index market_reviews_one_per_month on intl.market_reviews (coalesce(market_id, '00000000-0000-0000-0000-000000000000'::uuid), period);
alter table intl.market_reviews enable row level security;
-- market reviews follow market access; the group review needs all-market access
create policy mr_read on intl.market_reviews for select using (
  case when market_id is null
    then intl.is_user() and exists (select 1 from intl.profiles p where p.id = auth.uid() and (p.role = 'admin' or p.all_markets))
    else intl.can_see_market(market_id) end);
grant select on intl.market_reviews to authenticated;
grant all on intl.market_reviews to service_role;
