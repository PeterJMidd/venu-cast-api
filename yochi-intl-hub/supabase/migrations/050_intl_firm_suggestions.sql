-- Suggested firms: contacts whose email domain matches no firm in the register. The Hub proposes either adding the
-- domain to an existing firm (e.g. nevett-ford.com.au -> Nevett Ford Lawyers) or a new firm entry (NAB, Wellers,
-- Hilb Group ...), with category, country and what they do for us. Accepting links the people and starts tracking
-- the firm's fees and email; nothing is added until a person accepts.
create table intl.firm_suggestions (
  id          uuid primary key default gen_random_uuid(),
  domain      text not null unique,
  kind        text not null check (kind in ('add_domain','new_firm')),
  firm_id     uuid references intl.firms(id) on delete cascade,    -- add_domain: the existing firm
  name        text,
  category    text check (category in ('legal','tax','accounting','audit','partner','bank','government','consultant','supplier','internal')),
  country     text,
  handles     text,
  markets     text[] not null default '{}',
  people      int not null default 0,
  reason      text,
  status      text not null default 'pending' check (status in ('pending','accepted','dismissed')),
  decided_by  text,
  decided_at  timestamptz,
  created_at  timestamptz not null default now()
);
alter table intl.firm_suggestions enable row level security;
create policy fs_read on intl.firm_suggestions for select using (intl.is_admin());
grant select on intl.firm_suggestions to authenticated;
grant all on intl.firm_suggestions to service_role;
