-- Xero supplier names for firms: a firm's fees come from the Xero suppliers listed in firms.xero_names. Firms with
-- none (and new firms) show $0. The Hub proposes the Xero suppliers that are the same organisation and the same
-- service line (e.g. "Arthur J. Gallagher & Co (Aus) Limited" for Gallagher, not a Gallagher Bassett workers-comp
-- account; a landlord agent's NYC leasing, not its Australian property management). Accepting adds the name.
create table intl.xero_name_suggestions (
  id          uuid primary key default gen_random_uuid(),
  firm_id     uuid not null references intl.firms(id) on delete cascade,
  xero_name   text not null,
  spend       numeric(16,2),          -- AUD ex GST since 1 Jan 2025 (Australian entities)
  invoices    int,
  entities    text,
  reason      text,
  status      text not null default 'pending' check (status in ('pending','accepted','dismissed')),
  decided_by  text,
  decided_at  timestamptz,
  created_at  timestamptz not null default now(),
  unique (firm_id, xero_name)
);
alter table intl.xero_name_suggestions enable row level security;
create policy xn_read on intl.xero_name_suggestions for select using (intl.is_admin());
grant select on intl.xero_name_suggestions to authenticated;
grant all on intl.xero_name_suggestions to service_role;
