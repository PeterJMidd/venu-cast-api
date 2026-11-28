-- Firms we work with internationally (law firms, tax advisers, accountants,
-- auditors, partners, banks, consultants, key suppliers), grouped by country,
-- with the people at each, what they do, fees billed (from Xero, refreshed
-- daily) and how often we hear from them (from the email feed).
create table intl.firms (
  id            uuid primary key default gen_random_uuid(),
  name          text not null unique,
  category      text not null check (category in ('legal','tax','accounting','audit','partner','bank','government','consultant','supplier','internal')),
  country       text not null,                 -- grouping on the Contacts page
  markets       text[] not null default '{}',  -- market codes they work on
  handles       text,                          -- what they do for us
  website       text,
  email_domains text[] not null default '{}',
  xero_names    text[] not null default '{}',  -- supplier names in Xero, for fees
  fee_terms     text,                          -- quoted rates / engagement terms
  notes         text,
  -- refreshed daily
  fees_fy26     numeric(16,2) not null default 0,
  fees_fy27     numeric(16,2) not null default 0,
  fees_total    numeric(16,2) not null default 0,   -- since 1 Jan 2025, AUD ex GST
  invoices      int not null default 0,
  last_invoice  date,
  fees_by_entity jsonb not null default '{}',
  emails_30d    int not null default 0,
  emails_90d    int not null default 0,
  emails_total  int not null default 0,
  last_email    date,
  refreshed_at  timestamptz,
  created_at    timestamptz not null default now()
);
alter table intl.contacts add column firm_id uuid references intl.firms(id) on delete set null;
alter table intl.contacts add column emails_90d int not null default 0;
alter table intl.firms enable row level security;
create policy firms_read on intl.firms for select using (intl.is_user());
create policy firms_write on intl.firms for all using (intl.can_write()) with check (intl.can_write());
grant select, insert, update on intl.firms to authenticated;
grant all on intl.firms to service_role;

insert into intl.firms (name, category, country, markets, handles, email_domains, xero_names, website, fee_terms) values
 -- legal and counsel
 ('BDC Law', 'legal', 'Australia', '{UK,US,US-FL,US-CA,US-NY,SEA,SEA-MY}', 'Lead counsel on international JVs and master franchise agreements: UK JV, US (Florida, California, New York), SEA / Malaysia licensing. Bruce McFarlane leads.', '{bdclaw.com.au,bdcpartners.com.au}', '{"BDC Law Pty Ltd"}', 'https://www.bdcpartners.com.au', null),
 ('Lathrop GPM', 'legal', 'USA', '{US,US-FL,US-NY,US-CA,US-TX}', 'US franchise counsel: FDDs, master franchise agreements, state franchise registrations, termination deeds.', '{lathropgpm.com}', '{"Lathrop GPM"}', 'https://www.lathropgpm.com', null),
 ('Polsinelli', 'legal', 'USA', '{US}', 'US legal work (listed in the E-2 visa US spend).', '{polsinelli.com}', '{"Polsinelli"}', 'https://www.polsinelli.com', null),
 ('Nevett Ford Lawyers', 'legal', 'Australia', '{US}', 'US visas: E-2 treaty investor and E-3 visas.', '{nevettford.com.au}', '{"Nevett Ford Lawyers"}', 'https://www.nevettford.com.au', null),
 ('Norton Rose Fulbright', 'legal', 'Australia', '{}', 'International expansion advice (2025).', '{nortonrosefulbright.com}', '{"Norton Rose Fulbright Australia"}', null, null),
 ('K&L Gates', 'legal', 'Singapore', '{SG}', 'Singapore JV (Yochi Asia) documentation (2025).', '{klgates.com}', '{"K & L Gates"}', null, null),
 ('Seed Legal', 'legal', 'Australia', '{GCC}', 'Notarial acts, authentication and UAE attestation of documents.', '{}', '{"Seed Legal Pty Ltd"}', null, null),
 ('Abu-Ghazaleh Intellectual Property (AGIP)', 'legal', 'GCC / Middle East', '{GCC}', 'GCC / UAE franchise and IP: MoU review, franchise disclosure and registration requirements.', '{agip.com}', '{"Abu Ghazaleh Intellectual"}', null, null),
 ('Axis Consultants (Thailand)', 'legal', 'Thailand', '{SEA-TH}', 'Thai legal and company advice.', '{}', '{"Axis Consultants (Thailand) Limited"}', null, null),
 ('ZICO IP', 'legal', 'Malaysia', '{SEA-MY}', 'Malaysia trade marks and interim licence (via Boost Juice SE Asia).', '{zicoip.com}', '{}', null, null),
 ('By George Legal', 'legal', 'Australia', '{}', 'International trade mark filings (Yo-Chi marks).', '{}', '{"By George Legal Pty Ltd"}', null, null),
 ('Asena Legal USA', 'legal', 'USA', '{US}', 'US legal (Asena family office LLC).', '{}', '{"Asena Legal USA"}', null, null),
 -- tax
 ('Aprio', 'tax', 'USA', '{US,US-TX,US-FL,US-NY,US-CA}', 'US tax and compliance: EINs and responsible parties (8822-B), federal and state returns, 1042-S, sales tax, payroll set-up (QSR services). Aprio Legal Americas: operating agreement / MFA review, NY filings.', '{aprio.com}', '{"Aprio","Aprio Advisory Group, LLC"}', 'https://www.aprio.com', 'Payroll quote (Nov-26): one-time set-up US$1,100, state payroll registration US$700 if needed, then US$250 a month plus US$20 per employee (Gusto).'),
 ('BlueRock', 'tax', 'Australia', '{UK,US,SG,SEA}', 'Group tax adviser: international structure and governance, FY26 tax and deferred tax, international dealings schedule.', '{thebluerock.com.au}', '{"BlueRock","BlueRock Tax Advisory Services"}', 'https://www.thebluerock.com.au', null),
 -- accounting / company secretary
 ('EQ Servcorp', 'accounting', 'Singapore', '{SG}', 'Yochi Asia company secretary and tax agent (FY26 financials, IRAS).', '{eq-servcorp.sg}', '{}', null, null),
 ('Kickstarters Virtual Assistance', 'accounting', 'Singapore', '{SG}', 'Outsourced bookkeeping, supply chain and marketing support for Yochi Asia.', '{}', '{"Kickstarters Virtual Assistance"}', null, null),
 ('Capitol Corporate Services', 'government', 'USA', '{US-TX}', 'Registered agent (Texas).', '{}', '{"Capitol Corporate Services"}', null, null),
 -- audit
 ('Crowe Audit Australia', 'audit', 'Australia', '{}', 'Agreed-upon procedures on sales reports and audit of the franchising solvency statement (FDD requirement).', '{crowe.com,crowe.com.au}', '{"Crowe Audit Australia"}', null, null),
 -- partners
 ('ETC (Janine Allis)', 'internal', 'Australia', '{}', 'Chair and investor; ETC team (Leah) supports E-2 and US investment tracking.', '{etc-etc.com.au}', '{"Allis Investments Pty Ltd ATF Allis Family Trust"}', null, null),
 ('Boost Juice SE Asia', 'partner', 'Malaysia', '{SEA,SEA-MY,SEA-TH}', 'SEA master franchisee group (Yochi SEA): Kaj Pathmanathan (CFO).', '{boostjuicebars.com.my}', '{}', null, null),
 ('Yochi Asia (Singapore JV)', 'partner', 'Singapore', '{SG}', 'Singapore JV partner (Yochi Asia Pte Ltd).', '{yochi.com.sg}', '{}', null, null),
 ('I Love Yochi Ltd (UK JV)', 'partner', 'United Kingdom', '{UK}', 'UK JV (Notting Hill, Clapham).', '{yochi.co.uk}', '{}', null, null),
 ('Yo-Chi USA team', 'partner', 'USA', '{US,US-TX,US-FL}', 'US operations team (Doug, Noel): Dallas and Florida operations, payroll, capital statements.', '{iloveyochi.com}', '{}', null, null),
 ('Vitality Thai Opco', 'partner', 'Thailand', '{SEA-TH}', 'Thailand operating company (SEA sub-franchise).', '{}', '{}', null, null),
 ('Bluestone', 'partner', 'USA', '{US-NY}', 'New York partner (Nicholas Stone).', '{}', '{}', null, null),
 ('The Infinity Saga', 'partner', 'Hong Kong', '{HK}', 'Hong Kong JV partner (paid the master franchise fee deposit).', '{}', '{}', null, null),
 -- banks
 ('Western Alliance Bank', 'bank', 'USA', '{US-CA}', 'US banking for the California LLC.', '{westernalliancebank.com}', '{}', null, null),
 -- consultants
 ('The Bungalow Design & Rendering', 'consultant', 'Australia', '{UK,US-TX,US-FL,US-NY,SEA}', 'Store design, layouts and renders for international sites (NY Williamsburg / Broadway, KL, Florida, UK).', '{}', '{"The Bungalow Design & Rendering"}', null, null),
 ('ETCH Consulting', 'consultant', 'United Kingdom', '{UK}', 'UK lease negotiation (81-85 Notting Hill Gate).', '{}', '{"ETCH Consulting"}', null, null),
 ('Illustration Limited', 'consultant', 'United Kingdom', '{UK,US-TX,SEA}', 'Murals and illustration for international stores.', '{}', '{"Illustration Limited"}', null, null),
 -- suppliers
 ('Lane & McClain Distributors', 'supplier', 'USA', '{US-TX}', 'Taylor freezers and equipment for Texas.', '{}', '{"Lane & McClain Distributors, Inc."}', null, null),
 ('Americold Logistics', 'supplier', 'Singapore', '{SG}', 'Cold storage and handling in Singapore (recharged to Yochi Asia).', '{}', '{"Americold Logistics Limited"}', null, null),
 ('Triways Logistics', 'supplier', 'Australia', '{UK,US-FL,US-TX,SG,SEA}', 'International freight.', '{}', '{"Triways Logistics (SYD) PTY LTD"}', null, null),
 ('TY Innovations', 'supplier', 'Singapore', '{SG}', 'Singapore store fit-out.', '{}', '{"TY INNOVATIONS PTE LTD"}', null, null),
 ('Corporate Traveller', 'supplier', 'Australia', '{}', 'International travel bookings.', '{}', '{"Corporate Traveller","aclandtravel"}', null, null);

-- link the people we already have, approve the advisers, and add the key people found in email
update intl.contacts c set firm_id = f.id from intl.firms f
where c.firm_id is null and (lower(c.organisation) = lower(f.name)
  or (lower(c.organisation) in ('blue rock','bluerock') and f.name = 'BlueRock')
  or (lower(c.organisation) = 'etc' and f.name = 'ETC (Janine Allis)')
  or (lower(c.organisation) = 'yochi asia' and f.name = 'Yochi Asia (Singapore JV)')
  or (lower(c.organisation) = 'boost juice se asia' and f.name = 'Boost Juice SE Asia')
  or (lower(c.organisation) = 'eq servcorp' and f.name = 'EQ Servcorp')
  or (lower(c.organisation) = 'bluestone' and f.name = 'Bluestone'));
update intl.contacts set approved = true, contact_type = 'accountant', role_title = coalesce(role_title, 'Company secretary / tax agent (Yochi Asia)') where email = 'wh.tan@eq-servcorp.sg';
update intl.contacts set approved = true, contact_type = 'partner', role_title = coalesce(role_title, 'CFO, Boost Juice SE Asia') where email = 'kaj.p@boostjuicebars.com.my';

insert into intl.contacts (full_name, organisation, role_title, contact_type, email, phone, country, handles, approved, firm_id)
select v.name, f.name, v.role, v.ctype, v.email, v.phone, f.country, v.handles, true, f.id
from (values
  ('Kevin Loiselle', 'Aprio', 'New Zealand Practice Leader', 'adviser_tax', 'kevin.loiselle@aprio.com', '+1 617 546 4245', 'Lead adviser on US tax, entities and payroll'),
  ('Adam (Aprio)', 'Aprio', 'Tax', 'adviser_tax', null, null, 'EIN responsible party changes (8822-B), US filings'),
  ('Katie Salerno', 'Aprio', null, 'adviser_tax', 'katie.salerno@aprio.com', null, 'Aprio kickoff / QSR services'),
  ('Giselle El Biri', 'Aprio', 'Aprio Legal Americas', 'adviser_legal', 'giselle.elbiri@aprio.com', null, 'OA / MFA drafts and questions; franchising audit for the FDD'),
  ('Anuj Shaji', 'Aprio', null, 'adviser_tax', 'anuj.shaji@aprio.com', null, null),
  ('Elizabeth S. Dillon', 'Lathrop GPM', 'Partner, franchise', 'adviser_legal', 'elizabeth.dillon@lathropgpm.com', null, 'FDD, MFA and franchise audit requirements'),
  ('Bruce McFarlane', 'BDC Law', 'Partner and Principal', 'adviser_legal', 'bmcfarlane@bdclaw.com.au', '+61 402 205 878', 'Lead on Florida, California, NY and UK agreements'),
  ('Alexia White', 'BDC Law', 'Lawyer', 'adviser_legal', 'awhite@bdclaw.com.au', null, 'Malaysia interim licence, SEA agreements'),
  ('Zahli McFarlane', 'BDC Law', 'Accounts', 'adviser_legal', null, null, 'BDC invoices'),
  ('Josh Wiese', 'BlueRock', 'Tax', 'adviser_tax', 'joshua.wiese@thebluerock.com.au', null, 'Tax reconciliations, deferred tax, FY26 returns'),
  ('Leah', 'ETC (Janine Allis)', 'ETC', 'partner', 'leah@etc-etc.com.au', null, 'E-2 visa and US investment tracker'),
  ('Doug', 'Yo-Chi USA team', 'US operations', 'partner', 'doug@iloveyochi.com', null, 'US payroll and operations'),
  ('Noel', 'Yo-Chi USA team', 'US operations', 'partner', 'noel@iloveyochi.com', null, 'US operations')
) v(name, org, role, ctype, email, phone, handles)
join intl.firms f on f.name = v.org
where not exists (select 1 from intl.contacts c where (v.email is not null and lower(c.email) = v.email) or lower(c.full_name) = lower(v.name));
