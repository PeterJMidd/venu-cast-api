-- =====================================================================
-- Yo-Chi International Hub — starting data (28 Nov 2026)
-- Sources: 1.International Confidential folder guide (Oct 2026), the
-- International Tax + Compliance Action Plan v2 (Aug 2026), the WHT
-- register, Asana, and email (Janine's 26-27 Nov "Quick update").
-- Everything marked needs_verification / verified=false is a starting
-- point to confirm with the adviser or the executed agreement.
-- =====================================================================

-- ---------- markets ------------------------------------------------------
insert into intl.markets
  (code, name, region, stage, rag, partner_name, structure, yochi_share, entities, currency, sharepoint_folder, summary, next_milestone, sort)
values
 ('US',     'USA (holding)',            'Americas', 'trading',     'green', null, 'Holding company', 100, 'Yochi USA LLC (Delaware)', 'USD', '10. USA Corporate',
  'US holding company for the Texas, Florida, New York and California ventures. Structure, tax and the USA launch plan sit here.', null, 10),
 ('US-TX',  'USA – Texas (Dallas)',     'Americas', 'trading',     'green', null, 'JV', 50, 'YoChi Texas, LLC', 'USD', '11. USA Texas',
  'Lovers Lane (Dallas) trading. North Park TX in build. IP licence at 3% of net sales has no withholding / gross-up / currency clause.', 'North Park TX opening', 11),
 ('US-FL',  'USA – Florida (Miami)',    'Americas', 'setting_up',  'amber', null, 'JV', 50, 'YoChi Florida, LLC', 'USD', '12. USA Florida',
  'Lincoln Road and Coral Gables launches in progress. Royalty 4% of net sales, remitted in AUD.', 'Lincoln Road opening', 12),
 ('US-NY',  'USA – New York',           'Americas', 'signed',      'amber', 'Bluestone (Nicholas Stone); Andrew Stone', 'JV', 70, 'Yochi New York LLC', 'USD', '13. USA New York',
  'JV 70/25/5 with the Stone entities; MFA from Yochi IP direct to the JV (4% net revenue, $12k GMR/store, $250k initial fee). Confirm execution status of OA v7.8 / MFA v4.3.', 'Confirm executed OA + MFA filed', 13),
 ('US-CA',  'USA – California (Edelman)','Americas','negotiating', 'amber', 'Edelman', null, null, null, 'USD', '14. USA California (Edelman)',
  'Negotiation in progress; working files in 06. Open deals until signing.', null, 14),
 ('UK',     'United Kingdom',           'Europe',   'trading',     'green', null, 'JV', 30, 'I LOVE YO-CHI LTD; Yochi UK Holdings', 'GBP', '20. UK',
  'Notting Hill Gate trading; Clapham next. Royalty 5% (GBP). Yo-Chi economic share 30%.', 'Clapham opening', 20),
 ('SG',     'Singapore',                'Asia',     'trading',     'green', 'Josh', 'JV', 50, 'Yochi Asia Pte Ltd', 'SGD', '21. Singapore (Yochi Asia - Josh)',
  'Profitable two-outlet JV; Star Vista and Katong in the pipeline. Royalty 3% of gross receipts, 10% Singapore withholding.', 'Katong opening', 21),
 ('SEA',    'South East Asia (group)',  'Asia',     'signed',      'amber', null, 'Master franchise', 50, 'Yochi SEA Pte Ltd', 'AUD', '22. South East Asia (Yochi SEA)/00 Yochi SEA group',
  'SEA master franchise: 4% royalty (AUD) with USD 15k per store guaranteed minimum; territory fees due within 30 days of first lease per country.', null, 30),
 ('SEA-TH', 'Thailand',                 'Asia',     'setting_up',  'amber', null, 'Master franchise', 50, null, 'THB', '22. South East Asia (Yochi SEA)/01 Thailand',
  'Central World launch in progress. Thai royalty WHT flat 15%.', 'Central World opening', 31),
 ('SEA-MY', 'Malaysia',                 'Asia',     'setting_up',  'amber', null, 'Master franchise', 50, null, 'MYR', '22. South East Asia (Yochi SEA)/02 Malaysia',
  'TRX KL launch in progress; MyFEX franchisor registration pack to complete. Ledger carries a USD 500k Malaysia licence vs USD 200k territory fee in the SEA MFA (unreconciled).', 'Franchisor registration', 32),
 ('SEA-VN', 'Vietnam',                  'Asia',     'signed',      'green', null, 'Master franchise', 50, null, 'VND', '22. South East Asia (Yochi SEA)/03 Vietnam', 'Territory under the SEA MFA; no store yet.', null, 33),
 ('SEA-PH', 'Philippines',              'Asia',     'signed',      'green', null, 'Master franchise', 50, null, 'PHP', '22. South East Asia (Yochi SEA)/04 Philippines', 'Territory under the SEA MFA; no store yet. Royalty WHT 15% only if BOI-registered, else 25%.', null, 34),
 ('SEA-ID', 'Indonesia',                'Asia',     'signed',      'green', null, 'Master franchise', 50, null, 'IDR', '22. South East Asia (Yochi SEA)/05 Indonesia', 'Territory under the SEA MFA; no store yet.', null, 35),
 ('HK',     'Hong Kong',                'Asia',     'signed',      'amber', 'Leading Nation', 'Master franchise', null, null, 'HKD', '23. Hong Kong',
  'Signed Nov 2026 with Leading Nation. Due diligence draft complete; open question on the strength of the guarantee.', 'Close out DD guarantee question', 40),
 ('IB',     'Portugal & Spain (Iberia)','Europe',   'negotiating', 'green', null, null, null, null, 'EUR', '24. Portugal. Spain',
  'Under negotiation; folder ready, working files stay in 06. Open deals until signing. Store assumptions agreed in late-Nov discussions.', null, 50),
 ('GCC',    'GCC / Middle East',        'Middle East','negotiating','green', null, null, null, null, 'AED', '06. Open deals',
  'Data room loaded (w/c 23 Nov 2026), awaiting feedback. One store pencilled for FY27.', 'Data room feedback', 60),
 ('CA-TOR', 'Canada – Toronto',         'Americas', 'negotiating', 'green', null, null, null, null, 'CAD', '06. Open deals', 'Under negotiation (06. Open deals).', null, 70),
 ('ZA',     'South Africa',             'Africa',   'negotiating', 'green', null, null, null, null, 'ZAR', '06. Open deals', 'Under negotiation (06. Open deals).', null, 80);

update intl.markets c set parent_id = p.id
from intl.markets p
where p.code = 'US' and c.code in ('US-TX','US-FL','US-NY','US-CA');
update intl.markets c set parent_id = p.id
from intl.markets p
where p.code = 'SEA' and c.code like 'SEA-%';

-- ---------- standard market checklist -----------------------------------
insert into intl.checklist_templates(name, description) values
 ('Standard market', 'End-to-end checklist from first conversation to steady-state compliance');

insert into intl.template_items(template_id, stream, title, guidance, sort)
select t.id, v.stream, v.title, v.guidance, v.sort
from intl.checklist_templates t,
(values
 -- set-up
 ('setup','Appoint in-market legal adviser','Engagement letter on file; scope + fee cap agreed.',10),
 ('setup','Appoint in-market tax / accounting adviser','Engagement letter on file; covers corporate tax, indirect tax, payroll.',20),
 ('setup','Decide entity structure (JV / franchise / subsidiary)','Board-approved structure paper incl. tax sign-off before entering the market.',30),
 ('setup','Incorporate / register the local entity','Certificate of incorporation, constitution, registered office, directors.',40),
 ('setup','Tax registrations (corporate, indirect tax, payroll, withholding)','Registration numbers recorded in the entity register.',50),
 ('setup','Open operating bank account','Signatories match the delegation of authority; online banking dual approval.',60),
 ('setup','Register trademarks in the territory','Filing + registration numbers in 05. Trademarks and IP.',70),
 ('setup','Insurance in place (property, liability, D&O)','Certificates in folder 4 Insurance; D&O covers overseas directorships.',80),
 ('setup','Franchise / foreign investment registrations','e.g. franchisor registration (MyFEX), FDI approvals, business licences.',90),
 -- agreements & DD
 ('agreements','NDA signed','',10),
 ('agreements','Partner due diligence (financial, legal, KYC, guarantor)','DD report with open questions closed or accepted in writing.',20),
 ('agreements','Term sheet / MOU agreed','',30),
 ('agreements','JV / shareholders agreement executed','Executed copy in 1 Signed agreements.',40),
 ('agreements','Master franchise / IP licence executed','Royalty, minimums, WHT gross-up, currency and audit clauses checked.',50),
 ('agreements','Development schedule agreed','Store count by year recorded in the Hub.',60),
 ('agreements','Fee terms loaded into the Hub','Every royalty, fee, minimum and recharge captured for the fee check.',70),
 ('agreements','Leases reviewed and filed','Lease + guarantee schedule in folder; AASB 16 data captured.',80),
 ('agreements','Signed agreements tracker updated','01 Group and Corporate > 2 Signed agreements tracker.',90),
 -- tax
 ('tax','Withholding tax position confirmed (royalties, service, design fees)','Treaty rate, forms (W-8BEN-E etc.) and who files. Logged in the WHT register.',10),
 ('tax','Transfer pricing / recharge basis documented','Intercompany agreement for every recharge.',20),
 ('tax','Indirect tax (GST / VAT / sales tax) set up','Registration, filing frequency, first return date.',30),
 ('tax','Corporate tax calendar loaded','All lodgement + payment dates in the Hub calendar.',40),
 ('tax','FITO claim process for foreign tax paid','Evidence of foreign tax paid kept for the Australian return.',50),
 -- accounting & audit
 ('accounting','Accounting system + chart of accounts set up','Mapped to the group consolidation structure.',10),
 ('accounting','Monthly P&L and balance sheet received by day 6','Feeds the international monthly pack.',20),
 ('accounting','Intercompany balances reconciled monthly','',30),
 ('accounting','Statutory accounts + audit requirement confirmed','Auditor appointed if required; year-end agreed.',40),
 ('accounting','Lease accounting (AASB 16 / IFRS 16 / FRS 102) in place','',50),
 -- statutory & controls
 ('statutory','Directors, officers and registers maintained','',10),
 ('statutory','Annual return / confirmation statement calendar loaded','',20),
 ('statutory','Delegation of authority + bank signatories approved','',30),
 ('statutory','Board / JV meeting cadence and minutes','Minutes filed in 3 Corporate and company docs.',40),
 ('statutory','Anti-bribery, sanctions and KYC checks','',50),
 -- commercial
 ('commercial','Monthly P&L meeting scheduled','Recurring meeting in the calendar with the partner.',10),
 ('commercial','Royalty calculation + invoicing set up','Invoice by the contract day; FX basis per agreement.',20),
 ('commercial','Recharges invoiced monthly (people, systems, supply)','Every recharge in the agreement is billed.',30),
 ('commercial','Initial / territory / design fees invoiced and collected','',40),
 ('commercial','Minimum royalty test performed','Where the agreement has guaranteed minimums.',50),
 ('commercial','Budget + 5-year rollout agreed','',60)
) as v(stream, title, guidance, sort)
where t.name = 'Standard market';

-- every confirmed market starts with the standard checklist (US holding +
-- SEA group skip the store-level items naturally; mark n/a as needed)
select intl.apply_template(id, 'Standard market') from intl.markets;

-- mark what is already known to be done for the trading markets
update intl.checklist_items c set status = 'done'
from intl.markets m
where c.market_id = m.id and m.stage = 'trading'
  and c.title in ('NDA signed','Term sheet / MOU agreed','Incorporate / register the local entity',
                  'Open operating bank account','JV / shareholders agreement executed',
                  'Master franchise / IP licence executed');
update intl.checklist_items c set status = 'done'
from intl.markets m
where c.market_id = m.id and m.code = 'HK' and c.title in ('NDA signed','Master franchise / IP licence executed');
update intl.checklist_items c set status = 'in_progress', notes = 'Draft complete; open question on strength of guarantee.'
from intl.markets m
where c.market_id = m.id and m.code = 'HK' and c.title like 'Partner due diligence%';
update intl.checklist_items c set status = 'in_progress', notes = 'Data room loaded w/c 23 Nov 2026; awaiting feedback.'
from intl.markets m
where c.market_id = m.id and m.code = 'GCC' and c.title like 'Partner due diligence%';
update intl.checklist_items c set status = 'in_progress'
from intl.markets m
where c.market_id = m.id and m.code = 'SEA-MY' and c.title like 'Franchise / foreign investment%';

-- ---------- calendar obligations (verify every date with the adviser) ---
insert into intl.obligations(market_id, stream, title, frequency, first_due, owner_text, description)
select m.id, v.stream, v.title, v.freq, v.first_due::date, v.owner, v.descr
from (values
 ('SG','tax','Singapore S45 withholding — e-file and pay 10%','monthly','2026-12-15','Finance','Payer-side control on royalties paid by Yochi Asia.'),
 ('SG','commercial','Singapore royalty payment (3%) + territory activity report','monthly','2026-12-07','Finance','Day 7 of the following month.'),
 ('SG','tax','Singapore GST F5 return','quarterly','2027-01-31','In-market accountant',null),
 ('SG','tax','Singapore Form C corporate tax return','annual','2027-11-30','In-market accountant',null),
 ('SG','statutory','ACRA annual return','annual','2027-06-30','Company secretary','Confirm against the financial year end.'),
 ('SG','commercial','Singapore monthly P&L meeting','monthly','2026-12-15','Peter / partner',null),
 ('UK','tax','UK CT61 return (royalty withholding)','quarterly','2027-01-14','Finance','Quarterly, 14 days after each quarter end.'),
 ('UK','tax','UK VAT return','quarterly','2027-02-07','In-market accountant',null),
 ('UK','statutory','Companies House confirmation statement','annual','2027-06-30','Company secretary','Confirm due date per company.'),
 ('UK','tax','UK CT600 corporate tax return','annual','2027-09-30','In-market accountant','12 months after year end; HMRC registration task open.'),
 ('UK','commercial','UK royalty received (5%, GBP) — check + interest if late','monthly','2026-12-29','Finance',null),
 ('UK','commercial','UK monthly P&L meeting','monthly','2026-12-16','Peter / partner',null),
 ('US','statutory','Delaware LLC annual tax (Yochi USA LLC)','annual','2027-06-01','US accountant',null),
 ('US','tax','Forms 1042 / 1042-S — US payers file and deposit','annual','2027-03-15','Noel O''Hanlon','W-8BEN-E on file for Yochi IP.'),
 ('US-TX','tax','Texas franchise tax report','annual','2027-05-15','US accountant',null),
 ('US-TX','tax','Federal partnership / corporate return','annual','2027-03-15','US accountant','Form depends on the entity classification.'),
 ('US-TX','commercial','Texas royalty (3% net sales) invoice','monthly','2026-12-07','Finance',null),
 ('US-TX','commercial','Texas monthly P&L meeting','monthly','2026-12-17','Peter / partner',null),
 ('US-FL','statutory','Florida annual report (Sunbiz)','annual','2027-05-01','US accountant',null),
 ('US-FL','tax','Florida sales tax return','monthly','2026-12-20','US accountant','Once trading.'),
 ('US-FL','commercial','Florida royalty (4% net sales, AUD) invoice','monthly','2026-12-07','Finance','oanda weighted-average FX.'),
 ('SEA','commercial','SEA royalty received (4%, AUD) + minimum check','monthly','2026-12-29','Finance','USD 15k per store guaranteed minimum.'),
 ('SEA','commercial','SEA monthly P&L meeting','monthly','2026-12-18','Peter / partner',null)
) as v(code, stream, title, freq, first_due, owner, descr)
join intl.markets m on m.code = v.code;

-- group-wide monthly close items (market_id null)
insert into intl.obligations(market_id, stream, title, frequency, first_due, owner_text, description) values
 (null,'commercial','Verify all international partners have been invoiced','monthly','2026-12-04','Finance','Royalties, fees and recharges for every market.'),
 (null,'commercial','International royalty calculations + invoicing','monthly','2026-12-05','Finance',null),
 (null,'accounting','Receive, review and enter international P&Ls','monthly','2026-12-06','Finance','SG, UK, TX, FL, SEA.'),
 (null,'tax','International dealings schedule with FY26 returns','once','2027-04-30','Blue Rock',null),
 (null,'tax','Annual review with international tax advisers','annual','2027-08-31','Peter',null);

select intl.generate_events(15);

-- ---------- agreement fee terms (from the plan; verify vs executed docs) -
insert into intl.fee_terms(market_id, fee_type, basis, rate_pct, amount, currency, frequency, due_rule, payer, payee, notes)
select m.id, v.fee_type, v.basis, v.rate, v.amount, v.ccy, v.freq, v.due, v.payer, v.payee, v.notes
from (values
 ('SG','royalty','gross receipts',3.0,null::numeric,'SGD','monthly','day 7 of following month','Yochi Asia Pte Ltd','Yochi IP Pty Ltd','Addendum moved IP to Yochi IP; chain of entitlement unconfirmed. SG WHT 10%.'),
 ('US-TX','royalty','net sales',3.0,null,'USD','monthly',null,'YoChi Texas, LLC','Yochi IP Pty Ltd','No WHT / gross-up / currency clause in the licence.'),
 ('US-FL','royalty','net sales',4.0,null,'AUD','monthly',null,'YoChi Florida, LLC','Yochi IP Pty Ltd','Remitted in AUD at oanda weighted-average FX; conditional gross-up.'),
 ('UK','royalty','net sales',5.0,null,'GBP','monthly','~day 29','I LOVE YO-CHI LTD','Yochi IP Pty Ltd','Treaty rate 5%; payer self-applies, CT61 quarterly.'),
 ('UK','design_fee','per store',null,7520,'GBP','per store',null,'I LOVE YO-CHI LTD','Yochi IP Pty Ltd',null),
 ('US-TX','design_fee','per store',null,10000,'USD','per store',null,'YoChi Texas, LLC','Yochi IP Pty Ltd',null),
 ('US-FL','design_fee','per store',null,10000,'USD','per store',null,'YoChi Florida, LLC','Yochi IP Pty Ltd',null),
 ('SEA','royalty','net sales',4.0,null,'AUD','monthly','~day 29','Yochi SEA Pte Ltd','Yochi IP Pty Ltd','Unconditional gross-up cl 33.3 conflicts with cl 5.7(9).'),
 ('SEA','minimum','per store',null,15000,'USD','annual',null,'Yochi SEA Pte Ltd','Yochi IP Pty Ltd','Guaranteed minimum per store.'),
 ('SEA','territory_fee','per country',null,200000,'USD','one-off','within 30 days of first lease per country','Yochi SEA Pte Ltd','Yochi IP Pty Ltd','Malaysia: GL amortises USD 500k — unreconciled.'),
 ('US-NY','royalty','net revenue',4.0,null,'USD','monthly',null,'Yochi New York LLC','Yochi IP Pty Ltd','Per MFA v4.3 draft.'),
 ('US-NY','minimum','per store',null,12000,'USD','annual',null,'Yochi New York LLC','Yochi IP Pty Ltd','Guaranteed minimum royalty per store.'),
 ('US-NY','initial_fee','one-off',null,250000,'USD','one-off',null,'Yochi New York LLC','Yochi IP Pty Ltd',null),
 ('US-NY','franchise_fee','per store',null,8000,'USD','per store',null,'Yochi New York LLC','Yochi IP Pty Ltd',null)
) as v(code, fee_type, basis, rate, amount, ccy, freq, due, payer, payee, notes)
join intl.markets m on m.code = v.code;

-- ---------- known issues -------------------------------------------------
insert into intl.issues(market_id, stream, title, description, severity, raised_by)
select (select id from intl.markets where code = v.code), v.stream, v.title, v.descr, v.sev, 'Tax compliance plan v2'
from (values
 ('SG','commercial','Aug/Sep-25 Singapore royalties + $4,886 WHT sit in Yochi Pty Ltd','Stranded in a third entity; move to the right payee and fix the WHT receivable.','high'),
 ('US-TX','agreements','Texas IP licence has no WHT / gross-up / currency clause','The only licence without the hedge; consider an amendment.','medium'),
 ('SEA-MY','agreements','Malaysia licence USD 500k in the ledger vs USD 200k territory fee in the SEA MFA','Unreconciled; confirm which agreement governs.','high'),
 ('SEA','agreements','SEA MFA cl 33.3 unconditional gross-up conflicts with cl 5.7(9)','Practice follows 33.3; get a legal view.','medium'),
 ('HK','agreements','Hong Kong DD — strength of the guarantee','Draft DD complete with open questions on the guarantee.','medium'),
 ('SG','agreements','Executed Singapore licence is a scan with no text layer','OCR needed before the tax clause can be verified.','low'),
 (null,'tax','No ETC → Yochi IP domestic licence fee exists','Create one or document why not.','medium')
) as v(code, stream, title, descr, sev);

-- ---------- contacts -----------------------------------------------------
insert into intl.contacts(full_name, organisation, role_title, contact_type, email, country, handles) values
 ('Janine Allis','ETC','Chair','internal','j@etc-etc.com.au','Australia','Board chair; international strategy and deal approvals.'),
 ('Peter Middleton','Yo-Chi','Chief Financial Officer','internal','peterm@yochi.com.au','Australia','Finance, tax, structure, the Hub admin.'),
 ('Stephanie Rittenberg','Yo-Chi','International','internal','stephr@yochi.com.au','Australia','International team.'),
 ('Steven Thompson','Yo-Chi','International','internal','stevent@yochi.com.au','Australia','Investment tracker, E-2 visas.'),
 ('Hollie','Yo-Chi','International finance','internal','holliew@yochi.com.au','Australia','International finance role (being defined).'),
 ('Bianca Veli','Blue Rock','Tax adviser','adviser_tax','bianca.veli@thebluerock.com.au','Australia','International tax, IDS, IP ownership options.'),
 ('Nicholas Stone','Bluestone','JV operator / President','partner',null,'USA','New York JV operator and key person.'),
 ('Josh','Yochi Asia','JV partner','partner',null,'Singapore','Singapore JV partner.');

insert into intl.contact_markets(contact_id, market_id)
select c.id, m.id from intl.contacts c join intl.markets m
  on (c.full_name = 'Nicholas Stone' and m.code = 'US-NY')
  or (c.full_name = 'Josh' and m.code = 'SG')
  or (c.full_name = 'Bianca Veli' and m.code in ('SG','UK','US','SEA'));

-- ---------- documents: one link per market folder ------------------------
insert into intl.documents(market_id, title, doc_type, version_status, kind, url, sharepoint_path)
select m.id, m.name || ' — market folder', 'other', 'final', 'link',
       'https://embraceyochi.sharepoint.com/sites/YochiTeamSharepoint/Shared%20Documents/ALL-SHARES/1.International%20Confidential/'
         || replace(replace(m.sharepoint_folder, ' ', '%20'), '&', '%26'),
       m.sharepoint_folder
from intl.markets m where m.sharepoint_folder is not null;

insert into intl.documents(market_id, title, doc_type, version_status, kind, url, sharepoint_path) values
 (null,'International Tax + Compliance folder (action plan, WHT register)','plan','final','link',
  'https://embraceyochi.sharepoint.com/sites/YochiTeamSharepoint/Shared%20Documents/ALL-SHARES/Finance/International%20Tax%20%2B%20Compliance', null),
 (null,'Templates and playbooks','other','final','link',
  'https://embraceyochi.sharepoint.com/sites/YochiTeamSharepoint/Shared%20Documents/ALL-SHARES/1.International%20Confidential/02.%20Templates%20and%20Playbooks','02. Templates and Playbooks'),
 (null,'Pipeline (prospects + MFO offer letters)','plan','final','link',
  'https://embraceyochi.sharepoint.com/sites/YochiTeamSharepoint/Shared%20Documents/ALL-SHARES/1.International%20Confidential/90.%20Pipeline','90. Pipeline');

-- ---------- knowledge: playbooks to be written from what we did ----------
insert into intl.knowledge(title, category, country, body, tags) values
 ('How to enter a new market (end to end)','playbook',null,
  E'## Stages\nPipeline → Negotiating → Due diligence → Signed → Setting up → Trading.\n\n## Before anything is signed\n- Tax sign-off on the structure (no market entry without it).\n- Partner due diligence incl. guarantor strength.\n- Fee terms: royalty, minimums, WHT gross-up, currency, audit rights.\n\n## Filing\nProspects live in 90. Pipeline; live negotiations in 06. Open deals (one folder per deal, subfolders 0–9); on signing the folder becomes the next numbered market folder.\n\n_To be expanded from the Texas, Florida, UK, Singapore and SEA launches._',
  '{market-entry}'),
 ('Opening a US bank account for a new LLC','process','USA','_Draft — to be written up from the Texas and Florida set-ups (bank, documents required, signatories, timing)._','{usa,bank}'),
 ('Setting up a US company (Delaware holding + state LLC)','process','USA','_Draft — Yochi USA LLC (DE) holds the state LLCs; capture EIN, registered agent, state registrations, franchise tax._','{usa,company}'),
 ('E-2 treaty investor visas','process','USA','_Draft — requirements, fees and next steps from the Nov 2026 visa work._','{usa,visa}'),
 ('Withholding tax on royalties by country','reference',null,
  E'| Country | Royalty WHT (treaty) | Notes |\n|---|---|---|\n| Singapore | 10% | S45 monthly e-file |\n| UK | 5% | Payer self-applies; CT61 quarterly |\n| USA | 5% | W-8BEN-E; 1042-S by 15 Mar |\n| Thailand | 15% | Flat |\n| Indonesia | 10–15% | DGT e-SKD |\n| Philippines | 15% if BOI-registered, else 25% | |\n| Malaysia | 10% effective | Treaty cap 15% |\n\n_Verified 6 Aug 2026; confirm before relying on it._','{tax,wht}');

-- ---------- Asana projects to sync (marketing + launch projects excluded) -
insert into intl.asana_projects(gid, name, market_id, stream, title_filter, push_new) values
 ('1217175023794774','International Tax + Compliance', null, 'tax', null, true),
 ('1217524361627588','FY27 · Foreign Entities (SG · US · UK)', null, 'statutory', null, false),
 ('1217527214176082','FY27 · JV + Master Franchise Contracts', null, 'agreements', null, false),
 ('1217566483773156','SEA Compliance Project', (select id from intl.markets where code='SEA'), 'statutory', null, false),
 ('1217525653695560','FY27 · Insurance, Risk + Regulatory', null, 'statutory', '\b(international|overseas|foreign|offshore)\b', false),
 ('1217524361473810','FY27 · Australian Tax + Payroll', null, 'tax', '\b(international|foreign|withholding|IDS)\b', false),
 ('1211854950258760','CFO 100 Day Plan', null, null, '\b(international|overseas|SEA|UK|USA)\b', false),
 ('1219956465533203','2026/10 October', null, 'commercial', '\binternational\b', false);
-- New monthly close projects ("2026/11 November" …) are discovered by the
-- sync automatically and added with the same 'international' filter.
