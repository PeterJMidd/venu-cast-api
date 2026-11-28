-- =====================================================================
-- Yo-Chi International Hub — core schema (schema: intl)
-- Run once in the Supabase SQL editor of the Hub's project, then add
-- "intl" to Settings → API → Exposed schemas.
-- =====================================================================

create schema if not exists intl;

-- ---------- people -------------------------------------------------------
create table intl.profiles (
  id           uuid primary key references auth.users(id) on delete cascade,
  email        text not null unique,
  full_name    text,
  organisation text,                      -- e.g. "Yo-Chi", "ETC", "Blue Rock"
  role         text not null default 'member'
               check (role in ('admin','member','viewer')),
  all_markets  boolean not null default false,  -- true = sees every market
  is_active    boolean not null default true,
  digest_opt_in boolean not null default true,  -- daily 07:30 reminder email
  asana_user_gid text,                    -- for assigning back in Asana
  created_at   timestamptz not null default now()
);

-- ---------- markets ------------------------------------------------------
create table intl.markets (
  id            uuid primary key default gen_random_uuid(),
  code          text not null unique,      -- 'SG', 'UK', 'US-TX' ...
  name          text not null,
  region        text,                      -- 'Asia', 'Europe', 'Americas', 'Middle East', 'Africa'
  parent_id     uuid references intl.markets(id),   -- SEA countries roll up to SEA group
  stage         text not null default 'pipeline'
                check (stage in ('pipeline','negotiating','due_diligence','signed',
                                 'setting_up','trading','paused','exited')),
  rag           text not null default 'green' check (rag in ('green','amber','red')),
  partner_name  text,
  structure     text,                      -- 'JV', 'Master franchise', 'Licence', 'Wholly owned'
  yochi_share   numeric(5,2),              -- economic share %, e.g. 50.00
  entities      text,                      -- legal entities involved
  currency      text,
  owner_id      uuid references intl.profiles(id),
  summary       text,                      -- plain-English one-paragraph status
  next_milestone text,
  next_milestone_date date,
  sharepoint_folder text,                  -- path under 1.International Confidential
  sharepoint_url text,
  sort          int not null default 100,
  is_active     boolean not null default true,
  confirmed     boolean not null default true,   -- false = suggested by the scan, awaiting admin
  created_at    timestamptz not null default now(),
  updated_at    timestamptz not null default now()
);

create table intl.market_access (
  market_id uuid references intl.markets(id) on delete cascade,
  user_id   uuid references intl.profiles(id) on delete cascade,
  primary key (market_id, user_id)
);

-- the six workstreams every market is tracked against
create table intl.streams (
  code text primary key,
  name text not null,
  sort int not null
);
insert into intl.streams values
  ('setup','Set-up (company, bank, registrations, advisers)',1),
  ('agreements','Agreements & due diligence',2),
  ('tax','Tax',3),
  ('accounting','Accounting & audit',4),
  ('statutory','Statutory & controls',5),
  ('commercial','Commercial (P&L, fees, recharges)',6);

-- ---------- checklists ---------------------------------------------------
create table intl.checklist_templates (
  id   uuid primary key default gen_random_uuid(),
  name text not null unique,
  description text
);

create table intl.template_items (
  id          uuid primary key default gen_random_uuid(),
  template_id uuid not null references intl.checklist_templates(id) on delete cascade,
  stream      text not null references intl.streams(code),
  title       text not null,
  guidance    text,
  sort        int not null default 100
);

create table intl.checklist_items (
  id          uuid primary key default gen_random_uuid(),
  market_id   uuid not null references intl.markets(id) on delete cascade,
  stream      text not null references intl.streams(code),
  title       text not null,
  guidance    text,
  status      text not null default 'not_started'
              check (status in ('not_started','in_progress','blocked','done','na')),
  owner_id    uuid references intl.profiles(id),
  owner_text  text,                        -- external adviser / partner name
  due_date    date,
  done_at     timestamptz,
  notes       text,
  sort        int not null default 100,
  created_at  timestamptz not null default now(),
  updated_at  timestamptz not null default now()
);
create index on intl.checklist_items(market_id, stream);

-- ---------- action log ---------------------------------------------------
create table intl.actions (
  id            uuid primary key default gen_random_uuid(),
  market_id     uuid references intl.markets(id) on delete set null,  -- null = group-wide
  stream        text references intl.streams(code),
  title         text not null,
  description   text,
  status        text not null default 'open'
                check (status in ('open','in_progress','waiting','done','cancelled')),
  priority      text not null default 'normal' check (priority in ('low','normal','high','urgent')),
  assignee_id   uuid references intl.profiles(id),
  assignee_text text,                      -- someone without a login (adviser, partner)
  requested_by  text,                      -- e.g. 'Janine'
  due_date      date,
  completed_at  timestamptz,
  source        text not null default 'manual'
                check (source in ('manual','email','asana','taskhub','checklist','system')),
  source_ref    text,                      -- email web link, TaskHub id, etc.
  checklist_item_id uuid references intl.checklist_items(id) on delete set null,
  -- Asana two-way sync
  asana_gid          text unique,
  asana_project_gid  text,
  asana_url          text,
  asana_modified_at  timestamptz,
  sync_dirty         boolean not null default false,   -- local change waiting to go to Asana
  last_synced_at     timestamptz,
  created_by    uuid references intl.profiles(id),
  created_at    timestamptz not null default now(),
  updated_at    timestamptz not null default now()
);
create index on intl.actions(market_id, status);
create index on intl.actions(assignee_id, status);
create index on intl.actions(due_date) where status not in ('done','cancelled');
create index on intl.actions(sync_dirty) where sync_dirty;

create table intl.comments (
  id         uuid primary key default gen_random_uuid(),
  action_id  uuid not null references intl.actions(id) on delete cascade,
  author_id  uuid references intl.profiles(id),
  author_text text,                        -- for comments pulled from Asana
  body       text not null,
  asana_story_gid text unique,
  created_at timestamptz not null default now()
);

-- ---------- issues log ---------------------------------------------------
create table intl.issues (
  id          uuid primary key default gen_random_uuid(),
  market_id   uuid references intl.markets(id) on delete set null,
  stream      text references intl.streams(code),
  title       text not null,
  description text,
  severity    text not null default 'medium' check (severity in ('low','medium','high','critical')),
  status      text not null default 'open' check (status in ('open','monitoring','resolved')),
  owner_id    uuid references intl.profiles(id),
  owner_text  text,
  raised_by   text,
  raised_at   date not null default current_date,
  resolved_at date,
  resolution  text,
  created_at  timestamptz not null default now(),
  updated_at  timestamptz not null default now()
);

-- ---------- calendar -----------------------------------------------------
-- Recurring obligations (tax lodgements, annual returns, monthly P&L
-- meetings, royalty invoicing) generate dated events.
create table intl.obligations (
  id          uuid primary key default gen_random_uuid(),
  market_id   uuid references intl.markets(id) on delete cascade,
  stream      text not null references intl.streams(code),
  title       text not null,
  description text,
  frequency   text not null check (frequency in ('once','monthly','quarterly','annual')),
  first_due   date not null,               -- anchor date; repeats from here
  owner_id    uuid references intl.profiles(id),
  owner_text  text,
  lead_days   int not null default 14,     -- create an action this many days before
  needs_verification boolean not null default true,  -- date taken from plan, confirm with adviser
  is_active   boolean not null default true,
  created_at  timestamptz not null default now()
);

create table intl.events (
  id            uuid primary key default gen_random_uuid(),
  market_id     uuid references intl.markets(id) on delete cascade,
  title         text not null,
  kind          text not null default 'deadline'
                check (kind in ('deadline','meeting','pnl_meeting','milestone','reminder')),
  starts_on     date not null,
  starts_at     timestamptz,
  obligation_id uuid references intl.obligations(id) on delete cascade,
  action_id     uuid references intl.actions(id) on delete set null,
  notes         text,
  created_at    timestamptz not null default now(),
  unique (obligation_id, starts_on)
);
create index on intl.events(starts_on);

-- ---------- documents hub ------------------------------------------------
create table intl.documents (
  id            uuid primary key default gen_random_uuid(),
  market_id     uuid references intl.markets(id) on delete set null,
  title         text not null,
  doc_type      text not null default 'other'
                check (doc_type in ('agreement','invoice','approval','filing','due_diligence',
                                    'bank','board','corporate','plan','correspondence','other')),
  version_status text not null default 'final'
                check (version_status in ('draft','executed','final','superseded')),
  kind          text not null default 'link' check (kind in ('link','file')),
  url           text,                      -- SharePoint (or other) link
  storage_path  text,                      -- Supabase storage copy
  sharepoint_path text,                    -- relative to 1.International Confidential
  sharepoint_status text not null default 'none'
                check (sharepoint_status in ('none','pending','filed','failed')),
  doc_date      date,
  counterparty  text,
  notes         text,
  restricted    boolean not null default false,   -- admin-only
  created_by    uuid references intl.profiles(id),
  created_at    timestamptz not null default now(),
  constraint documents_shape_chk check (
    (kind = 'link' and url ~* '^https?://') or (kind = 'file' and storage_path is not null))
);

create table intl.document_links (
  document_id uuid references intl.documents(id) on delete cascade,
  action_id   uuid references intl.actions(id) on delete cascade,
  primary key (document_id, action_id)
);

-- ---------- contacts -----------------------------------------------------
create table intl.contacts (
  id            uuid primary key default gen_random_uuid(),
  full_name     text not null,
  organisation  text,
  role_title    text,
  contact_type  text not null default 'other'
                check (contact_type in ('adviser_tax','adviser_legal','accountant','auditor','bank',
                                        'partner','landlord','government','consultant','internal','other')),
  email         text,
  phone         text,
  country       text,
  handles       text,                      -- what they do for us
  notes         text,
  last_contacted date,
  approved      boolean not null default true,  -- false = suggested from email signatures
  created_at    timestamptz not null default now(),
  updated_at    timestamptz not null default now()
);
create table intl.contact_markets (
  contact_id uuid references intl.contacts(id) on delete cascade,
  market_id  uuid references intl.markets(id) on delete cascade,
  primary key (contact_id, market_id)
);

-- ---------- knowledge & playbooks ----------------------------------------
create table intl.knowledge (
  id          uuid primary key default gen_random_uuid(),
  title       text not null,
  category    text not null default 'playbook'
              check (category in ('playbook','process','reference','research','lesson')),
  market_id   uuid references intl.markets(id) on delete set null,
  country     text,
  body        text not null default '',    -- markdown
  sources     jsonb not null default '[]', -- [{title,url}]
  tags        text[] not null default '{}',
  created_by  uuid references intl.profiles(id),
  updated_by  uuid references intl.profiles(id),
  created_at  timestamptz not null default now(),
  updated_at  timestamptz not null default now()
);

-- ---------- email scan (admin-only raw layer) ----------------------------
create table intl.email_items (
  id            uuid primary key default gen_random_uuid(),
  mailbox       text not null,             -- 'peterm@yochi.com.au', 'finance@yochi.com.au'
  graph_id      text not null unique,      -- Graph message id (never internetMessageId)
  from_address  text,
  from_name     text,
  subject       text,
  received_at   timestamptz,
  web_link      text,
  snippet       text,
  summary       text,
  market_id     uuid references intl.markets(id) on delete set null,
  suggested_market text,                   -- country/region named when no market exists yet
  relevance     numeric(3,2),
  status        text not null default 'new' check (status in ('new','actioned','dismissed','info')),
  created_at    timestamptz not null default now()
);

create table intl.proposals (
  id            uuid primary key default gen_random_uuid(),
  email_item_id uuid references intl.email_items(id) on delete cascade,
  market_id     uuid references intl.markets(id) on delete set null,
  stream        text references intl.streams(code),
  title         text not null,
  description   text,
  suggested_assignee_id uuid references intl.profiles(id),
  suggested_due date,
  priority      text not null default 'normal',
  reason        text,
  status        text not null default 'pending' check (status in ('pending','approved','dismissed')),
  action_id     uuid references intl.actions(id) on delete set null,
  decided_by    uuid references intl.profiles(id),
  decided_at    timestamptz,
  created_at    timestamptz not null default now()
);

-- ---------- agreement fee terms (for the fee/recharge check) -------------
create table intl.fee_terms (
  id          uuid primary key default gen_random_uuid(),
  market_id   uuid not null references intl.markets(id) on delete cascade,
  document_id uuid references intl.documents(id) on delete set null,
  fee_type    text not null check (fee_type in ('royalty','franchise_fee','initial_fee','marketing_fee',
                                                'design_fee','territory_fee','minimum','recharge','other')),
  basis       text,                        -- 'gross receipts', 'net sales', 'per store'
  rate_pct    numeric(6,3),
  amount      numeric(14,2),
  currency    text,
  frequency   text,                        -- 'monthly', 'per store', 'one-off', 'annual'
  due_rule    text,                        -- 'day 7 of following month'
  payer       text,
  payee       text,
  clause_ref  text,
  verified    boolean not null default false,
  notes       text,
  created_at  timestamptz not null default now()
);

-- ---------- Asana mapping -----------------------------------------------
create table intl.asana_projects (
  gid          text primary key,
  name         text not null,
  market_id    uuid references intl.markets(id) on delete set null,  -- null = infer per task
  stream       text references intl.streams(code),
  title_filter text,                       -- only import tasks whose title matches (ILIKE pattern)
  push_new     boolean not null default false,   -- Hub-created actions for this market go here
  sync_enabled boolean not null default true,
  last_pulled_at timestamptz
);

create table intl.sync_log (
  id         bigint generated always as identity primary key,
  job        text not null,
  started_at timestamptz not null default now(),
  finished_at timestamptz,
  ok         boolean,
  stats      jsonb,
  error      text
);

-- ---------- notifications + audit --------------------------------------
create table intl.notify_outbox (
  id         bigint generated always as identity primary key,
  kind       text not null,                -- 'assigned', 'comment', 'digest'
  user_id    uuid references intl.profiles(id) on delete cascade,
  action_id  uuid references intl.actions(id) on delete cascade,
  actor_id   uuid,
  payload    jsonb not null default '{}',
  sent_at    timestamptz,
  created_at timestamptz not null default now()
);

create table intl.audit_log (
  id         bigint generated always as identity primary key,
  table_name text not null,
  row_id     text,
  op         text not null,
  actor_id   uuid,
  old_row    jsonb,
  new_row    jsonb,
  at         timestamptz not null default now()
);

-- ---------- Ask the Hub (question -> researched answer) -----------------
-- Answers are grounded in Hub data the asker can see, the Yo-Chi data lake,
-- the SharePoint document index, email summaries (admin askers only) and
-- web research. Every answer keeps its sources.
create table intl.questions (
  id          uuid primary key default gen_random_uuid(),
  asked_by    uuid not null references intl.profiles(id) on delete cascade,
  market_id   uuid references intl.markets(id) on delete set null,
  question    text not null,
  answer      text,                        -- markdown
  sources     jsonb not null default '[]', -- [{kind,title,url|ref}]
  status      text not null default 'pending' check (status in ('pending','answered','failed')),
  saved_to_knowledge uuid references intl.knowledge(id) on delete set null,
  error       text,
  created_at  timestamptz not null default now(),
  answered_at timestamptz
);
create index on intl.questions(asked_by, created_at desc);
