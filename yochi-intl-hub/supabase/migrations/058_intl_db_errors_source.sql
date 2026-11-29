-- Failed database calls from people's screens too, not only the jobs: where the call came from, and who made it.
-- 'job' = the service-role client (cron jobs, admin actions); 'server' = an API route acting as the signed-in person;
-- 'browser' = the Hub's pages (reported through /api/db-error, which checks the sign-in).
alter table intl.db_errors add column source text not null default 'job' check (source in ('job', 'server', 'browser'));
alter table intl.db_errors add column user_id uuid;   -- no foreign key: recording must never fail on it
alter table intl.db_errors add column page text;   -- browser only: the page path (no query string)
