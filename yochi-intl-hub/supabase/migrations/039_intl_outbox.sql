-- Outbox: every email draft in one place, editable before it is opened in Outlook (never sent by the Hub).
-- The Hub's original wording is kept when a person edits a draft, so the learning loop can compare the two.
-- Drafts whose task closed, or whose wait ended, or that sat unused for 30 days, expire (not a "discard":
-- expiry is not a judgement on the draft and the learning loop ignores it).
alter table intl.email_drafts add column if not exists kind text not null default 'task' check (kind in ('task','chase','notice'));
alter table intl.email_drafts add column if not exists original_subject text;
alter table intl.email_drafts add column if not exists original_body text;
alter table intl.email_drafts add column if not exists edited_at timestamptz;
alter table intl.email_drafts add column if not exists edited_by uuid references intl.profiles(id);

alter table intl.email_drafts drop constraint if exists email_drafts_status_check;
alter table intl.email_drafts add constraint email_drafts_status_check check (status in ('draft','used','discarded','expired'));

update intl.email_drafts d set kind = 'chase' where exists (select 1 from intl.waits w where w.last_draft_id = d.id);

-- first edit keeps the Hub's wording
create or replace function intl.draft_keep_original() returns trigger language plpgsql as $$
begin
  if (new.body is distinct from old.body or new.subject is distinct from old.subject) and old.status = 'draft' then
    if old.original_body is null then
      new.original_body := old.body;
      new.original_subject := old.subject;
    end if;
    new.edited_at := now();
  end if;
  return new;
end $$;
drop trigger if exists email_drafts_keep_original on intl.email_drafts;
create trigger email_drafts_keep_original before update on intl.email_drafts for each row execute function intl.draft_keep_original();

