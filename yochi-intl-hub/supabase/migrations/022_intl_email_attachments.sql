-- Email attachments saved by the Power Automate flow (Intl Hub Email Drop/
-- attachments/<email file>/...) are registered as documents; the email keeps
-- the list so they follow it onto the action when a suggestion is approved.
alter table intl.email_items add column attachments jsonb not null default '[]';  -- [{document_id, name, url}]
