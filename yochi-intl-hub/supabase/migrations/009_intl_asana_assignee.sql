-- Remember who Asana had as owner at the last sync, so a Hub owner who is not
-- an Asana user is not overwritten by Asana's (unchanged) owner on the next pull.
alter table intl.actions add column asana_assignee text;
update intl.actions a
set asana_assignee = coalesce((select p.email from intl.profiles p where p.id = a.assignee_id), a.assignee_text)
where a.asana_gid is not null;
