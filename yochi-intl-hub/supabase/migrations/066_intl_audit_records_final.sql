-- 'final': a document that needs no signature (templates, internal registers, plans, reports) in its final form.
alter table intl.audit_records drop constraint audit_records_status_check;
alter table intl.audit_records add constraint audit_records_status_check check (status in (
  'executed','final','part_signed','unsigned','draft','superseded','not_found','not_needed','unclear',
  'in_place','partial','missing','unknown'));
