export type Role = "admin" | "member" | "viewer";
export type Stage =
  | "pipeline" | "negotiating" | "due_diligence" | "signed" | "setting_up" | "trading" | "paused" | "exited";
export type Rag = "green" | "amber" | "red";
export type StreamCode = "setup" | "agreements" | "tax" | "accounting" | "statutory" | "commercial";

export interface Profile {
  id: string; email: string; full_name: string | null; organisation: string | null;
  role: Role; all_markets: boolean; is_active: boolean; digest_opt_in: boolean;
}

export interface Market {
  id: string; code: string; name: string; region: string | null; parent_id: string | null;
  stage: Stage; rag: Rag; partner_name: string | null; structure: string | null;
  yochi_share: number | null; entities: string | null; currency: string | null;
  owner_id: string | null; summary: string | null; next_milestone: string | null;
  next_milestone_date: string | null; sharepoint_folder: string | null; sort: number;
  is_active: boolean; confirmed: boolean; updated_at: string; sales_source?: string | null;
}

export interface ChecklistItem {
  id: string; market_id: string; stream: StreamCode; title: string; guidance: string | null;
  status: "not_started" | "in_progress" | "blocked" | "done" | "na";
  owner_id: string | null; owner_text: string | null; due_date: string | null; notes: string | null; sort: number;
}

export type ActionStatus = "open" | "in_progress" | "waiting" | "done" | "cancelled";
export interface Action {
  id: string; market_id: string | null; stream: StreamCode | null; title: string; description: string | null;
  status: ActionStatus; priority: "low" | "normal" | "high" | "urgent";
  assignee_id: string | null; assignee_text: string | null; requested_by: string | null;
  due_date: string | null; completed_at: string | null; source: string; source_ref: string | null;
  asana_gid: string | null; asana_url: string | null; sync_dirty: boolean; last_synced_at: string | null;
  created_at: string; updated_at: string; recurrence?: string;
}

export interface Comment {
  id: string; action_id: string; author_id: string | null; author_text: string | null; body: string; created_at: string;
}

export interface Issue {
  id: string; market_id: string | null; stream: StreamCode | null; title: string; description: string | null;
  severity: "low" | "medium" | "high" | "critical"; status: "open" | "monitoring" | "resolved";
  owner_id: string | null; owner_text: string | null; raised_by: string | null; raised_at: string;
  resolved_at: string | null; resolution: string | null;
}

export interface HubEvent {
  id: string; market_id: string | null; title: string; kind: string; starts_on: string; notes: string | null;
  obligation_id: string | null;
}

export interface Doc {
  id: string; market_id: string | null; title: string; doc_type: string; version_status: string;
  kind: "link" | "file"; url: string | null; storage_path: string | null; sharepoint_path: string | null;
  sharepoint_status: string; doc_date: string | null; counterparty: string | null; notes: string | null;
  restricted: boolean; created_at: string;
}

export interface Contact {
  id: string; full_name: string; organisation: string | null; role_title: string | null; contact_type: string;
  email: string | null; phone: string | null; country: string | null; handles: string | null; notes: string | null;
  last_contacted: string | null; approved: boolean;
}

export interface Knowledge {
  id: string; title: string; category: string; market_id: string | null; country: string | null;
  body: string; sources: { title: string; url: string }[]; tags: string[]; updated_at: string;
  reviewed_at: string | null; review_every_days: number | null; last_change_note: string | null;
}

export interface FeeTerm {
  id: string; market_id: string; fee_type: string; basis: string | null; rate_pct: number | null;
  amount: number | null; currency: string | null; frequency: string | null; due_rule: string | null;
  payer: string | null; payee: string | null; verified: boolean; notes: string | null;
}
