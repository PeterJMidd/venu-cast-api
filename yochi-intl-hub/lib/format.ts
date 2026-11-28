import { differenceInCalendarDays, format, parseISO } from "date-fns";
import type { Action, Stage } from "./types";

export const STAGES: { code: Stage; label: string }[] = [
  { code: "pipeline", label: "Pipeline" },
  { code: "negotiating", label: "Negotiating" },
  { code: "due_diligence", label: "Due diligence" },
  { code: "signed", label: "Signed" },
  { code: "setting_up", label: "Setting up" },
  { code: "trading", label: "Trading" },
  { code: "paused", label: "Paused" },
  { code: "exited", label: "Exited" },
];
export const stageLabel = (s: string) => STAGES.find((x) => x.code === s)?.label ?? s;

export const STREAMS = [
  { code: "setup", label: "Set-up" },
  { code: "agreements", label: "Agreements & DD" },
  { code: "tax", label: "Tax" },
  { code: "accounting", label: "Accounting & audit" },
  { code: "statutory", label: "Statutory & controls" },
  { code: "commercial", label: "Commercial" },
] as const;
export const streamLabel = (s: string | null) => STREAMS.find((x) => x.code === s)?.label ?? "General";

export const fmtDate = (d: string | null | undefined) => (d ? format(parseISO(d), "d MMM yy") : "—");
// the calendar day of a timestamp in Melbourne (a UTC slice is the previous day before 11am)
export const localDay = (ts: string) => new Date(ts).toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });
export const today = () => new Date().toISOString().slice(0, 10);

export const isOpen = (a: Pick<Action, "status">) => a.status !== "done" && a.status !== "cancelled";
export function dueState(a: Pick<Action, "status" | "due_date">): "overdue" | "soon" | "later" | "none" | "closed" {
  if (!isOpen(a)) return "closed";
  if (!a.due_date) return "none";
  const d = differenceInCalendarDays(parseISO(a.due_date), new Date());
  if (d < 0) return "overdue";
  if (d <= 14) return "soon";
  return "later";
}

export const RAG_CLS: Record<string, string> = {
  green: "bg-emerald-500",
  amber: "bg-amber-400",
  red: "bg-red-500",
};

export const STATUS_CLS: Record<string, string> = {
  open: "bg-gray-100 text-gray-700",
  in_progress: "bg-blue-100 text-blue-700",
  waiting: "bg-amber-100 text-amber-800",
  done: "bg-emerald-100 text-emerald-700",
  cancelled: "bg-gray-100 text-gray-400 line-through",
  not_started: "bg-gray-100 text-gray-600",
  blocked: "bg-red-100 text-red-700",
  na: "bg-gray-50 text-gray-400",
  monitoring: "bg-amber-100 text-amber-800",
  resolved: "bg-emerald-100 text-emerald-700",
};
export const statusLabel = (s: string) =>
  ({ open: "Open", in_progress: "In progress", waiting: "Waiting", done: "Done", cancelled: "Cancelled",
     not_started: "Not started", blocked: "Blocked", na: "N/A", monitoring: "Monitoring", resolved: "Resolved" } as Record<string, string>)[s] ?? s;

export const sharepointUrl = (path: string | null) =>
  path
    ? "https://embraceyochi.sharepoint.com/sites/YochiTeamSharepoint/Shared%20Documents/ALL-SHARES/1.International%20Confidential/" +
      path.split("/").map(encodeURIComponent).join("/")
    : null;
