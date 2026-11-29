// The morning steps: what runs each day, in what order, and how a day's progress is judged. Pure (no database) so
// Health and the tests can use it without loading the step code; lib/dailysteps.ts runs the steps.

// Order matters: SharePoint and firms first (fresh inputs), learning before anything that writes plans or proposals,
// the folds before the recommendations that read what is left, plan refreshes after all of it.
export const DAILY: { seq: number; step: string; label: string }[] = [
  { seq: 10, step: "inventory", label: "SharePoint: new and changed files" },
  { seq: 20, step: "firms", label: "Firms, contacts and Xero supplier names" },
  { seq: 30, step: "learning", label: "Learning from yesterday's corrections" },
  { seq: 40, step: "tidy", label: "Task tidy-ups, workload and owners" },
  { seq: 50, step: "proposals", label: "Email proposals: fold repeats, stale check" },
  { seq: 60, step: "docfold", label: "Document findings: fold repeats" },
  { seq: 70, step: "recommend", label: "Recommendations on waiting decisions" },
  { seq: 80, step: "chases", label: "Chase drafts and expired drafts" },
  { seq: 90, step: "routines", label: "Routines that are due" },
  { seq: 100, step: "lessons", label: "Playbooks from finished tasks" },
  { seq: 110, step: "improvement", label: "Plan refreshes and \"Do it\" on tasks due soon" },
];

// the steps for one Melbourne day (pure - tested): the daily list, plus P&L packs on the 10th, monthly reviews on the
// 12th (one step per market so each gets its own time limit) and the weekly briefing on Mondays
export function stepsFor(day: string, packMarkets: string[], reviewMarkets: string[]) {
  const d = new Date(`${day}T00:00:00Z`);
  const out = DAILY.map(({ seq, step }) => ({ seq, step }));
  if (d.getUTCDate() === 10) packMarkets.forEach((m, i) => out.push({ seq: 200 + i, step: `pack:${m}` }));
  if (d.getUTCDate() === 12) {
    reviewMarkets.forEach((m, i) => out.push({ seq: 300 + i, step: `review:${m}` }));
    out.push({ seq: 399, step: "review:group" });
  }
  if (d.getUTCDay() === 1) out.push({ seq: 400, step: "briefing" });
  return out.sort((a, b) => a.seq - b.seq);
}

export function stepLabel(step: string, marketName = (id: string) => id) {
  const d = DAILY.find((s) => s.step === step);
  if (d) return d.label;
  const [kind, arg] = step.split(":");
  if (kind === "pack") return `P&L pack: ${marketName(arg)}`;
  if (kind === "review") return arg === "group" ? "Monthly review: group" : `Monthly review: ${marketName(arg)}`;
  if (kind === "briefing") return "Weekly briefing";
  return step;
}

export const melbDay = (t = new Date()) => t.toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });

// for Health: the latest day's steps - done / waiting / failed, and whether they should have finished by now
export type StepRow = { id: number; run_date: string; seq: number; step: string; status: string; attempts: number; started_at: string | null; finished_at: string | null; error: string | null; stats: unknown };
export function dayStatus(rows: StepRow[], today: string, melbHour: number) {
  const day = rows.reduce((d, r) => (r.run_date > d ? r.run_date : d), "");
  const mine = rows.filter((r) => r.run_date === day);
  const failed = mine.filter((r) => r.status === "failed");
  const open = mine.filter((r) => r.status === "pending" || r.status === "running");
  const done = mine.filter((r) => r.status === "done").length;
  const overdue = open.length > 0 && (day < today || melbHour >= 11);   // all steps normally finish within the hour
  const notQueued = day !== today && melbHour >= 9;                      // the morning job queues them at 7:30 (6:30 in winter)
  const status: "ok" | "warn" | "fail" = notQueued ? "warn" : failed.length || overdue ? (failed.length > 2 || overdue ? "fail" : "warn") : "ok";
  const detail = notQueued ? `Today's steps were not queued - check the morning job${day ? ` (last queued ${day})` : ""}`
    : !day ? "None queued yet - the morning job queues them at 7:30am"
    : `${day}: ${done} of ${mine.length} done${open.length ? `, ${open.length} still to run${overdue ? " (should have finished by 11am)" : ""}` : ""}${failed.length ? `; failed: ${failed.map((f) => f.step).join(", ")}` : ""}`;
  return { day, status, detail, failed, open, done, total: mine.length };
}
