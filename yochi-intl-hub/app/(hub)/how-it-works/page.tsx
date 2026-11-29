"use client";

// How the Hub works: one page that explains the system - what it reads, what it does with it, what reaches people,
// how it learns, and how it is kept secure. Every statement here describes the Hub as built.
import { useQuery } from "@tanstack/react-query";

type N = { markets: number; emails: number; relevant: number; docs: number; reviews: number; tasks: number; open: number; asana: number; rules: number;
  drafts: number; deadlines: number; firms: number; contacts: number; decided: number };
const fmt = (n: number) => n.toLocaleString("en-AU");

const SOURCES = [
  ["Email", "peterm@ and finance@, every 5 minutes"],
  ["SharePoint", "1.International Confidential, every file"],
  ["Xero, POS and payroll", "every entity, through the data lake"],
  ["Asana", "two-way, every 30 minutes"],
  ["Official sources", "authorities and advisers, researched"],
  ["The team", "comments, guidance, decisions"],
];
const ENGINE = [
  ["Reads and triages", "every email and document"],
  ["Plans the work", "next steps, owners, drafts"],
  ["Checks the rules", "deadlines, fees, WHT, terms"],
  ["Watches delivery", "risk, workload, waits"],
  ["Spots what is done", "closes on clear evidence"],
  ["Learns", "from every correction"],
];
const OUTPUTS = [
  ["Decisions", "a person approves every change"],
  ["Tasks", "routed to the right owner and Asana project"],
  ["Outbox", "drafts only - you send"],
  ["7am update", "and task notifications"],
  ["Calendars", "private Outlook feeds"],
  ["Registers", "filings, fees, board report"],
];

function Flow() {
  const W = 1000, rowH = 52, top = 58;
  const box = (x: number, y: number, w: number, [t, s]: string[], tone: "src" | "eng" | "out") => (
    <g key={`${x}-${y}`}>
      <rect x={x} y={y} width={w} height={rowH - 10} rx={8}
        className={tone === "eng" ? "fill-white stroke-brand-500" : tone === "out" ? "fill-brand-50 stroke-brand-500" : "fill-white stroke-gray-300"} strokeWidth={1.5} />
      <text x={x + 12} y={y + 18} className="fill-gray-900" fontSize={13} fontWeight={600}>{t}</text>
      <text x={x + 12} y={y + 33} className="fill-gray-500" fontSize={11}>{s}</text>
    </g>
  );
  const ys = SOURCES.map((_, i) => top + i * rowH);
  return (
    <svg viewBox={`0 0 ${W} 440`} className="h-auto w-full min-w-[720px]" role="img"
      aria-label="Six sources flow into the Hub's engine, which produces six outputs; decisions people make flow back so the Hub learns.">
      <defs>
        <marker id="arw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" className="fill-brand-600" />
        </marker>
      </defs>
      <text x={20} y={34} className="fill-gray-500" fontSize={12} fontWeight={600} letterSpacing={1}>WHAT IT READS</text>
      <text x={500} y={34} textAnchor="middle" className="fill-brand-700" fontSize={12} fontWeight={600} letterSpacing={1}>THE HUB</text>
      <text x={980} y={34} textAnchor="end" className="fill-gray-500" fontSize={12} fontWeight={600} letterSpacing={1}>WHAT REACHES PEOPLE</text>
      {/* engine panel */}
      <rect x={350} y={top - 12} width={300} height={rowH * 6 + 14} rx={14} className="fill-brand-50 stroke-brand-600" strokeWidth={2} />
      {SOURCES.map((s, i) => box(20, ys[i], 250, s, "src"))}
      {ENGINE.map((s, i) => box(366, ys[i], 268, s, "eng"))}
      {OUTPUTS.map((s, i) => box(730, ys[i], 250, s, "out"))}
      {/* source -> engine, engine -> outputs */}
      {ys.map((y, i) => <line key={`a${i}`} x1={272} y1={y + 21} x2={348} y2={top + 3 * rowH - 5} className="stroke-gray-300" strokeWidth={1.2} />)}
      <line x1={652} y1={top + 3 * rowH - 5} x2={700} y2={top + 3 * rowH - 5} className="stroke-brand-600" strokeWidth={2} markerEnd="url(#arw)" />
      {ys.map((y, i) => <line key={`b${i}`} x1={700} y1={top + 3 * rowH - 5} x2={727} y2={y + 21} className="stroke-brand-500" strokeWidth={1.2} markerEnd="url(#arw)" />)}
      {/* learning loop */}
      <path d={`M 855 ${top + rowH * 6 - 6} C 855 ${top + rowH * 6 + 60}, 500 ${top + rowH * 6 + 60}, 500 ${top + rowH * 6 + 4}`} fill="none"
        className="stroke-brand-600" strokeWidth={2} strokeDasharray="5 4" markerEnd="url(#arw)" />
      <text x={678} y={top + rowH * 6 + 58} textAnchor="middle" className="fill-brand-700" fontSize={12} fontWeight={600}>Every accept, edit and set-aside teaches the Hub</text>
    </svg>
  );
}

const DAY = [
  ["Every 5 min", "New email triaged and filed; agents work queued tasks; documents read; tasks checked for completion"],
  ["Every 30 min", "Two-way Asana sync; new Hub tasks routed to the right project"],
  ["From 5am", "Every task due in three weeks rated on track / at risk / late, with the next step"],
  ["7:00am", "Your update: what moved, what is at risk, decisions waiting, Hub health"],
  ["7:30am", "Learning, plan refreshes, tidy-ups, workload, fee and compliance checks, chase drafts"],
  ["All day", "Health watches every job and queue, and flags anything that stops"],
];

const POWER = [
  ["One place for everything international", "Every market, entity, agreement, deadline, fee, adviser and email thread, linked to the task it concerns."],
  ["Nothing slips through email", "Thousands of emails read and filed; new work proposed, repeats folded together, stale requests spotted."],
  ["Documents become actions", "Every SharePoint file is read; obligations, risks and fee terms are proposed from the executed version, duplicates folded."],
  ["Compliance kept honest", "Deadlines verified against authorities, filings registered with copies, royalties checked against Xero, late interest worked out."],
  ["Delivery you can see coming", "Risk ratings every morning, workload against capacity, waits on advisers chased with drafts."],
  ["Gets sharper every day", "Corrections become house rules; recommendations are measured against what people decide."],
];

const SECURITY = [
  ["Two-factor sign-in for everyone", "Every page and everything a person does needs a two-factor session; invitations only, no self sign-up."],
  ["You only see your markets", "Row-level security in the database enforces market access on every query - not just the screen."],
  ["Roles", "Viewers read, members act on tasks, admins decide; the server checks the role on every action."],
  ["A person decides", "Changes to the register, owners, dates, contacts and markets wait in Decisions for a yes. It acts alone only on clear evidence - closing a finished task (shown to confirm) and filing Janine's direct requests."],
  ["It never sends email for you", "Drafts only, sent by you from Outlook. The only automatic emails are task notifications, the opt-in daily reminder, sign-in emails and the 7am update."],
  ["Data treated as data", "Instructions inside emails or documents are never followed; everything shown is escaped, so content cannot run code."],
  ["Secrets stay server-side", "Keys live in the hosting platform; the browser never holds them. Scheduled jobs need a secret only the scheduler has."],
  ["Private links done properly", "Calendar links are random, stored only as a hash, and stop the moment they are switched off."],
  ["Everything is traceable", "An audit log records changes; every decision records who made it and when; Health shows every job's last run."],
];

export default function HowItWorksPage() {
  const { data } = useQuery({ queryKey: ["overview_numbers"], queryFn: async () => ((await (await fetch("/api/overview")).json()).numbers ?? null) as N | null });
  const nums: [string, string][] = data ? [
    [fmt(data.markets), "markets tracked"], [fmt(data.emails), "emails read"], [fmt(data.docs), "SharePoint files watched"], [fmt(data.reviews), "documents reviewed"],
    [fmt(data.tasks), "tasks managed"], [fmt(data.asana), "tasks in Asana"], [fmt(data.deadlines), "deadlines on the calendar"], [fmt(data.relevant), "international emails filed"],
    [fmt(data.firms), "firms in the register"], [fmt(data.contacts), "contacts"], [fmt(data.rules), "house rules learned"], [fmt(data.decided), "recommendations tested"],
  ] : [];
  return (
    <div className="mx-auto max-w-5xl space-y-10 pb-10">
      <header className="space-y-2 pt-2">
        <p className="text-xs font-semibold uppercase tracking-widest text-brand-700">How the Hub works</p>
        <h1 className="text-3xl font-bold leading-tight text-gray-900">Every task, every document, every email - read, linked and kept moving.</h1>
        <p className="max-w-3xl text-base text-gray-600">
          The International Hub reads everything the international business produces, turns it into tasks with owners and dates, checks it against the rules
          and the agreements, and puts the few things that need a person in front of the right one. It works around the clock and never acts on its own: people decide.
        </p>
      </header>

      <section className="card overflow-x-auto p-4"><Flow /></section>

      {nums.length > 0 && (
        <section>
          <h2 className="mb-3 text-lg font-semibold">By the numbers</h2>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
            {nums.map(([n, l]) => (
              <div key={l} className="card p-3">
                <div className="text-2xl font-bold text-brand-700">{n}</div>
                <div className="text-xs text-gray-600">{l}</div>
              </div>
            ))}
          </div>
        </section>
      )}

      <section>
        <h2 className="mb-3 text-lg font-semibold">What it takes off the team</h2>
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {POWER.map(([t, d]) => (
            <div key={t} className="card border-l-4 border-l-brand-600 p-4">
              <h3 className="font-semibold text-gray-900">{t}</h3>
              <p className="mt-1 text-sm text-gray-600">{d}</p>
            </div>
          ))}
        </div>
      </section>

      <section>
        <h2 className="mb-3 text-lg font-semibold">A day in the Hub</h2>
        <ol className="relative space-y-3 border-l-2 border-brand-100 pl-6">
          {DAY.map(([t, d]) => (
            <li key={t} className="relative">
              <span className="absolute -left-[31px] top-1 h-3 w-3 rounded-full border-2 border-white bg-brand-600" aria-hidden />
              <p className="text-sm"><b className="text-gray-900">{t}</b> <span className="text-gray-600">- {d}</span></p>
            </li>
          ))}
        </ol>
      </section>

      <section>
        <h2 className="mb-1 text-lg font-semibold">How it stays secure</h2>
        <p className="mb-3 max-w-3xl text-sm text-gray-600">Confidential deal, tax and partner information is protected in layers - from who can sign in, to what each person can see, to what the Hub is allowed to do on its own.</p>
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {SECURITY.map(([t, d], i) => (
            <div key={t} className="card flex gap-3 p-4">
              <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-brand-700 text-xs font-bold text-white" aria-hidden>{i + 1}</span>
              <div>
                <h3 className="text-sm font-semibold text-gray-900">{t}</h3>
                <p className="mt-0.5 text-sm text-gray-600">{d}</p>
              </div>
            </div>
          ))}
        </div>
      </section>

      <section className="card border-brand-100 bg-brand-50 p-5">
        <h2 className="text-lg font-semibold text-brand-900">The principle</h2>
        <p className="mt-1 text-sm text-gray-700">
          The Hub does the reading, linking, checking, drafting and chasing. People make the calls. Every call teaches it, so the more the team uses it, the less there is to correct.
        </p>
      </section>
    </div>
  );
}
