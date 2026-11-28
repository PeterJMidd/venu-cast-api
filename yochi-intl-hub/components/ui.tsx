"use client";

import { RAG_CLS, STATUS_CLS, statusLabel } from "@/lib/format";

export function Pill({ status }: { status: string }) {
  return (
    <span className={`inline-block whitespace-nowrap rounded-full px-2 py-0.5 text-[11px] font-semibold ${STATUS_CLS[status] ?? "bg-gray-100"}`}>
      {statusLabel(status)}
    </span>
  );
}

export function Rag({ rag, className = "" }: { rag: string; className?: string }) {
  return <span title={rag} className={`inline-block h-2.5 w-2.5 rounded-full ${RAG_CLS[rag] ?? "bg-gray-300"} ${className}`} />;
}

export function Due({ date, state }: { date: string | null; state: string }) {
  if (!date) return <span className="text-xs text-gray-400">No date</span>;
  const cls = state === "overdue" ? "text-red-600 font-semibold" : state === "soon" ? "text-amber-700" : "text-gray-500";
  const d = new Date(date + "T00:00:00");
  return <span className={`whitespace-nowrap text-xs ${cls}`}>{d.toLocaleDateString("en-AU", { day: "numeric", month: "short" })}</span>;
}

export function Progress({ done, total }: { done: number; total: number }) {
  const pct = total ? Math.round((done / total) * 100) : 0;
  return (
    <div className="flex items-center gap-2">
      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-gray-100">
        <div className="h-full rounded-full bg-brand-500" style={{ width: `${pct}%` }} />
      </div>
      <span className="w-9 text-right text-[11px] tabular-nums text-gray-500">{pct}%</span>
    </div>
  );
}

export function Empty({ children }: { children: React.ReactNode }) {
  return <div className="rounded-lg border border-dashed border-gray-300 p-6 text-center text-sm text-gray-400">{children}</div>;
}

export function Section({ title, action, children }: { title: string; action?: React.ReactNode; children: React.ReactNode }) {
  return (
    <section className="card p-4">
      <div className="mb-3 flex items-center justify-between gap-2">
        <h2 className="text-sm font-bold uppercase tracking-wide text-gray-600">{title}</h2>
        {action}
      </div>
      {children}
    </section>
  );
}

export function Modal({ title, onClose, children }: { title: string; onClose: () => void; children: React.ReactNode }) {
  return (
    <div className="fixed inset-0 z-50 flex items-start justify-center overflow-y-auto bg-black/40 p-4 pt-16" onClick={onClose}>
      <div className="card w-full max-w-lg p-5" onClick={(e) => e.stopPropagation()}>
        <div className="mb-4 flex items-center justify-between">
          <h2 className="text-base font-bold">{title}</h2>
          <button onClick={onClose} className="text-gray-400 hover:text-gray-700" aria-label="Close">✕</button>
        </div>
        {children}
      </div>
    </div>
  );
}

export function Kpi({ label, value, tone = "default", href }: { label: string; value: number | string; tone?: "default" | "red" | "amber" | "green"; href?: string }) {
  const cls = { default: "text-gray-900", red: "text-red-600", amber: "text-amber-600", green: "text-emerald-600" }[tone];
  const inner = (
    <div className="card p-4">
      <div className="text-xs font-semibold uppercase tracking-wide text-gray-500">{label}</div>
      <div className={`mt-1 text-2xl font-bold tabular-nums ${cls}`}>{value}</div>
    </div>
  );
  return href ? <a href={href} className="block hover:opacity-90">{inner}</a> : inner;
}
