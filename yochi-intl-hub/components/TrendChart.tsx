"use client";

// One small chart per measure (never two scales on one chart): a 2px line (or thin bars) on a recessive grid,
// a crosshair + tooltip on hover, the latest value labelled. Colour carries no meaning beyond "the series".
import { useState } from "react";
import { format, parseISO } from "date-fns";

type P = { x: string; y: number | null };

export function TrendChart({ title, points, kind = "line", unit = "", note, wide = false }: { title: string; points: P[]; kind?: "line" | "bar"; unit?: string; note?: string; wide?: boolean }) {
  const [hover, setHover] = useState<number | null>(null);
  const W = wide ? 900 : 320, H = wide ? 160 : 120, L = 28, R = 8, T = 10, B = 20;
  const vals = points.map((p) => p.y).filter((v): v is number => v != null);
  const last = [...points].reverse().find((p) => p.y != null);
  const max = Math.max(1, ...vals);
  const top = max <= 4 ? max : Math.ceil(max / 4) * 4;
  const n = points.length;
  const x = (i: number) => (kind === "bar" ? L + ((i + 0.5) * (W - L - R)) / Math.max(1, n) : L + (n <= 1 ? (W - L - R) / 2 : (i * (W - L - R)) / (n - 1)));
  const y = (v: number) => T + (H - T - B) * (1 - v / top);
  const bw = Math.max(2, Math.min(14, (W - L - R) / Math.max(1, n) - 2));
  let path = "";
  points.forEach((p, i) => { if (p.y == null) return; path += `${path && points[i - 1]?.y != null ? "L" : "M"}${x(i).toFixed(1)},${y(p.y).toFixed(1)}`; });
  const ticks = [...new Set([0, top / 2, top].map((v) => Math.round(v)))];
  const h = hover != null ? points[hover] : null;
  const label = (iso: string) => format(parseISO(iso), "d MMM");

  return (
    <figure className="card p-3">
      <figcaption className="flex items-baseline justify-between gap-2">
        <span className="text-xs font-medium text-gray-600">{title}</span>
        <span className="text-lg font-semibold text-gray-900">{last?.y ?? "-"}{unit}</span>
      </figcaption>
      {vals.length === 0 ? <p className="py-8 text-center text-xs text-gray-400">No data yet</p> : (
        <div className="relative">
          <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full" role="img" aria-label={`${title}: latest ${last?.y ?? "none"}`}
            onMouseLeave={() => setHover(null)}
            onMouseMove={(e) => {
              const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
              const px = ((e.clientX - r.left) / r.width) * W;
              let best = 0, bd = Infinity;
              points.forEach((_, i) => { const d = Math.abs(x(i) - px); if (d < bd) { bd = d; best = i; } });
              setHover(best);
            }}>
            {ticks.map((t) => <g key={t}><line x1={L} x2={W - R} y1={y(t)} y2={y(t)} stroke="currentColor" className="text-gray-200" strokeWidth={1} />
              <text x={L - 4} y={y(t) + 3} textAnchor="end" className="fill-gray-400" fontSize={9}>{t}</text></g>)}
            <text x={L} y={H - 4} className="fill-gray-400" fontSize={9}>{label(points[0].x)}</text>
            {n > 1 && <text x={W - R} y={H - 4} textAnchor="end" className="fill-gray-400" fontSize={9}>{label(points[n - 1].x)}</text>}
            {kind === "bar"
              ? points.map((p, i) => p.y ? <rect key={i} x={x(i) - bw / 2} y={y(p.y)} width={bw} height={Math.max(0, y(0) - y(p.y))} rx={2} className={hover === i ? "fill-brand-700" : "fill-brand-500"} /> : null)
              : <>
                  <path d={path} fill="none" stroke="currentColor" className="text-brand-600" strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
                  {points.map((p, i) => p.y != null && (n <= 14 || i === n - 1) ? <circle key={i} cx={x(i)} cy={y(p.y)} r={3} className="fill-brand-600 stroke-white" strokeWidth={1.5} /> : null)}
                </>}
            {h && h.y != null && <line x1={x(hover!)} x2={x(hover!)} y1={T} y2={H - B} stroke="currentColor" className="text-gray-400" strokeDasharray="2 2" />}
          </svg>
          {h && (
            <div className="pointer-events-none absolute top-0 rounded border border-gray-200 bg-white px-2 py-1 text-[11px] shadow-sm"
              style={{ left: `${Math.min(70, Math.max(0, (x(hover!) / W) * 100 - 10))}%` }}>
              {kind === "bar" ? `w/c ${label(h.x)}` : label(h.x)}: <b>{h.y ?? "no data"}{h.y != null ? unit : ""}</b>
            </div>
          )}
        </div>
      )}
      {note && <p className="mt-1 text-[11px] text-gray-500">{note}</p>}
    </figure>
  );
}
