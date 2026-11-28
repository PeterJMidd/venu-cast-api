"use client";

// Opens the browser's print dialog; choose "Save as PDF" to keep a copy for
// advisers or the board. Print styling lives in globals.css.
export default function PrintButton({ label = "Print / PDF" }: { label?: string }) {
  return (
    <button onClick={() => window.print()} className="btn-ghost no-print" title="Print, or choose 'Save as PDF' in the print dialog">
      {label}
    </button>
  );
}
