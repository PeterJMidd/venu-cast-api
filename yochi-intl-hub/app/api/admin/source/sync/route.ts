import { NextResponse } from "next/server";
import { waitUntil } from "@vercel/functions";
import { requireUser } from "@/lib/auth";
import { inventorySources, processSourceQueue } from "@/lib/sourcesync";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const maxDuration = 800;

// POST: check the SharePoint folder for new and changed files now; reviews then run a few at a time.
export async function POST() {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  const db = sbAdmin();
  waitUntil(inventorySources(db).then(() => processSourceQueue(db, 3)).catch((e) => console.error("[source sync]", e instanceof Error ? e.message : e)));
  return NextResponse.json({ ok: true });
}
