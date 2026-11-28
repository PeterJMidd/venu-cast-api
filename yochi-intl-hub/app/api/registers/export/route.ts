import { NextResponse } from "next/server";
import type { SupabaseClient } from "@supabase/supabase-js";
import { requireUser } from "@/lib/auth";
import { sbServer } from "@/lib/supabase/server";
import { buildRegisterWorkbook } from "@/lib/registerexport";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";

// GET: the compliance register as Excel, holding only the markets the signed-in person can see.
export async function GET() {
  const auth = await requireUser("viewer");
  if ("error" in auth) return auth.error;
  const { buffer, filename } = await buildRegisterWorkbook(sbServer() as unknown as SupabaseClient);
  return new NextResponse(buffer as ArrayBuffer, { headers: {
    "content-type": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "content-disposition": `attachment; filename="${filename}"`,
    "cache-control": "no-store",
  } });
}
