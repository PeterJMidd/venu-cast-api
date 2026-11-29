import { feedFor } from "@/lib/icsfeed";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";

// GET /api/calendar/<token>.ics - the subscription Outlook polls. No sign-in: the private link is the credential
// (only its hash is stored); a revoked link or a deactivated person gets a 404.
export async function GET(_req: Request, { params }: { params: { token: string } }) {
  const token = params.token.replace(/\.ics$/i, "");
  if (!/^[A-Za-z0-9_-]{20,64}$/.test(token)) return new Response("Not found", { status: 404 });
  const ics = await feedFor(sbAdmin(), token).catch((e) => { console.error("[calendar feed]", e instanceof Error ? e.message : e); return undefined; });
  if (ics === undefined) return new Response("Feed unavailable", { status: 503 });
  if (ics === null) return new Response("Not found", { status: 404 });
  return new Response(ics, {
    headers: { "content-type": "text/calendar; charset=utf-8", "cache-control": "private, max-age=900", "content-disposition": 'inline; filename="yochi-international.ics"' },
  });
}
