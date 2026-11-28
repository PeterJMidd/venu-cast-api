import { NextResponse } from "next/server";
import { sbServer } from "./supabase/server";

export type Me = { id: string; email: string; role: "admin" | "member" | "viewer"; full_name: string | null };

// For API routes: require a signed-in, two-factor, active Hub user.
export async function requireUser(minRole: "viewer" | "member" | "admin" = "viewer"):
  Promise<{ me: Me } | { error: NextResponse }> {
  const supabase = sbServer();
  const { data: { user } } = await supabase.auth.getUser();
  if (!user) return { error: NextResponse.json({ error: "Not signed in" }, { status: 401 }) };
  const { data: aal } = await supabase.auth.mfa.getAuthenticatorAssuranceLevel();
  if (aal?.currentLevel !== "aal2")
    return { error: NextResponse.json({ error: "Two-factor sign-in required" }, { status: 401 }) };
  const { data: me } = await supabase.from("profiles")
    .select("id,email,role,full_name,is_active").eq("id", user.id).maybeSingle();
  if (!me || !me.is_active) return { error: NextResponse.json({ error: "No Hub access" }, { status: 403 }) };
  const rank = { viewer: 0, member: 1, admin: 2 } as const;
  if (rank[me.role as Me["role"]] < rank[minRole])
    return { error: NextResponse.json({ error: "Not allowed" }, { status: 403 }) };
  return { me: me as Me };
}

// For cron routes: Vercel sends "Authorization: Bearer <CRON_SECRET>".
export function cronOk(req: Request) {
  const secret = process.env.CRON_SECRET;
  return !!secret && req.headers.get("authorization") === `Bearer ${secret}`;
}
