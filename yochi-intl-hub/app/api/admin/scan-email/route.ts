import { requireUser } from "@/lib/auth";
import { runEmailScan } from "@/lib/emailrun";

export const fetchCache = "force-no-store";
export const maxDuration = 300;

export async function POST() {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  return runEmailScan("email (manual)");
}
