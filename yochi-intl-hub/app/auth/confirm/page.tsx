"use client";

// Invite / reset links land here. The one-time token is only used when a
// person presses the button: email security scanners (Microsoft Safe Links)
// open links automatically, and a link that verified on page load would be
// used up before the person ever saw it.
import { Suspense, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { sb } from "@/lib/supabase/client";

function Confirm() {
  const params = useSearchParams();
  const router = useRouter();
  const token_hash = params.get("token_hash");
  const type = params.get("type") === "recovery" ? "recovery" : "invite";
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  async function go() {
    if (!token_hash) return;
    setBusy(true);
    setErr(null);
    const { error } = await sb().auth.verifyOtp({ token_hash, type });
    if (error) {
      setBusy(false);
      return setErr("This link has expired or was already used. Ask for a new one, or use Forgot password on the sign-in page.");
    }
    router.replace("/login?set=1");
  }

  return (
    <div className="flex min-h-screen items-center justify-center bg-gradient-to-br from-brand-50 to-white px-4">
      <div className="card w-full max-w-sm p-8 text-center">
        <div className="text-xl font-bold text-brand-700">Yo-Chi International Hub</div>
        <p className="mt-2 text-sm text-gray-600">
          {type === "invite" ? "Welcome. Continue to choose your password and set up two-factor sign-in." : "Continue to choose a new password."}
        </p>
        {token_hash ? (
          <button onClick={go} disabled={busy} className="btn-primary mt-5 w-full justify-center py-2">
            {busy ? "Checking…" : "Continue"}
          </button>
        ) : (
          <p className="mt-4 text-sm text-red-600">This link is incomplete. Open it again from the email.</p>
        )}
        {err && <p className="mt-3 text-sm text-red-600">{err}</p>}
      </div>
    </div>
  );
}

export default function ConfirmPage() {
  return (
    <Suspense>
      <Confirm />
    </Suspense>
  );
}
