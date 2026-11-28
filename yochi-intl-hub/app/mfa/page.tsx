"use client";

// Two-factor gate. Everyone enrols an authenticator app (Microsoft / Google
// Authenticator, 1Password) on first sign-in, then enters a 6-digit code
// every session. The database itself refuses data to sessions below aal2.
import { Suspense, useEffect, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { sb } from "@/lib/supabase/client";

function Mfa() {
  const router = useRouter();
  const nextParam = useSearchParams().get("next");
  const next = nextParam && nextParam.startsWith("/") && !nextParam.startsWith("//") ? nextParam : "/";
  const [mode, setMode] = useState<"checking" | "enroll" | "challenge">("checking");
  const [factorId, setFactorId] = useState<string | null>(null);
  const [qr, setQr] = useState<string | null>(null);
  const [secret, setSecret] = useState<string | null>(null);
  const [code, setCode] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    (async () => {
      const s = sb();
      const { data: { user } } = await s.auth.getUser();
      if (!user) return router.replace("/login");
      const { data: aal } = await s.auth.mfa.getAuthenticatorAssuranceLevel();
      if (aal?.currentLevel === "aal2") return router.replace(next);
      const { data: f } = await s.auth.mfa.listFactors();
      const verified = f?.totp?.find((x: { status: string; id: string }) => x.status === "verified");
      if (verified) {
        setFactorId(verified.id);
        setMode("challenge");
      } else setMode("enroll");
    })();
  }, [router, next]);

  async function startEnroll() {
    setBusy(true);
    setErr(null);
    try {
      const s = sb();
      const { data: f } = await s.auth.mfa.listFactors();
      for (const x of f?.all ?? []) if (x.status !== "verified") await s.auth.mfa.unenroll({ factorId: x.id });
      const { data, error } = await s.auth.mfa.enroll({ factorType: "totp", friendlyName: "Authenticator app" });
      if (error) throw error;
      setFactorId(data.id);
      setQr(data.totp.qr_code);
      setSecret(data.totp.secret);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function verify(e: React.FormEvent) {
    e.preventDefault();
    if (!factorId || code.length !== 6) return;
    setBusy(true);
    setErr(null);
    const s = sb();
    const { data: ch, error: cErr } = await s.auth.mfa.challenge({ factorId });
    if (cErr) {
      setBusy(false);
      return setErr(cErr.message);
    }
    const { error } = await s.auth.mfa.verify({ factorId, challengeId: ch.id, code });
    setBusy(false);
    if (error) return setErr("That code did not work. Check the app and try again.");
    router.replace(next);
    router.refresh();
  }

  const codeInput = (
    <form onSubmit={verify} className="mt-3 flex gap-2">
      <input value={code} onChange={(e) => setCode(e.target.value.replace(/\D/g, "").slice(0, 6))}
        placeholder="6-digit code" inputMode="numeric" autoComplete="one-time-code" autoFocus
        className="input text-center text-lg tracking-widest" />
      <button disabled={busy || code.length !== 6} className="btn-primary">Verify</button>
    </form>
  );

  return (
    <div className="flex min-h-screen items-center justify-center bg-gradient-to-br from-brand-50 to-white px-4">
      <div className="card w-full max-w-md p-8">
        {mode === "checking" && <p className="text-sm text-gray-500">Checking…</p>}
        {mode === "enroll" && !qr && (
          <>
            <h1 className="text-lg font-bold">Set up two-factor sign-in</h1>
            <p className="mt-1 text-sm text-gray-600">
              The Hub needs an authenticator app on your phone (Microsoft Authenticator, Google
              Authenticator or 1Password). You scan a QR code once, then enter a 6-digit code each
              time you sign in.
            </p>
            <button onClick={startEnroll} disabled={busy} className="btn-primary mt-4">
              {busy ? "Preparing…" : "Show my QR code"}
            </button>
          </>
        )}
        {mode === "enroll" && qr && (
          <>
            <h1 className="text-lg font-bold">Scan this with your authenticator app</h1>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={qr} alt="Two-factor QR code" className="mx-auto my-3 h-44 w-44" />
            {secret && (
              <p className="break-all text-center text-[11px] text-gray-400">
                Cannot scan? Enter this key: <code>{secret}</code>
              </p>
            )}
            {codeInput}
          </>
        )}
        {mode === "challenge" && (
          <>
            <h1 className="text-lg font-bold">Two-factor check</h1>
            <p className="mt-1 text-sm text-gray-600">Enter the 6-digit code from your authenticator app.</p>
            {codeInput}
          </>
        )}
        {err && <p className="mt-3 text-sm text-red-600">{err}</p>}
        {mode !== "checking" && (
          <button onClick={async () => { await sb().auth.signOut(); router.replace("/login"); }}
            className="mt-4 text-xs text-gray-400 hover:text-gray-600">
            Sign out
          </button>
        )}
      </div>
    </div>
  );
}

export default function MfaPage() {
  return (
    <Suspense>
      <Mfa />
    </Suspense>
  );
}
