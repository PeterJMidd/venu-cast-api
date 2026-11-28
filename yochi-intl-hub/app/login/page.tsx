"use client";

import { Suspense, useEffect, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { sb } from "@/lib/supabase/client";

function Login() {
  const router = useRouter();
  const params = useSearchParams();
  const [mode, setMode] = useState<"signin" | "setpassword">("signin");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [error, setError] = useState<string | null>(params.get("err"));
  const [info, setInfo] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (params.get("set") === "1") setMode("setpassword");
    // fallback for links that arrive with tokens in the URL hash
    const h = new URLSearchParams(window.location.hash.slice(1));
    const at = h.get("access_token");
    const rt = h.get("refresh_token");
    if (at && rt) {
      sb().auth.setSession({ access_token: at, refresh_token: rt }).then(({ error }: { error: unknown }) => {
        history.replaceState(null, "", "/login");
        if (!error && /invite|recovery/.test(h.get("type") ?? "")) setMode("setpassword");
      });
    }
  }, [params]);

  async function signIn(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    const { error } = await sb().auth.signInWithPassword({ email: email.trim(), password });
    setBusy(false);
    if (error) setError("Email or password is not right.");
    else router.replace("/mfa");
  }

  async function setNewPassword(e: React.FormEvent) {
    e.preventDefault();
    if (password.length < 12) return setError("Use at least 12 characters.");
    if (password !== confirm) return setError("Passwords do not match.");
    setBusy(true);
    setError(null);
    const { error } = await sb().auth.updateUser({ password });
    setBusy(false);
    if (!error) return router.replace("/mfa");
    // with two-factor already set up, Supabase wants the 6-digit code first
    if (/aal2|assurance|mfa|reauth/i.test(error.message)) {
      setInfo("Confirm with your authenticator code first, then choose the password again.");
      router.replace("/mfa?next=" + encodeURIComponent("/login?set=1"));
    } else setError(error.message);
  }

  async function forgot() {
    setError(null);
    setInfo(null);
    if (!email) return setError("Enter your email above first.");
    await fetch("/api/auth/reset", {
      method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ email: email.trim() }),
    });
    // same message whether or not the address exists
    setInfo("If that address has access, a reset link is on its way.");
  }

  return (
    <div className="flex min-h-screen items-center justify-center bg-gradient-to-br from-brand-50 to-white px-4">
      <div className="card w-full max-w-sm p-8">
        <div className="mb-6 text-center">
          <div className="text-xl font-bold text-brand-700">Yo-Chi International Hub</div>
          <div className="mt-1 text-sm text-gray-500">
            {mode === "signin" ? "Sign in. You will need your authenticator app next." : "Choose a password"}
          </div>
        </div>
        <form onSubmit={mode === "signin" ? signIn : setNewPassword} className="space-y-3">
          {mode === "signin" && (
            <input type="email" required autoComplete="username" placeholder="Email" value={email}
              onChange={(e) => setEmail(e.target.value)} className="input" />
          )}
          <input type="password" required autoComplete={mode === "signin" ? "current-password" : "new-password"}
            placeholder={mode === "signin" ? "Password" : "New password (12+ characters)"} value={password}
            onChange={(e) => setPassword(e.target.value)} className="input" />
          {mode === "setpassword" && (
            <input type="password" required autoComplete="new-password" placeholder="Confirm password"
              value={confirm} onChange={(e) => setConfirm(e.target.value)} className="input" />
          )}
          {error && <div className="text-sm text-red-600">{error}</div>}
          {info && <div className="text-sm text-brand-700">{info}</div>}
          <button type="submit" disabled={busy} className="btn-primary w-full justify-center py-2">
            {busy ? "Working…" : mode === "signin" ? "Sign in" : "Save password"}
          </button>
        </form>
        {mode === "signin" && (
          <button onClick={forgot} className="mt-3 w-full text-center text-xs text-gray-400 hover:text-brand-600">
            Forgot password?
          </button>
        )}
        <p className="mt-6 text-center text-[11px] text-gray-400">Access is by invitation only.</p>
      </div>
    </div>
  );
}

export default function LoginPage() {
  return (
    <Suspense>
      <Login />
    </Suspense>
  );
}
