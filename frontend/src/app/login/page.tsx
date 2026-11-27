"use client";

import { useRouter } from "next/navigation";
import { useEffect, useState, type FormEvent } from "react";

import { Button, Notice, Spinner } from "@/components/ui";
import { ApiError } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { errorMessage } from "@/lib/format";

export default function LoginPage() {
  const { state, login } = useAuth();
  const router = useRouter();
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (state.status === "signed_in") router.replace("/");
  }, [state.status, router]);

  async function onSubmit(event: FormEvent) {
    event.preventDefault();
    if (submitting) return;
    setSubmitting(true);
    setError(null);
    try {
      await login(username.trim(), password);
      setPassword("");
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) setError("The username or password is incorrect.");
      else setError(errorMessage(err));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <main className="flex min-h-screen items-center justify-center px-6">
      <div className="w-full max-w-sm">
        <div className="mb-8">
          <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted">EvidenceDesk</p>
          <h1 className="mt-2 text-2xl font-semibold tracking-[-0.02em]">Sign in</h1>
          <p className="mt-1.5 text-sm text-muted">Accounts are issued by an EvidenceDesk administrator.</p>
        </div>
        {state.status === "loading" ? (
          <Spinner label="Checking session…" />
        ) : (
          <form onSubmit={onSubmit} className="space-y-4 rounded-lg border border-line bg-surface p-6" noValidate>
            {state.status === "signed_out" && state.reason ? <Notice tone="warning">{state.reason}</Notice> : null}
            {error ? <Notice tone="error">{error}</Notice> : null}
            <label className="block text-sm">
              <span className="font-medium">Username</span>
              <input
                name="username"
                autoComplete="username"
                required
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                className="mt-1.5 h-10 w-full rounded-md border border-line-strong bg-surface px-3 text-sm outline-none focus:border-accent"
              />
            </label>
            <label className="block text-sm">
              <span className="font-medium">Password</span>
              <input
                name="password"
                type="password"
                autoComplete="current-password"
                required
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="mt-1.5 h-10 w-full rounded-md border border-line-strong bg-surface px-3 text-sm outline-none focus:border-accent"
              />
            </label>
            <Button type="submit" variant="primary" busy={submitting} disabled={!username || !password} className="w-full">
              Sign in
            </Button>
          </form>
        )}
      </div>
    </main>
  );
}
