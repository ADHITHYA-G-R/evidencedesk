"use client";

import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";

import { api, onUnauthorized, setAccessToken } from "./api";
import type { CurrentUser } from "./types";

// The token lives in sessionStorage so it is dropped when the tab closes. All
// authorization decisions are made by the backend; the client only decides
// which screens to render.
const STORAGE_KEY = "evidencedesk.session";

interface StoredSession {
  token: string;
  expiresAt: string;
}

type AuthState =
  | { status: "loading" }
  | { status: "signed_out"; reason?: string }
  | { status: "signed_in"; user: CurrentUser; expiresAt: string };

interface AuthContextValue {
  state: AuthState;
  user: CurrentUser | null;
  login: (username: string, password: string) => Promise<void>;
  logout: () => Promise<void>;
}

const AuthContext = createContext<AuthContextValue | null>(null);

function readStored(): StoredSession | null {
  try {
    const raw = window.sessionStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as StoredSession;
    if (!parsed.token || Date.parse(parsed.expiresAt) <= Date.now()) return null;
    return parsed;
  } catch {
    return null;
  }
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<AuthState>({ status: "loading" });

  const clear = useCallback((reason?: string) => {
    window.sessionStorage.removeItem(STORAGE_KEY);
    setAccessToken(null);
    setState({ status: "signed_out", reason });
  }, []);

  useEffect(() => {
    onUnauthorized(() => clear("Your session has ended. Sign in again."));
    const stored = readStored();
    if (!stored) {
      clear();
      return () => onUnauthorized(null);
    }
    setAccessToken(stored.token);
    const controller = new AbortController();
    api
      .me(controller.signal)
      .then((user) => setState({ status: "signed_in", user, expiresAt: stored.expiresAt }))
      .catch((error: unknown) => {
        if (error instanceof DOMException && error.name === "AbortError") return;
        clear();
      });
    return () => {
      controller.abort();
      onUnauthorized(null);
    };
  }, [clear]);

  const login = useCallback(async (username: string, password: string) => {
    const result = await api.login(username, password);
    const session: StoredSession = { token: result.access_token, expiresAt: result.expires_at };
    window.sessionStorage.setItem(STORAGE_KEY, JSON.stringify(session));
    setAccessToken(result.access_token);
    const { id, username: name, display_name, role, department } = result.user;
    setState({
      status: "signed_in",
      user: { id, username: name, display_name, role, department },
      expiresAt: result.expires_at,
    });
  }, []);

  const logout = useCallback(async () => {
    try {
      await api.logout();
    } catch {
      // The local session is discarded even if the server is unreachable.
    }
    clear();
  }, [clear]);

  const value = useMemo<AuthContextValue>(
    () => ({ state, user: state.status === "signed_in" ? state.user : null, login, logout }),
    [state, login, logout],
  );
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const context = useContext(AuthContext);
  if (!context) throw new Error("useAuth must be used inside AuthProvider");
  return context;
}
