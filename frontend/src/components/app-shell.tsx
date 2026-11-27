"use client";

import { FileText, FolderSearch, LayoutDashboard, LogOut, Settings, ShieldAlert } from "lucide-react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, type ReactNode } from "react";

import { useAuth } from "@/lib/auth";
import { SystemStatusProvider, useSystemStatus } from "@/lib/system-status";

import { cx, Spinner } from "./ui";

const NAV = [
  { href: "/", label: "Overview", icon: LayoutDashboard },
  { href: "/documents", label: "Documents", icon: FileText },
  { href: "/investigations", label: "Investigations", icon: FolderSearch },
  { href: "/findings", label: "Risk findings", icon: ShieldAlert },
  { href: "/settings", label: "Settings & status", icon: Settings },
];

function isActive(pathname: string, href: string): boolean {
  return href === "/" ? pathname === "/" : pathname === href || pathname.startsWith(`${href}/`);
}

function ProviderFooter() {
  const { data, error } = useSystemStatus();
  if (error) return <p className="text-[0.75rem] text-rail-text">Status unavailable</p>;
  if (!data) return null;
  return (
    <dl className="space-y-1.5 text-[0.75rem]">
      <div className="flex items-center justify-between gap-2">
        <dt className="text-rail-text">Language model</dt>
        <dd className={data.llm.configured ? "text-white" : "text-[#e8b4a0]"}>
          {data.llm.configured ? "Configured" : "Not configured"}
        </dd>
      </div>
      <div className="flex items-center justify-between gap-2">
        <dt className="text-rail-text">Retrieval</dt>
        <dd className="text-white">{data.retrieval_mode === "hybrid" ? "Hybrid" : "Lexical only"}</dd>
      </div>
    </dl>
  );
}

export function AppShell({ children }: { children: ReactNode }) {
  const { state, user, logout } = useAuth();
  const router = useRouter();
  const pathname = usePathname();

  useEffect(() => {
    if (state.status === "signed_out") router.replace("/login");
  }, [state.status, router]);

  if (state.status !== "signed_in" || !user) {
    return (
      <div className="flex min-h-screen items-center justify-center">
        <Spinner label={state.status === "loading" ? "Checking session…" : "Redirecting to sign in…"} />
      </div>
    );
  }

  return (
    <SystemStatusProvider>
      <div className="flex min-h-screen">
        <aside className="no-print sticky top-0 flex h-screen w-60 shrink-0 flex-col border-r border-rail-line bg-rail text-white">
          <div className="px-5 pb-6 pt-6">
            <Link href="/" className="text-[0.95rem] font-semibold tracking-[-0.01em]">
              EvidenceDesk
            </Link>
            <p className="mt-0.5 text-[0.7rem] uppercase tracking-[0.14em] text-rail-text">Investigation workspace</p>
          </div>
          <nav aria-label="Primary" className="flex-1 px-2">
            <ul className="space-y-0.5">
              {NAV.map(({ href, label, icon: Icon }) => {
                const active = isActive(pathname, href);
                return (
                  <li key={href}>
                    <Link
                      href={href}
                      aria-current={active ? "page" : undefined}
                      className={cx(
                        "flex items-center gap-3 rounded-md px-3 py-2 text-sm transition-colors",
                        active ? "bg-white/[0.09] text-white" : "text-rail-text hover:bg-white/[0.05] hover:text-white",
                      )}
                    >
                      <Icon aria-hidden className="size-4" strokeWidth={1.75} />
                      {label}
                    </Link>
                  </li>
                );
              })}
            </ul>
          </nav>
          <div className="space-y-4 border-t border-rail-line px-5 py-4">
            <ProviderFooter />
            <div className="flex items-center justify-between gap-2">
              <div className="min-w-0">
                <p className="truncate text-sm">{user.display_name || user.username}</p>
                <p className="truncate text-[0.7rem] uppercase tracking-[0.08em] text-rail-text">
                  {user.role}
                  {user.department ? ` · ${user.department}` : ""}
                </p>
              </div>
              <button
                type="button"
                onClick={() => void logout()}
                className="rounded p-1.5 text-rail-text hover:bg-white/[0.06] hover:text-white"
                aria-label="Sign out"
                title="Sign out"
              >
                <LogOut className="size-4" />
              </button>
            </div>
          </div>
        </aside>
        <main className="min-w-0 flex-1">{children}</main>
      </div>
    </SystemStatusProvider>
  );
}
