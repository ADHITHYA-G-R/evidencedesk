"use client";

import { LoaderCircle, TriangleAlert, X } from "lucide-react";
import { useEffect, useRef, type ButtonHTMLAttributes, type ReactNode } from "react";

import { FINDING_STATUS_HELP, FINDING_STATUS_LABELS, NON_RISK_STATUSES, SEVERITY_LABELS } from "@/lib/format";
import type { FindingSeverity, FindingStatus } from "@/lib/types";

function cx(...parts: (string | false | null | undefined)[]): string {
  return parts.filter(Boolean).join(" ");
}

type ButtonVariant = "primary" | "secondary" | "ghost" | "danger";

const BUTTON_STYLES: Record<ButtonVariant, string> = {
  primary: "bg-ink text-white hover:bg-ink-soft border border-ink",
  secondary: "bg-surface text-ink border border-line-strong hover:border-ink/40",
  ghost: "bg-transparent text-ink-soft border border-transparent hover:bg-black/[0.04]",
  danger: "bg-danger text-white border border-danger hover:bg-danger/90",
};

export function Button({
  variant = "secondary",
  busy = false,
  icon,
  className,
  children,
  disabled,
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: ButtonVariant; busy?: boolean; icon?: ReactNode }) {
  return (
    <button
      type="button"
      {...rest}
      disabled={disabled || busy}
      aria-busy={busy || undefined}
      className={cx(
        "inline-flex h-9 items-center justify-center gap-2 whitespace-nowrap rounded-md px-3.5 text-sm font-medium transition-colors",
        "disabled:cursor-not-allowed disabled:opacity-50",
        BUTTON_STYLES[variant],
        className,
      )}
    >
      {busy ? <LoaderCircle aria-hidden className="size-4 animate-spin" /> : icon}
      {children}
    </button>
  );
}

export function Spinner({ label }: { label: string }) {
  return (
    <div role="status" className="flex items-center gap-2 text-sm text-muted">
      <LoaderCircle aria-hidden className="size-4 animate-spin" />
      <span>{label}</span>
    </div>
  );
}

export function PageHeader({
  title,
  description,
  actions,
}: {
  title: string;
  description?: ReactNode;
  actions?: ReactNode;
}) {
  return (
    <header className="flex flex-wrap items-end justify-between gap-4 border-b border-line pb-5">
      <div className="min-w-0">
        <h1 className="text-[1.65rem] font-semibold tracking-[-0.02em] text-ink">{title}</h1>
        {description ? <p className="mt-1.5 max-w-3xl text-sm text-muted">{description}</p> : null}
      </div>
      {actions ? <div className="flex flex-wrap items-center gap-2">{actions}</div> : null}
    </header>
  );
}

export function Panel({
  title,
  actions,
  children,
  className,
  bodyClassName,
}: {
  title?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
  bodyClassName?: string;
}) {
  return (
    <section className={cx("rounded-lg border border-line bg-surface", className)}>
      {title ? (
        <div className="flex items-center justify-between gap-3 border-b border-line px-5 py-3">
          <h2 className="text-[0.8125rem] font-semibold uppercase tracking-[0.06em] text-ink-soft">{title}</h2>
          {actions}
        </div>
      ) : null}
      <div className={cx("px-5 py-4", bodyClassName)}>{children}</div>
    </section>
  );
}

export function Notice({
  tone = "neutral",
  title,
  children,
  onDismiss,
}: {
  tone?: "neutral" | "error" | "warning" | "success";
  title?: string;
  children?: ReactNode;
  onDismiss?: () => void;
}) {
  const styles = {
    neutral: "border-line bg-surface text-ink-soft",
    error: "border-danger/30 bg-danger-soft text-danger",
    warning: "border-medium/30 bg-medium-soft text-medium",
    success: "border-ok/30 bg-ok-soft text-ok",
  }[tone];
  return (
    <div role={tone === "error" ? "alert" : "status"} className={cx("flex gap-3 rounded-md border px-4 py-3 text-sm", styles)}>
      {tone === "error" || tone === "warning" ? <TriangleAlert aria-hidden className="mt-0.5 size-4 shrink-0" /> : null}
      <div className="min-w-0 flex-1">
        {title ? <p className="font-medium">{title}</p> : null}
        {children ? <div className={cx(title && "mt-0.5", "text-[0.8125rem] leading-relaxed")}>{children}</div> : null}
      </div>
      {onDismiss ? (
        <button type="button" onClick={onDismiss} aria-label="Dismiss" className="self-start opacity-70 hover:opacity-100">
          <X className="size-4" />
        </button>
      ) : null}
    </div>
  );
}

export function EmptyState({ title, children, action }: { title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="flex flex-col items-start gap-2 rounded-lg border border-dashed border-line-strong bg-surface/60 px-6 py-8">
      <p className="text-sm font-medium text-ink">{title}</p>
      {children ? <div className="max-w-xl text-sm text-muted">{children}</div> : null}
      {action ? <div className="mt-2">{action}</div> : null}
    </div>
  );
}

export function Tag({ children, tone = "neutral", title }: { children: ReactNode; tone?: TagTone; title?: string }) {
  return (
    <span
      title={title}
      className={cx(
        "inline-flex items-center gap-1 whitespace-nowrap rounded px-1.5 py-0.5 text-[0.6875rem] font-medium uppercase tracking-[0.04em]",
        TAG_STYLES[tone],
      )}
    >
      {children}
    </span>
  );
}

type TagTone = "neutral" | "accent" | "ok" | "danger" | "warning" | FindingSeverity;

const TAG_STYLES: Record<TagTone, string> = {
  neutral: "bg-black/[0.05] text-ink-soft",
  accent: "bg-accent-soft text-accent",
  ok: "bg-ok-soft text-ok",
  danger: "bg-danger-soft text-danger",
  warning: "bg-medium-soft text-medium",
  critical: "bg-critical-soft text-critical",
  high: "bg-high-soft text-high",
  medium: "bg-medium-soft text-medium",
  low: "bg-low-soft text-low",
  info: "bg-info-soft text-info",
};

export function SeverityTag({ severity }: { severity: FindingSeverity }) {
  return <Tag tone={severity}>{SEVERITY_LABELS[severity] ?? severity}</Tag>;
}

/** Classification tag: non-risk statuses use the calm info tone, never a warning colour. */
export function FindingStatusTag({ status }: { status: FindingStatus }) {
  return (
    <Tag tone={NON_RISK_STATUSES.has(status) ? "info" : "neutral"} title={FINDING_STATUS_HELP[status]}>
      {FINDING_STATUS_LABELS[status] ?? status}
    </Tag>
  );
}

export function ConfirmDialog({
  open,
  title,
  children,
  confirmLabel,
  busy,
  onConfirm,
  onCancel,
}: {
  open: boolean;
  title: string;
  children: ReactNode;
  confirmLabel: string;
  busy?: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (open && !dialog.open) dialog.showModal();
    if (!open && dialog.open) dialog.close();
  }, [open]);
  return (
    <dialog
      ref={ref}
      onCancel={(event) => {
        event.preventDefault();
        if (!busy) onCancel();
      }}
      className="m-auto w-full max-w-md rounded-lg border border-line bg-surface p-0 text-ink backdrop:bg-black/30"
    >
      <div className="px-6 py-5">
        <h2 className="text-base font-semibold">{title}</h2>
        <div className="mt-2 text-sm text-muted">{children}</div>
      </div>
      <div className="flex justify-end gap-2 border-t border-line px-6 py-3">
        <Button onClick={onCancel} disabled={busy}>
          Cancel
        </Button>
        <Button variant="danger" onClick={onConfirm} busy={busy}>
          {confirmLabel}
        </Button>
      </div>
    </dialog>
  );
}

export function KeyValue({ items }: { items: [string, ReactNode][] }) {
  return (
    <dl className="grid grid-cols-[minmax(7rem,auto)_1fr] gap-x-4 gap-y-2 text-sm">
      {items.map(([key, value]) => (
        <div key={key} className="contents">
          <dt className="text-muted">{key}</dt>
          <dd className="min-w-0 break-words text-ink">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

export { cx };
