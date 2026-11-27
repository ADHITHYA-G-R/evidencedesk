"use client";

import { Upload } from "lucide-react";
import { useRef, useState, type DragEvent } from "react";

import { formatBytes } from "@/lib/format";

import { cx } from "./ui";

export function UploadZone({
  extensions,
  maxBytes,
  disabled,
  onFiles,
}: {
  extensions: string[];
  maxBytes: number | null;
  disabled?: boolean;
  onFiles: (files: File[]) => void;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  function handleDrop(event: DragEvent) {
    event.preventDefault();
    setDragging(false);
    if (disabled) return;
    const files = Array.from(event.dataTransfer.files);
    if (files.length) onFiles(files);
  }

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        if (!disabled) setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
      className={cx(
        "flex flex-col items-center justify-center gap-2 rounded-lg border border-dashed px-6 py-8 text-center transition-colors",
        dragging ? "border-accent bg-accent-soft" : "border-line-strong bg-surface",
        disabled && "opacity-60",
      )}
    >
      <Upload aria-hidden className="size-5 text-muted" strokeWidth={1.75} />
      <p className="text-sm">
        Drag files here, or{" "}
        <button
          type="button"
          disabled={disabled}
          onClick={() => inputRef.current?.click()}
          className="font-medium text-accent underline-offset-2 hover:underline disabled:cursor-not-allowed"
        >
          choose files
        </button>
      </p>
      <p className="text-xs text-muted">
        Supported: {extensions.length ? extensions.join(", ") : "loading…"}
        {maxBytes ? ` · up to ${formatBytes(maxBytes)} each` : ""}
      </p>
      <input
        ref={inputRef}
        type="file"
        multiple
        hidden
        accept={extensions.join(",")}
        onChange={(e) => {
          const files = Array.from(e.target.files ?? []);
          e.target.value = "";
          if (files.length) onFiles(files);
        }}
      />
    </div>
  );
}
