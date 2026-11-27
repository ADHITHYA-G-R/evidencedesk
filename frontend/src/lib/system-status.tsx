"use client";

import { createContext, useContext, type ReactNode } from "react";

import { api } from "./api";
import type { SystemStatus } from "./types";
import { useResource, type Resource } from "./use-resource";

const SystemStatusContext = createContext<Resource<SystemStatus> | null>(null);

export function SystemStatusProvider({ children }: { children: ReactNode }) {
  const resource = useResource((signal) => api.systemStatus(signal));
  return <SystemStatusContext.Provider value={resource}>{children}</SystemStatusContext.Provider>;
}

export function useSystemStatus(): Resource<SystemStatus> {
  const value = useContext(SystemStatusContext);
  if (!value) throw new Error("useSystemStatus must be used inside SystemStatusProvider");
  return value;
}
