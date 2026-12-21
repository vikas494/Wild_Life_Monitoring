import type { HealthResponse, ObservationBundle } from "./types";

export const API_BASE =
  (import.meta as unknown as { env?: Record<string, string> }).env?.VITE_API_BASE ||
  "http://localhost:8000/api";

export const MEDIA_HOST = API_BASE.replace(/\/api\/?$/, "");

export function mediaUrl(path: string | null | undefined): string | null {
  if (!path) return null;
  if (path.startsWith("http")) return path;
  return `${MEDIA_HOST}${path}`;
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      msg = err.detail || JSON.stringify(err);
    } catch {
      msg = await res.text();
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => requestJson<HealthResponse>(`${API_BASE}/health`),
  modelInfo: () => requestJson<any>(`${API_BASE}/model-info`),
  analyze: (formData: FormData) =>
    requestJson<ObservationBundle>(`${API_BASE}/analyze`, {
      method: "POST",
      body: formData,
    }),
  observations: (params: Record<string, string | number | boolean | undefined> = {}) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "" && v !== null) qs.set(k, String(v));
    });
    return requestJson<{ total: number; items: ObservationBundle[] }>(
      `${API_BASE}/observations?${qs.toString()}`
    );
  },
  observationDetail: (id: string) =>
    requestJson<ObservationBundle>(`${API_BASE}/observations/${id}`),
  submitHitl: (body: {
    observation_id: string;
    prediction_id: string;
    verdict: "correct" | "fixed" | "not_possible";
    corrected_species?: string;
    notes?: string;
  }) =>
    requestJson<any>(`${API_BASE}/hitl/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  dataStore: () => requestJson<{ total: number; items: any[] }>(`${API_BASE}/stores/data`),
  researchStore: () => requestJson<{ total: number; items: any[] }>(`${API_BASE}/stores/research`),
  updateResearchStatus: (id: string, status: string, notes?: string) =>
    requestJson<any>(`${API_BASE}/stores/research/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ status, notes }),
    }),
  clusters: () => requestJson<{ clusters: any[]; points: any[] }>(`${API_BASE}/clusters`),
  recomputeClusters: () =>
    requestJson<any>(`${API_BASE}/clusters/recompute`, { method: "POST" }),
  trends: () => requestJson<any>(`${API_BASE}/analytics/trends`),
  uploadAdaption: () =>
    requestJson<any>(`${API_BASE}/adaption/upload`, { method: "POST" }),
  exportJsonlUrl: () => `${API_BASE}/adaption/export-jsonl`,
  registerSpecies: (body: {
    species_name: string;
    scientific_name?: string;
    common_name?: string;
    family?: string;
    genus?: string;
    taxonomic_rank?: string;
    cluster_id?: number;
    research_ids?: string[];
    notes?: string;
  }) =>
    requestJson<any>(`${API_BASE}/research/register-species`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  registeredSpecies: () =>
    requestJson<{ total: number; items: any[] }>(`${API_BASE}/research/registered-species`),
  ghostSummary: () => requestJson<any>(`${API_BASE}/ghost/summary`),
  ghostPosteriors: (params: Record<string, string | number | undefined> = {}) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "") qs.set(k, String(v));
    });
    return requestJson<{ total: number; items: any[] }>(`${API_BASE}/ghost/posteriors?${qs.toString()}`);
  },
  ghostTrajectories: (params: Record<string, string | number | undefined> = {}) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "") qs.set(k, String(v));
    });
    return requestJson<{ total: number; category_counts: Record<string, number>; items: any[] }>(
      `${API_BASE}/ghost/trajectories?${qs.toString()}`
    );
  },
  ghostOptimize: (body: {
    budget: number;
    min_per_region: number;
    pool: string;
    w_uncertainty: number;
    w_extinction: number;
    w_bias_gap: number;
    w_degradation: number;
  }) =>
    requestJson<any>(`${API_BASE}/ghost/optimize`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  ghostRecompute: () => requestJson<any>(`${API_BASE}/ghost/recompute`, { method: "POST" }),
  ghostFieldAuditUpdate: (body: {
    site_id: string;
    species_id: string;
    detected: boolean;
    model_score: number | null;
    modality: string;
    firmware: string;
    active_minutes: number;
    source_observation_id?: string | null;
  }) =>
    requestJson<any>(`${API_BASE}/ghost/field-audit-update`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  ghostExportUrl: (artifact: string) => `${API_BASE}/ghost/export/${artifact}`,
};
