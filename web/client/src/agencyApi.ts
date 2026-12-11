import type {
  AgencyParams,
  AgencyPhaseMapParams,
  AgencyPhaseMapResult,
  AgencyResult,
} from "./agencyTypes";

const API = import.meta.env.VITE_API_URL ?? "";

const simCache = new Map<string, AgencyResult>();
const pmCache = new Map<string, AgencyPhaseMapResult>();

function keyOf(obj: object): string {
  const keys = Object.keys(obj).sort();
  return JSON.stringify(obj, keys);
}

export async function simulateAgency(
  params: AgencyParams,
  signal?: AbortSignal,
): Promise<AgencyResult> {
  const key = keyOf(params);
  const hit = simCache.get(key);
  if (hit) return { ...hit, cached: true };

  const res = await fetch(`${API}/api/agency/simulate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
    signal,
  });
  const data = (await res.json()) as AgencyResult & { error?: string };
  if (!res.ok || data.error) {
    throw new Error(data.error ?? `Server error: ${res.status}`);
  }
  simCache.set(key, data);
  return data;
}

export async function fetchAgencyPhaseMap(
  params: AgencyPhaseMapParams,
  signal?: AbortSignal,
): Promise<AgencyPhaseMapResult> {
  const key = keyOf(params);
  const hit = pmCache.get(key);
  if (hit) return { ...hit, cached: true };

  const res = await fetch(`${API}/api/agency/phase-map`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
    signal,
  });
  const data = (await res.json()) as AgencyPhaseMapResult & { error?: string };
  if (!res.ok || data.error) {
    throw new Error(data.error ?? `Server error: ${res.status}`);
  }
  pmCache.set(key, data);
  return data;
}
