import type {
  CultParams,
  CultResult,
  CultSweepParams,
  CultSweepResult,
} from "./cultTypes";

const API = import.meta.env.VITE_API_URL ?? "";

const simCache = new Map<string, CultResult>();
const sweepCache = new Map<string, CultSweepResult>();

function keyOf(obj: object): string {
  const keys = Object.keys(obj).sort();
  return JSON.stringify(obj, keys);
}

export async function simulateCult(
  params: CultParams,
  signal?: AbortSignal,
): Promise<CultResult> {
  const key = keyOf(params);
  const hit = simCache.get(key);
  if (hit) return { ...hit, cached: true };

  const res = await fetch(`${API}/api/cult/simulate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
    signal,
  });
  const data = (await res.json()) as CultResult & { error?: string };
  if (!res.ok || data.error) {
    throw new Error(data.error ?? `Server error: ${res.status}`);
  }
  simCache.set(key, data);
  return data;
}

export async function sweepCultMembrane(
  params: CultSweepParams,
  signal?: AbortSignal,
): Promise<CultSweepResult> {
  const key = keyOf(params);
  const hit = sweepCache.get(key);
  if (hit) return { ...hit, cached: true };

  const res = await fetch(`${API}/api/cult/sweep`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
    signal,
  });
  const data = (await res.json()) as CultSweepResult & { error?: string };
  if (!res.ok || data.error) {
    throw new Error(data.error ?? `Server error: ${res.status}`);
  }
  sweepCache.set(key, data);
  return data;
}
