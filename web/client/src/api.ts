import type { SimulationMeta, SimulationParams, TimeStep } from "./types";

const API = import.meta.env.VITE_API_URL ?? "";

interface CachedEntry {
  points: TimeStep[];
  elapsedMs: number;
}

const cache = new Map<string, CachedEntry>();

async function hashParams(params: SimulationParams): Promise<string> {
  const sorted = JSON.stringify(params, Object.keys(params).sort());
  const buf = await crypto.subtle.digest(
    "SHA-256",
    new TextEncoder().encode(`v2:${sorted}`),
  );
  return Array.from(new Uint8Array(buf).slice(0, 8))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

export async function simulate(
  params: SimulationParams,
  onPoint: (points: TimeStep[]) => void,
  onStatus: (status: string) => void,
  onMeta: (meta: SimulationMeta) => void,
  onDone: () => void,
  onError: (msg: string) => void,
  signal?: AbortSignal,
): Promise<void> {
  const hash = await hashParams(params);
  const cached = cache.get(hash);
  if (cached) {
    onMeta({ elapsedMs: cached.elapsedMs, cached: true });
    onPoint(cached.points);
    onDone();
    return;
  }

  onStatus("sending");

  let res: Response;
  try {
    res = await fetch(`${API}/api/simulate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
      signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") return;
    onError(err instanceof Error ? err.message : String(err));
    return;
  }

  if (!res.ok || !res.body) {
    onError(`Server error: ${res.status}`);
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  const points: TimeStep[] = [];
  let elapsedMs = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";

    for (const line of lines) {
      if (!line.startsWith("data: ")) continue;
      const payload = line.slice(6);
      if (payload === "[DONE]") {
        cache.set(hash, { points, elapsedMs });
        onPoint([...points]);
        onDone();
        return;
      }
      const parsed = JSON.parse(payload);
      if (parsed.error) {
        onError(parsed.error);
        return;
      }
      if (parsed.meta) {
        elapsedMs = parsed.meta.elapsedMs ?? 0;
        onMeta(parsed.meta as SimulationMeta);
        continue;
      }
      if (parsed.status) {
        onStatus(parsed.status);
        continue;
      }
      points.push(parsed as TimeStep);
      if (points.length === 1) onStatus("streaming");
    }
  }

  if (points.length > 0) {
    cache.set(hash, { points, elapsedMs });
    onPoint([...points]);
  }
  onDone();
}
