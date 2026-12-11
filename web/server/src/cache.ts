import { createHash } from "crypto";
import { readFileSync, writeFileSync, mkdirSync, existsSync } from "fs";
import { join, dirname } from "path";
import { fileURLToPath } from "url";
import type { SimulationParams } from "./types.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const CACHE_DIR = join(__dirname, "..", ".cache");
const CACHE_VERSION = "v3";

mkdirSync(CACHE_DIR, { recursive: true });

export function cacheHash(namespace: string, params: object): string {
  const keys = Object.keys(params).sort();
  const sorted = JSON.stringify(params, keys);
  return createHash("sha256")
    .update(`${CACHE_VERSION}:${namespace}:${sorted}`)
    .digest("hex")
    .slice(0, 16);
}

export function paramHash(params: SimulationParams): string {
  return cacheHash("psych", params);
}

export function getCache<T>(hash: string): T | null {
  const path = join(CACHE_DIR, `${hash}.json`);
  if (!existsSync(path)) return null;
  return JSON.parse(readFileSync(path, "utf-8")) as T;
}

export function setCache<T>(hash: string, data: T): void {
  const path = join(CACHE_DIR, `${hash}.json`);
  writeFileSync(path, JSON.stringify(data));
}
