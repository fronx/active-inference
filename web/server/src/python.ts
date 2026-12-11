import { spawn, type ChildProcess } from "child_process";
import { existsSync } from "fs";
import { dirname, join } from "path";
import { fileURLToPath } from "url";
import type {
  AgencyParams,
  AgencyPhaseMapParams,
  AgencyPhaseMapResult,
  AgencyResult,
  CultParams,
  CultResult,
  CultSweepParams,
  CultSweepResult,
  SimulationParams,
  SimulationResult,
} from "./types.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = join(__dirname, "..", "..", "..");

function resolvePythonBin(): string {
  if (process.env.AIF_PYTHON) return process.env.AIF_PYTHON;
  const venvBin = join(PROJECT_ROOT, "python", ".venv", "bin", "python");
  if (existsSync(venvBin)) return venvBin;
  return "python3";
}

let worker: ChildProcess | null = null;
let ready = false;
let queue: Array<{
  payload: Record<string, unknown>;
  label: string;
  resolve: (r: unknown) => void;
  reject: (e: Error) => void;
}> = [];
let processing = false;
let stdoutBuffer = "";

function log(msg: string) {
  console.log(`[python] ${msg}`);
}

export function startWorker(): Promise<void> {
  return new Promise((resolve, reject) => {
    const pyBin = resolvePythonBin();
    log(`Starting persistent Python explorer worker (${pyBin})...`);

    worker = spawn(pyBin, ["-u", "-m", "aif.workers.explorer"], {
      cwd: join(PROJECT_ROOT, "python"),
      stdio: ["pipe", "pipe", "pipe"],
    });

    let settled = false;

    worker.stderr!.on("data", (chunk) => {
      const text = chunk.toString().trim();
      if (text) log(`stderr: ${text.slice(0, 300)}`);
    });

    worker.on("close", (code) => {
      log(`Worker exited with code ${code}`);
      ready = false;
      processing = false;
      worker = null;
      if (!settled) {
        settled = true;
        reject(new Error(`Python worker exited before ready (code ${code})`));
      }
      for (const item of queue) {
        item.reject(new Error("Python worker exited unexpectedly"));
      }
      queue = [];
    });

    worker.on("error", (err) => {
      log(`Worker error: ${err.message}`);
      if (!settled) {
        settled = true;
        reject(err);
      }
    });

    worker.stdout!.on("data", (chunk: Buffer) => {
      stdoutBuffer += chunk.toString();
      const lines = stdoutBuffer.split("\n");
      stdoutBuffer = lines.pop() ?? "";

      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed) continue;

        if (trimmed === "__READY__") {
          ready = true;
          log("Explorer worker ready");
          if (!settled) {
            settled = true;
            resolve();
          }
          continue;
        }

        if (trimmed.startsWith("{")) {
          const current = queue.shift();
          processing = false;
          if (current) {
            try {
              const parsed = JSON.parse(trimmed) as Record<string, unknown>;
              if (typeof parsed.error === "string") {
                current.reject(new Error(parsed.error));
              } else {
                const ms = typeof parsed.elapsedMs === "number" ? `${parsed.elapsedMs}ms` : "done";
                log(`${current.label} complete (${ms})`);
                current.resolve(parsed);
              }
            } catch {
              current.reject(
                new Error(`Bad JSON from Python worker: ${trimmed.slice(0, 200)}`),
              );
            }
          }
          processQueue();
        } else {
          log(`stdout: ${trimmed.slice(0, 120)}`);
        }
      }
    });
  });
}

function processQueue() {
  if (processing || queue.length === 0 || !ready || !worker?.stdin) return;
  processing = true;

  const item = queue[0];
  log(`Running ${item.label}...`);
  worker.stdin.write(JSON.stringify(item.payload) + "\n");
}

export function stopWorker() {
  if (worker) {
    log("Stopping Python worker...");
    try {
      worker.stdin?.end();
    } catch {
      // ignore close errors
    }
    worker.kill();
    worker = null;
    ready = false;
    processing = false;
  }
}

function enqueue<T>(payload: Record<string, unknown>, label: string): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    if (!worker || !ready) {
      reject(new Error("Python worker not ready"));
      return;
    }
    queue.push({
      payload,
      label,
      resolve: resolve as (r: unknown) => void,
      reject,
    });
    processQueue();
  });
}

export function runSimulation(
  params: SimulationParams,
): Promise<SimulationResult> {
  return enqueue<SimulationResult>(
    { task: "psychology", ...params },
    `psychology(N=${params.N})`,
  );
}

export function runCultSimulation(params: CultParams): Promise<CultResult> {
  return enqueue<CultResult>(
    { task: "cult", ...params },
    `cult(${params.regime}, N=${params.N})`,
  );
}

export function runCultSweep(params: CultSweepParams): Promise<CultSweepResult> {
  return enqueue<CultSweepResult>(
    { task: "cult_sweep", ...params },
    `cult_sweep(${params.regime}, steps=${params.steps})`,
  );
}

export function runAgencySimulation(params: AgencyParams): Promise<AgencyResult> {
  return enqueue<AgencyResult>(
    { task: "agency", ...params },
    `agency(scope=${params.cultScope.toFixed(2)}, sub=${params.selfAttenuation.toFixed(2)})`,
  );
}

export function runAgencyPhaseMap(
  params: AgencyPhaseMapParams,
): Promise<AgencyPhaseMapResult> {
  return enqueue<AgencyPhaseMapResult>(
    { task: "agency_phase_map", ...params },
    `agency_phase_map(grid=${params.gridSize}x${params.gridSize})`,
  );
}
