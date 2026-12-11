import express from "express";
import cors from "cors";
import {
  startWorker,
  stopWorker,
  runSimulation,
  runCultSimulation,
  runCultSweep,
  runAgencySimulation,
  runAgencyPhaseMap,
} from "./python.js";
import { cacheHash, getCache, setCache, paramHash } from "./cache.js";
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

const app = express();
app.use(cors());
app.use(express.json());

function log(msg: string) {
  console.log(`[server] ${msg}`);
}

const PRESETS: Record<string, SimulationParams> = {
  healthy: {
    efficacyPrior: 0,
    initialEfficacy: 0,
    M2V: -1.5,
    M1V: 3,
    worldRewardScale: 1.0,
    N: 48,
  },
  depressed: {
    efficacyPrior: -2,
    initialEfficacy: -2,
    M2V: 4,
    M1V: 0,
    worldRewardScale: 1.0,
    N: 48,
  },
  manic: {
    efficacyPrior: 2,
    initialEfficacy: 2,
    M2V: 4,
    M1V: 0,
    worldRewardScale: 1.0,
    N: 48,
  },
  therapyDepressed: {
    efficacyPrior: 0,
    initialEfficacy: -2,
    M2V: -1.5,
    M1V: 3,
    worldRewardScale: 1.0,
    N: 48,
  },
  therapyManic: {
    efficacyPrior: 0,
    initialEfficacy: 2,
    M2V: -1.5,
    M1V: 3,
    worldRewardScale: 1.0,
    N: 48,
  },
};

const CULT_PRESETS: Record<string, CultParams> = {
  murmuration: {
    regime: "murmuration",
    edgeRole: "whistleblower",
    edgeRealityPrecision: 3.5,
    edgeInitialStanding: 1.0,
    coreRealityPrecision: -3.0,
    socialPrecision: 3.5,
    policeActionPrecision: -4.0,
    membranePrecision: -4.0,
    realityShock: true,
    nAgents: 8,
    N: 48,
  },
  open_community: {
    regime: "open_community",
    edgeRole: "conformist",
    edgeRealityPrecision: 2.5,
    edgeInitialStanding: 1.0,
    coreRealityPrecision: 2.5,
    socialPrecision: 1.0,
    policeActionPrecision: -4.0,
    membranePrecision: -4.0,
    realityShock: true,
    nAgents: 8,
    N: 48,
  },
  echo_chamber_whistle: {
    regime: "echo_chamber",
    edgeRole: "whistleblower",
    edgeRealityPrecision: 4.5,
    edgeInitialStanding: 1.0,
    coreRealityPrecision: -2.5,
    socialPrecision: 3.5,
    policeActionPrecision: -4.0,
    membranePrecision: -4.0,
    realityShock: true,
    nAgents: 8,
    N: 48,
  },
  cult_whistle: {
    regime: "cult",
    edgeRole: "whistleblower",
    edgeRealityPrecision: 4.5,
    edgeInitialStanding: 1.0,
    coreRealityPrecision: -2.5,
    socialPrecision: 3.5,
    policeActionPrecision: 6.2,
    membranePrecision: 2.5,
    realityShock: true,
    nAgents: 8,
    N: 48,
  },
  internalized_pimo: {
    regime: "internalized_cult",
    edgeRole: "doubter",
    edgeRealityPrecision: 4.2,
    edgeInitialStanding: 1.0,
    coreRealityPrecision: -2.5,
    socialPrecision: 3.5,
    policeActionPrecision: 6.2,
    membranePrecision: 2.5,
    realityShock: true,
    nAgents: 8,
    N: 48,
  },
  internalized_whistle: {
    regime: "internalized_cult",
    edgeRole: "whistleblower",
    edgeRealityPrecision: 5.2,
    edgeInitialStanding: 1.0,
    coreRealityPrecision: -2.5,
    socialPrecision: 3.5,
    policeActionPrecision: 6.2,
    membranePrecision: 2.5,
    realityShock: true,
    nAgents: 8,
    N: 48,
  },
};

app.get("/api/health", (_req, res) => {
  res.json({
    ok: true,
    backend: "python",
    models: ["psychology_v2", "cult_dynamics", "overlapping_agency"],
  });
});

app.get("/api/presets", (_req, res) => {
  res.json(PRESETS);
});

app.get("/api/cult/presets", (_req, res) => {
  res.json(CULT_PRESETS);
});

// Psychology v2 SSE endpoint
app.post("/api/simulate", async (req, res) => {
  const params: SimulationParams = req.body;

  res.setHeader("Content-Type", "text/event-stream");
  res.setHeader("Cache-Control", "no-cache");
  res.setHeader("Connection", "keep-alive");
  res.flushHeaders();

  try {
    const hash = paramHash(params);
    const cached = getCache<SimulationResult>(hash);

    if (cached) {
      log(`Cache hit psych (${hash})`);
    } else {
      log(`Cache miss psych (${hash}) — running Python simulation...`);
      res.write(`data: ${JSON.stringify({ status: "computing" })}\n\n`);
    }

    const result = cached ?? (await runSimulation(params));
    if (!cached) {
      setCache(hash, result);
      log(`Psych simulation complete (${result.elapsedMs}ms), cached as ${hash}`);
    }

    res.write(
      `data: ${JSON.stringify({ meta: { elapsedMs: result.elapsedMs, cached: Boolean(cached) } })}\n\n`,
    );

    const N = result.timesteps.length;
    for (let t = 0; t < N; t++) {
      const point = {
        t: result.timesteps[t],
        freeEnergy: result.freeEnergy[t],
        efficacy: result.efficacy[t],
        efficacyProb: result.efficacyProb[t],
        believedGain: result.believedGain[t],
        mobilization: result.mobilization[t],
        energy: result.energy[t],
        feltEnergy: result.feltEnergy[t],
        reward: result.reward[t],
        fatigue: result.fatigue[t],
        reserves: result.reserves[t],
        capacity: result.capacity[t],
        opportunity: result.opportunity[t],
        actionDrive: result.actionDrive[t],
      };
      res.write(`data: ${JSON.stringify(point)}\n\n`);
    }

    res.write("data: [DONE]\n\n");
    res.end();
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    log(`Error: ${message}`);
    res.write(`data: ${JSON.stringify({ error: message })}\n\n`);
    res.end();
  }
});

// Cult & Murmuration simulation endpoint (cached JSON)
app.post("/api/cult/simulate", async (req, res) => {
  const params: CultParams = req.body;
  try {
    const hash = cacheHash("cult", params);
    const cached = getCache<CultResult>(hash);
    if (cached) {
      log(`Cache hit cult (${hash})`);
      res.json({ ...cached, cached: true });
      return;
    }
    const result = await runCultSimulation(params);
    setCache(hash, result);
    log(`Cult simulation complete (${result.elapsedMs}ms), cached as ${hash}`);
    res.json({ ...result, cached: false });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    log(`Cult error: ${message}`);
    res.status(400).json({ error: message });
  }
});

// Bimodal collective membrane hysteresis phase sweep endpoint (cached JSON)
app.post("/api/cult/sweep", async (req, res) => {
  const params: CultSweepParams = req.body;
  try {
    const hash = cacheHash("cult_sweep", params);
    const cached = getCache<CultSweepResult>(hash);
    if (cached) {
      log(`Cache hit cult_sweep (${hash})`);
      res.json({ ...cached, cached: true });
      return;
    }
    const result = await runCultSweep(params);
    setCache(hash, result);
    log(`Cult sweep complete (${result.elapsedMs}ms), cached as ${hash}`);
    res.json({ ...result, cached: false });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    log(`Cult sweep error: ${message}`);
    res.status(400).json({ error: message });
  }
});

// Overlapping-agency 2D vector simulation endpoint (cached JSON)
app.post("/api/agency/simulate", async (req, res) => {
  const params: AgencyParams = req.body;
  try {
    const hash = cacheHash("agency", params);
    const cached = getCache<AgencyResult>(hash);
    if (cached) {
      log(`Cache hit agency (${hash})`);
      res.json({ ...cached, cached: true });
      return;
    }
    const result = await runAgencySimulation(params);
    setCache(hash, result);
    log(`Agency simulation complete (${result.elapsedMs}ms), cached as ${hash}`);
    res.json({ ...result, cached: false });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    log(`Agency error: ${message}`);
    res.status(400).json({ error: message });
  }
});

// 2D Hierarchy-Subset Phase Map endpoint (cached JSON)
app.post("/api/agency/phase-map", async (req, res) => {
  const params: AgencyPhaseMapParams = req.body;
  try {
    const hash = cacheHash("agency_pm", params);
    const cached = getCache<AgencyPhaseMapResult>(hash);
    if (cached) {
      log(`Cache hit agency_pm (${hash})`);
      res.json({ ...cached, cached: true });
      return;
    }
    const result = await runAgencyPhaseMap(params);
    setCache(hash, result);
    log(`Agency phase map complete (${result.elapsedMs}ms), cached as ${hash}`);
    res.json({ ...result, cached: false });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    log(`Agency phase map error: ${message}`);
    res.status(400).json({ error: message });
  }
});

const PORT = Number(process.env.PORT ?? 3042);

async function main() {
  log("Booting...");
  await startWorker();
  app.listen(PORT, () => {
    log(`Listening on http://localhost:${PORT}`);
  });
}

function shutdown() {
  log("Shutting down...");
  stopWorker();
  process.exit(0);
}

process.on("SIGINT", shutdown);
process.on("SIGTERM", shutdown);

main().catch((err) => {
  console.error("Failed to start:", err);
  stopWorker();
  process.exit(1);
});
