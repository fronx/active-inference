import { useState, useCallback, useEffect, useRef } from "react";
import { ParameterPanel } from "./components/ParameterPanel";
import { ChartGrid } from "./components/ChartGrid";
import { CultPanel } from "./components/CultPanel";
import { CultCharts } from "./components/CultCharts";
import { AgencyPanel } from "./components/AgencyPanel";
import { AgencyCharts } from "./components/AgencyCharts";
import { simulate } from "./api";
import { simulateCult, sweepCultMembrane } from "./cultApi";
import { fetchAgencyPhaseMap, simulateAgency } from "./agencyApi";
import { PRESETS } from "./presets";
import { CULT_PRESETS } from "./cultPresets";
import { AGENCY_PRESETS } from "./agencyPresets";
import type {
  SimulationMeta,
  SimulationParams,
  PresetName,
  TimeStep,
} from "./types";
import type {
  CultParams,
  CultPresetName,
  CultResult,
  CultSweepResult,
} from "./cultTypes";
import type {
  AgencyParams,
  AgencyPhaseMapCell,
  AgencyPhaseMapResult,
  AgencyPresetName,
  AgencyResult,
} from "./agencyTypes";

type ExplorerTab = "agency" | "cult" | "psychology";

const STATUS_LABELS: Record<string, string> = {
  sending: "Sending to Python...",
  computing: "Running simulation...",
  streaming: "Receiving results...",
  cached: "Loading from cache...",
};

function deepEqual(a: object, b: object): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

function detectPreset(params: SimulationParams): PresetName {
  for (const [name, preset] of Object.entries(PRESETS)) {
    if (deepEqual(params, preset)) return name as PresetName;
  }
  return "custom";
}

function detectCultPreset(params: CultParams): CultPresetName {
  for (const [name, preset] of Object.entries(CULT_PRESETS)) {
    if (deepEqual(params, preset)) return name as CultPresetName;
  }
  return "custom";
}

function detectAgencyPreset(params: AgencyParams): AgencyPresetName {
  for (const [name, preset] of Object.entries(AGENCY_PRESETS)) {
    if (deepEqual(params, preset)) return name as AgencyPresetName;
  }
  return "custom";
}

function paramsToSearch(params: SimulationParams): string {
  const preset = detectPreset(params);
  if (preset !== "custom") return `?tab=psychology&p=${preset}`;
  return `?tab=psychology&ep=${params.efficacyPrior}&ie=${params.initialEfficacy}&pv=${params.M2V}&sv=${params.M1V}&wr=${params.worldRewardScale}&n=${params.N}`;
}

function paramsFromSearch(search: string): SimulationParams | null {
  const u = new URLSearchParams(search);
  const p = u.get("p");
  if (p && p in PRESETS) return PRESETS[p as keyof typeof PRESETS];
  const ep = Number(u.get("ep"));
  const ie = u.has("ie") ? Number(u.get("ie")) : ep;
  const pv = Number(u.get("pv"));
  const sv = Number(u.get("sv"));
  const wr = u.has("wr") ? Number(u.get("wr")) : 1.0;
  const n = Number(u.get("n"));
  if (!u.has("ep") || [ep, ie, pv, sv, wr, n].some(isNaN)) return null;
  return {
    efficacyPrior: ep,
    initialEfficacy: ie,
    M2V: pv,
    M1V: sv,
    worldRewardScale: wr,
    N: n,
  };
}

function initialTabFromSearch(search: string): ExplorerTab {
  const u = new URLSearchParams(search);
  const tab = u.get("tab");
  if (tab === "psychology" || tab === "cult" || tab === "agency") return tab;
  if (u.has("p") || u.has("ep")) return "psychology";
  if (u.has("cp")) return "cult";
  return "agency";
}

function cultParamsFromSearch(search: string): CultParams {
  const u = new URLSearchParams(search);
  const cp = u.get("cp");
  if (cp && cp in CULT_PRESETS) {
    return CULT_PRESETS[cp as keyof typeof CULT_PRESETS];
  }
  return CULT_PRESETS.internalized_pimo;
}

function agencyParamsFromSearch(search: string): AgencyParams {
  const u = new URLSearchParams(search);
  const ap = u.get("ap");
  if (ap && ap in AGENCY_PRESETS) {
    return AGENCY_PRESETS[ap as keyof typeof AGENCY_PRESETS];
  }
  return AGENCY_PRESETS.last_days_mortgage;
}

export default function App() {
  const [tab, setTab] = useState<ExplorerTab>(() =>
    initialTabFromSearch(location.search),
  );

  // ---------------- Psychology v2 state ----------------
  const initialPsych = paramsFromSearch(location.search) ?? PRESETS.healthy;
  const [psychParams, setPsychParams] = useState<SimulationParams>(initialPsych);
  const [psychPreset, setPsychPreset] = useState<PresetName>(
    detectPreset(initialPsych),
  );
  const [psychData, setPsychData] = useState<TimeStep[]>([]);
  const [psychMeta, setPsychMeta] = useState<SimulationMeta | null>(null);
  const [psychRunning, setPsychRunning] = useState(false);
  const [psychStatus, setPsychStatus] = useState<string | null>(null);
  const [psychError, setPsychError] = useState<string | null>(null);
  const psychRunId = useRef(0);
  const psychAbortRef = useRef<AbortController | null>(null);
  const psychDebounceRef = useRef<number | null>(null);
  const skipPush = useRef(false);

  // ---------------- Cult & Membrane state ----------------
  const initialCult = cultParamsFromSearch(location.search);
  const [cultParams, setCultParams] = useState<CultParams>(initialCult);
  const [cultPreset, setCultPreset] = useState<CultPresetName>(
    detectCultPreset(initialCult),
  );
  const [cultResult, setCultResult] = useState<CultResult | null>(null);
  const [cultSweep, setCultSweep] = useState<CultSweepResult | null>(null);
  const [cultRunning, setCultRunning] = useState(false);
  const [cultSweeping, setCultSweeping] = useState(false);
  const [cultError, setCultError] = useState<string | null>(null);
  const cultRunId = useRef(0);
  const cultAbortRef = useRef<AbortController | null>(null);
  const cultSweepAbortRef = useRef<AbortController | null>(null);
  const cultDebounceRef = useRef<number | null>(null);

  // ---------------- Overlapping Agency Playground state ----------------
  const initialAgency = agencyParamsFromSearch(location.search);
  const [agencyParams, setAgencyParams] = useState<AgencyParams>(initialAgency);
  const [agencyPreset, setAgencyPreset] = useState<AgencyPresetName>(
    detectAgencyPreset(initialAgency),
  );
  const [agencyResult, setAgencyResult] = useState<AgencyResult | null>(null);
  const [agencyPhaseMap, setAgencyPhaseMap] =
    useState<AgencyPhaseMapResult | null>(null);
  const [agencyRunning, setAgencyRunning] = useState(false);
  const [agencyMapping, setAgencyMapping] = useState(false);
  const [agencyError, setAgencyError] = useState<string | null>(null);
  const agencyRunId = useRef(0);
  const agencyAbortRef = useRef<AbortController | null>(null);
  const agencyMapAbortRef = useRef<AbortController | null>(null);
  const agencyDebounceRef = useRef<number | null>(null);

  const runPsychSim = useCallback((p: SimulationParams, pushHistory: boolean) => {
    if (pushHistory && !skipPush.current) {
      const search = paramsToSearch(p);
      if (location.search !== search) history.pushState(null, "", search);
    }
    skipPush.current = false;

    psychAbortRef.current?.abort();
    const controller = new AbortController();
    psychAbortRef.current = controller;

    const id = ++psychRunId.current;
    setPsychRunning(true);
    setPsychStatus("sending");
    setPsychError(null);
    simulate(
      p,
      (points) => {
        if (psychRunId.current === id) setPsychData(points);
      },
      (s) => {
        if (psychRunId.current === id) setPsychStatus(s);
      },
      (m) => {
        if (psychRunId.current === id) setPsychMeta(m);
      },
      () => {
        if (psychRunId.current === id) {
          setPsychRunning(false);
          setPsychStatus(null);
        }
      },
      (msg) => {
        if (psychRunId.current === id) {
          setPsychError(msg);
          setPsychRunning(false);
          setPsychStatus(null);
        }
      },
      controller.signal,
    );
  }, []);

  const runCultSim = useCallback((p: CultParams, pushHistory: boolean) => {
    if (pushHistory) {
      const preset = detectCultPreset(p);
      const search =
        preset !== "custom" ? `?tab=cult&cp=${preset}` : `?tab=cult`;
      if (location.search !== search) history.pushState(null, "", search);
    }

    cultAbortRef.current?.abort();
    const controller = new AbortController();
    cultAbortRef.current = controller;

    const id = ++cultRunId.current;
    setCultRunning(true);
    setCultError(null);

    simulateCult(p, controller.signal)
      .then((res) => {
        if (cultRunId.current === id) {
          setCultResult(res);
          setCultRunning(false);
        }
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        if (cultRunId.current === id) {
          setCultError(err instanceof Error ? err.message : String(err));
          setCultRunning(false);
        }
      });
  }, []);

  const runCultMembraneSweep = useCallback((p: CultParams) => {
    cultSweepAbortRef.current?.abort();
    const controller = new AbortController();
    cultSweepAbortRef.current = controller;

    setCultSweeping(true);
    setCultError(null);
    const minEdgePrec = p.regime === "internalized_cult" ? 2.0 : 1.0;
    const maxEdgePrec = p.regime === "internalized_cult" ? 5.6 : 4.8;

    sweepCultMembrane(
      {
        regime: p.regime,
        coreRealityPrecision: p.coreRealityPrecision,
        socialPrecision: p.socialPrecision,
        policeActionPrecision: p.policeActionPrecision,
        membranePrecision: p.membranePrecision,
        realityShock: p.realityShock,
        nAgents: p.nAgents,
        minEdgePrec,
        maxEdgePrec,
        steps: 9,
        N: 36,
      },
      controller.signal,
    )
      .then((res) => {
        setCultSweep(res);
        setCultSweeping(false);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setCultError(err instanceof Error ? err.message : String(err));
        setCultSweeping(false);
      });
  }, []);

  const runAgencySim = useCallback((p: AgencyParams, pushHistory: boolean) => {
    if (pushHistory) {
      const preset = detectAgencyPreset(p);
      const search =
        preset !== "custom" ? `?tab=agency&ap=${preset}` : `?tab=agency`;
      if (location.search !== search) history.pushState(null, "", search);
    }

    agencyAbortRef.current?.abort();
    const controller = new AbortController();
    agencyAbortRef.current = controller;

    const id = ++agencyRunId.current;
    setAgencyRunning(true);
    setAgencyError(null);

    simulateAgency(p, controller.signal)
      .then((res) => {
        if (agencyRunId.current === id) {
          setAgencyResult(res);
          setAgencyRunning(false);
        }
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        if (agencyRunId.current === id) {
          setAgencyError(err instanceof Error ? err.message : String(err));
          setAgencyRunning(false);
        }
      });
  }, []);

  const runAgencyMap = useCallback((p: AgencyParams) => {
    agencyMapAbortRef.current?.abort();
    const controller = new AbortController();
    agencyMapAbortRef.current = controller;

    setAgencyMapping(true);
    setAgencyError(null);

    fetchAgencyPhaseMap(
      {
        cultAngleDeg: p.cultAngleDeg,
        cultPolicing: Math.max(p.cultPolicing, 0.7),
        allyStrength: Math.max(p.allyStrength, 0.55),
        gridSize: 7,
        N: 28,
      },
      controller.signal,
    )
      .then((res) => {
        setAgencyPhaseMap(res);
        setAgencyMapping(false);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setAgencyError(err instanceof Error ? err.message : String(err));
        setAgencyMapping(false);
      });
  }, []);

  // Run initial active tab simulation on mount
  useEffect(() => {
    if (tab === "agency") {
      runAgencySim(agencyParams, false);
      runAgencyMap(agencyParams);
    } else if (tab === "cult") {
      runCultSim(cultParams, false);
    } else {
      runPsychSim(psychParams, false);
    }
    return () => {
      psychAbortRef.current?.abort();
      cultAbortRef.current?.abort();
      cultSweepAbortRef.current?.abort();
      agencyAbortRef.current?.abort();
      agencyMapAbortRef.current?.abort();
      if (psychDebounceRef.current !== null)
        window.clearTimeout(psychDebounceRef.current);
      if (cultDebounceRef.current !== null)
        window.clearTimeout(cultDebounceRef.current);
      if (agencyDebounceRef.current !== null)
        window.clearTimeout(agencyDebounceRef.current);
    };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // Handle browser back/forward
  useEffect(() => {
    function onPopState() {
      const nextTab = initialTabFromSearch(location.search);
      setTab(nextTab);
      if (nextTab === "psychology") {
        const p = paramsFromSearch(location.search) ?? PRESETS.healthy;
        setPsychParams(p);
        setPsychPreset(detectPreset(p));
        skipPush.current = true;
        runPsychSim(p, false);
      } else if (nextTab === "cult") {
        const cp = cultParamsFromSearch(location.search);
        setCultParams(cp);
        setCultPreset(detectCultPreset(cp));
        runCultSim(cp, false);
      } else {
        const ap = agencyParamsFromSearch(location.search);
        setAgencyParams(ap);
        setAgencyPreset(detectAgencyPreset(ap));
        runAgencySim(ap, false);
      }
    }
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, [runPsychSim, runCultSim, runAgencySim]);

  const handleSwitchTab = useCallback(
    (next: ExplorerTab) => {
      if (next === tab) return;
      setTab(next);
      if (next === "agency") {
        if (!agencyResult && !agencyRunning) runAgencySim(agencyParams, true);
        else history.pushState(null, "", `?tab=agency`);
        if (!agencyPhaseMap && !agencyMapping) runAgencyMap(agencyParams);
      } else if (next === "cult") {
        if (!cultResult && !cultRunning) runCultSim(cultParams, true);
        else history.pushState(null, "", `?tab=cult`);
      } else {
        if (psychData.length === 0 && !psychRunning)
          runPsychSim(psychParams, true);
        else history.pushState(null, "", paramsToSearch(psychParams));
      }
    },
    [
      tab,
      agencyResult,
      agencyRunning,
      agencyPhaseMap,
      agencyMapping,
      agencyParams,
      cultResult,
      cultRunning,
      cultParams,
      psychData.length,
      psychRunning,
      psychParams,
      runAgencySim,
      runAgencyMap,
      runCultSim,
      runPsychSim,
    ],
  );

  // Psychology handlers
  const handlePsychParamChange = useCallback(
    (p: SimulationParams) => {
      setPsychParams(p);
      setPsychPreset(detectPreset(p));
      if (psychDebounceRef.current !== null)
        window.clearTimeout(psychDebounceRef.current);
      psychDebounceRef.current = window.setTimeout(() => {
        runPsychSim(p, true);
      }, 150);
    },
    [runPsychSim],
  );

  const handlePsychPreset = useCallback(
    (name: PresetName) => {
      if (name === "custom") return;
      if (psychDebounceRef.current !== null)
        window.clearTimeout(psychDebounceRef.current);
      const p = PRESETS[name];
      setPsychParams(p);
      setPsychPreset(name);
      runPsychSim(p, true);
    },
    [runPsychSim],
  );

  const handlePsychRun = useCallback(() => {
    if (psychDebounceRef.current !== null)
      window.clearTimeout(psychDebounceRef.current);
    runPsychSim(psychParams, true);
  }, [psychParams, runPsychSim]);

  // Cult handlers
  const handleCultParamChange = useCallback(
    (p: CultParams) => {
      const regimeChanged =
        p.regime !== cultParams.regime ||
        p.coreRealityPrecision !== cultParams.coreRealityPrecision ||
        p.socialPrecision !== cultParams.socialPrecision ||
        p.policeActionPrecision !== cultParams.policeActionPrecision ||
        p.membranePrecision !== cultParams.membranePrecision;
      if (regimeChanged) setCultSweep(null);

      setCultParams(p);
      setCultPreset(detectCultPreset(p));
      if (cultDebounceRef.current !== null)
        window.clearTimeout(cultDebounceRef.current);
      cultDebounceRef.current = window.setTimeout(() => {
        runCultSim(p, true);
      }, 220);
    },
    [cultParams, runCultSim],
  );

  const handleCultPreset = useCallback(
    (name: CultPresetName) => {
      if (name === "custom") return;
      if (cultDebounceRef.current !== null)
        window.clearTimeout(cultDebounceRef.current);
      const p = CULT_PRESETS[name];
      if (p.regime !== cultParams.regime) setCultSweep(null);
      setCultParams(p);
      setCultPreset(name);
      runCultSim(p, true);
    },
    [cultParams.regime, runCultSim],
  );

  const handleCultRun = useCallback(() => {
    if (cultDebounceRef.current !== null)
      window.clearTimeout(cultDebounceRef.current);
    runCultSim(cultParams, true);
  }, [cultParams, runCultSim]);

  const handleCultSweep = useCallback(() => {
    runCultMembraneSweep(cultParams);
  }, [cultParams, runCultMembraneSweep]);

  // Overlapping Agency handlers
  const handleAgencyParamChange = useCallback(
    (p: AgencyParams) => {
      setAgencyParams(p);
      setAgencyPreset(detectAgencyPreset(p));
      if (agencyDebounceRef.current !== null)
        window.clearTimeout(agencyDebounceRef.current);
      agencyDebounceRef.current = window.setTimeout(() => {
        runAgencySim(p, true);
      }, 120);
    },
    [runAgencySim],
  );

  const handleAgencyPreset = useCallback(
    (name: AgencyPresetName) => {
      if (name === "custom") return;
      if (agencyDebounceRef.current !== null)
        window.clearTimeout(agencyDebounceRef.current);
      const p = AGENCY_PRESETS[name];
      setAgencyParams(p);
      setAgencyPreset(name);
      runAgencySim(p, true);
    },
    [runAgencySim],
  );

  const handleAgencyRun = useCallback(() => {
    if (agencyDebounceRef.current !== null)
      window.clearTimeout(agencyDebounceRef.current);
    runAgencySim(agencyParams, true);
  }, [agencyParams, runAgencySim]);

  const handleAgencyPhaseMap = useCallback(() => {
    runAgencyMap(agencyParams);
  }, [agencyParams, runAgencyMap]);

  const handleSelectPhaseCell = useCallback(
    (cell: AgencyPhaseMapCell) => {
      const next: AgencyParams = {
        ...agencyParams,
        cultScope: cell.cultScope,
        selfAttenuation: cell.subsumption,
        cultExclusivity: cell.subsumption,
        cultPolicing: Math.max(agencyParams.cultPolicing, 0.7),
        allyStrength: Math.max(agencyParams.allyStrength, 0.55),
        cultInitialMembership: 1.0,
      };
      setAgencyParams(next);
      setAgencyPreset(detectAgencyPreset(next));
      runAgencySim(next, true);
    },
    [agencyParams, runAgencySim],
  );

  const psychStatusLabel = psychStatus
    ? (STATUS_LABELS[psychStatus] ?? psychStatus)
    : null;

  return (
    <div className="app">
      <header>
        <div className="header-left">
          <h1>Active Inference Explorer</h1>
          <nav className="tab-switcher" aria-label="Model workspace">
            <button
              type="button"
              className={`tab-btn${tab === "agency" ? " active" : ""}`}
              onClick={() => handleSwitchTab("agency")}
            >
              Hierarchy &amp; Force Space
            </button>
            <button
              type="button"
              className={`tab-btn${tab === "cult" ? " active" : ""}`}
              onClick={() => handleSwitchTab("cult")}
            >
              Cults, Swarms &amp; Membranes
            </button>
            <button
              type="button"
              className={`tab-btn${tab === "psychology" ? " active" : ""}`}
              onClick={() => handleSwitchTab("psychology")}
            >
              Psychology (v2)
            </button>
          </nav>
        </div>

        {tab === "agency" && agencyResult && (
          <span className="timing-badge">
            OverlappingAgency · {agencyResult.elapsedMs.toFixed(0)} ms
            {agencyResult.cached ? " (cached)" : ""}
          </span>
        )}
        {tab === "cult" && cultResult && (
          <span className="timing-badge">
            aif.dsl + ADEM · {cultResult.elapsedMs.toFixed(0)} ms
            {cultResult.cached ? " (cached)" : ""}
          </span>
        )}
        {tab === "psychology" && psychMeta && (
          <span className="timing-badge">
            Python ADEM · {psychMeta.elapsedMs.toFixed(0)} ms
            {psychMeta.cached ? " (cached)" : ""}
          </span>
        )}
      </header>

      {tab === "agency" ? (
        <div className="main">
          <AgencyPanel
            params={agencyParams}
            preset={agencyPreset}
            running={agencyRunning}
            mapping={agencyMapping}
            onChange={handleAgencyParamChange}
            onPreset={handleAgencyPreset}
            onRun={handleAgencyRun}
            onPhaseMap={handleAgencyPhaseMap}
          />
          <div className="chart-area">
            {agencyError && <div className="error">{agencyError}</div>}
            <AgencyCharts
              result={agencyResult}
              phaseMap={agencyPhaseMap}
              params={agencyParams}
              running={agencyRunning}
              mapping={agencyMapping}
              onRefreshPhaseMap={handleAgencyPhaseMap}
              onSelectPhaseCell={handleSelectPhaseCell}
            />
          </div>
        </div>
      ) : tab === "cult" ? (
        <div className="main">
          <CultPanel
            params={cultParams}
            preset={cultPreset}
            running={cultRunning}
            sweeping={cultSweeping}
            onChange={handleCultParamChange}
            onPreset={handleCultPreset}
            onRun={handleCultRun}
            onSweep={handleCultSweep}
          />
          <div className="chart-area">
            {cultError && <div className="error">{cultError}</div>}
            <CultCharts
              result={cultResult}
              sweep={cultSweep}
              params={cultParams}
              running={cultRunning}
              sweeping={cultSweeping}
              onRunSweep={handleCultSweep}
            />
          </div>
        </div>
      ) : (
        <div className="main">
          <ParameterPanel
            params={psychParams}
            preset={psychPreset}
            running={psychRunning}
            onChange={handlePsychParamChange}
            onPreset={handlePsychPreset}
            onRun={handlePsychRun}
          />
          <div className="chart-area">
            {psychError && <div className="error">{psychError}</div>}
            <ChartGrid
              data={psychData}
              worldRewardScale={psychParams.worldRewardScale}
              running={psychRunning}
              statusLabel={psychStatusLabel}
            />
          </div>
        </div>
      )}
    </div>
  );
}
