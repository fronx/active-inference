import { useState } from "react";
import type {
  AgencyParams,
  AgencyPhaseMapCell,
  AgencyPhaseMapResult,
} from "../agencyTypes";

interface Props {
  phaseMap: AgencyPhaseMapResult | null;
  params: AgencyParams;
  loading: boolean;
  onRefresh: () => void;
  onSelectCell: (cell: AgencyPhaseMapCell) => void;
}

type LayerKey = "hierarchyIndex" | "residualGuilt" | "pimoGap";

function cellColor(cell: AgencyPhaseMapCell, layer: LayerKey): string {
  if (layer === "hierarchyIndex") {
    const h = cell.hierarchyIndex;
    if (h >= 0.72) {
      // Strict Hierarchy corner: crimson intensity
      const t = Math.min(1, (h - 0.72) / 0.28);
      return `rgba(220, 38, 38, ${(0.55 + 0.4 * t).toFixed(2)})`;
    }
    if (cell.regimeTone === "purple") return "rgba(124, 58, 237, 0.45)";
    if (cell.regimeTone === "blue") return "rgba(37, 99, 235, 0.30)";
    if (cell.regimeTone === "amber") return "rgba(217, 119, 6, 0.28)";
    if (cell.regimeTone === "teal") return "rgba(13, 148, 136, 0.25)";
    return `rgba(148, 163, 184, ${(0.18 + 0.35 * h).toFixed(2)})`;
  }
  if (layer === "residualGuilt") {
    const t = Math.min(1, cell.residualGuilt / 12.0);
    return `rgba(217, 119, 6, ${(0.10 + 0.85 * t).toFixed(2)})`;
  }
  const t = Math.min(1, cell.pimoGap / 0.85);
  return `rgba(124, 58, 237, ${(0.08 + 0.85 * t).toFixed(2)})`;
}

export function HierarchyPhaseMap({
  phaseMap,
  params,
  loading,
  onRefresh,
  onSelectCell,
}: Props) {
  const [layer, setLayer] = useState<LayerKey>("hierarchyIndex");
  const currentSub = 0.5 * (params.selfAttenuation + params.cultExclusivity);

  if (!phaseMap) {
    return (
      <div className="sweep-placeholder" style={{ height: 280 }}>
        <div>
          <p style={{ marginBottom: 10 }}>
            Map the 2D <strong>Scope × Subsumption</strong> force-alignment plane to see how{" "}
            <strong>Strict Tree Hierarchy</strong> occupies only one corner subset.
          </p>
          <button
            type="button"
            className="mini-btn primary"
            onClick={onRefresh}
            disabled={loading}
          >
            {loading ? "Computing 49 ADEM runs..." : "Compute 2D Hierarchy Phase Map"}
          </button>
        </div>
      </div>
    );
  }

  const n = phaseMap.scopes.length;
  const rows = [...Array(n).keys()].reverse(); // y=1 at top, y=0 at bottom
  const cellLookup = new Map<string, AgencyPhaseMapCell>();
  for (const c of phaseMap.cells) {
    cellLookup.set(`${c.xi}:${c.yi}`, c);
  }

  return (
    <div className="phase-map-wrap">
      <div className="phase-map-toolbar">
        <div className="segmented">
          <button
            type="button"
            className={layer === "hierarchyIndex" ? "active" : ""}
            onClick={() => setLayer("hierarchyIndex")}
          >
            Hierarchy H
          </button>
          <button
            type="button"
            className={layer === "residualGuilt" ? "active" : ""}
            onClick={() => setLayer("residualGuilt")}
          >
            Guilt F_min
          </button>
          <button
            type="button"
            className={layer === "pimoGap" ? "active" : ""}
            onClick={() => setLayer("pimoGap")}
          >
            PIMO |s−b|
          </button>
        </div>
        <button
          type="button"
          className="mini-btn"
          onClick={onRefresh}
          disabled={loading}
        >
          {loading ? "Updating..." : "Refresh"}
        </button>
      </div>

      <div className="phase-grid-outer">
        <div className="phase-y-label">↑ Subsumption (Self Atten. + Excl.)</div>
        <div
          className="phase-grid"
          style={{ gridTemplateColumns: `repeat(${n}, 1fr)` }}
        >
          {rows.map((yi) =>
            phaseMap.scopes.map((_, xi) => {
              const cell = cellLookup.get(`${xi}:${yi}`);
              if (!cell) return null;
              const isSelected =
                Math.abs(cell.cultScope - params.cultScope) < 0.10 &&
                Math.abs(cell.subsumption - currentSub) < 0.10;
              const val =
                layer === "hierarchyIndex"
                  ? cell.hierarchyIndex.toFixed(2)
                  : layer === "residualGuilt"
                    ? cell.residualGuilt.toFixed(1)
                    : cell.pimoGap.toFixed(2);
              const isDarkText =
                !(layer === "hierarchyIndex" && cell.hierarchyIndex >= 0.80) &&
                !(layer === "residualGuilt" && cell.residualGuilt > 7.0) &&
                !(layer === "pimoGap" && cell.pimoGap > 0.55);

              return (
                <button
                  key={`${xi}:${yi}`}
                  type="button"
                  className={`phase-cell${isSelected ? " selected" : ""}`}
                  style={{
                    background: cellColor(cell, layer),
                    color: isDarkText ? "#111827" : "#ffffff",
                  }}
                  title={`Scope=${cell.cultScope.toFixed(2)}, Subsumption=${cell.subsumption.toFixed(2)} — ${cell.regimeLabel} (H=${cell.hierarchyIndex}, F_min=${cell.residualGuilt}, PIMO=${cell.pimoGap})`}
                  onClick={() => onSelectCell(cell)}
                >
                  {val}
                </button>
              );
            }),
          )}
        </div>
      </div>

      <div className="phase-x-label">
        <span>0.0 (Orthogonal)</span>
        <span>Cult Subspace Rank (Scope) →</span>
        <span>1.0 (Full-Rank)</span>
      </div>

      <p className="phase-caption">
        Strict Tree Hierarchy (<code>H ≥ 0.72</code>, crimson corner) covers only{" "}
        <strong>{Math.round(phaseMap.hierarchyFraction * 100)}%</strong> of this force plane.
        Click any cell to jump there ({phaseMap.elapsedMs.toFixed(0)} ms
        {phaseMap.cached ? ", cached" : ""}).
      </p>
    </div>
  );
}
