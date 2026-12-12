/**
 * Pure Layer-3 Schema-Driven Parameter Sidebar (`SchemaSidebar`).
 *
 * Renders ANY `ParameterSchema<TParams>`, named `PresetSpec`s, the Atlas Tile 01 `commCut`
 * counterfactual toggle, and the transport switcher (`In-Browser TS | Local Python WS | Static .bin Replay`)
 * with ZERO hardcoded engine equations and ZERO `../engine/*` imports.
 */

import { useMemo, useState, type ChangeEvent } from "react";
import type {
  ParameterField,
  ParameterSchema,
  PresetSpec,
  SessionTransportKind,
} from "../../../packages/aif-ts/src/runtime/protocol.js";
import { logSliderToValue, valueToLogSlider } from "./camera.js";
import { PROVENANCE_STYLES } from "./colorMap.js";

const LOG_SLIDER_STEPS = 1000;

function formatNumericValue(value: number, step: number, unit?: string): string {
  if (!Number.isFinite(value)) return "—";
  const decimals = step >= 1 ? 0 : step >= 0.1 ? 1 : step >= 0.01 ? 2 : 3;
  const formatted = value.toFixed(decimals);
  return unit ? `${formatted} ${unit}` : formatted;
}

export type LabTransportChoice = "in-browser-ts" | "ws-python-lab" | "static-bin-replay";

export interface SchemaSidebarProps<TParams extends object> {
  readonly modelLabel: string;
  readonly schema: ParameterSchema<TParams>;
  readonly params: Readonly<TParams>;
  readonly presets: readonly PresetSpec<TParams>[];
  readonly activePresetId?: string | null;
  readonly hasCommCut: boolean;
  readonly commCutActive: boolean;
  readonly transport: SessionTransportKind;
  readonly wsUrl: string;
  readonly wsStatus?: string;
  readonly onChangeParam: (patch: Partial<TParams>) => void;
  readonly onApplyPreset: (presetId: string) => void;
  readonly onSetCommCut: (cut: boolean) => void;
  readonly onSelectTransport: (transport: LabTransportChoice) => void;
  readonly onChangeWsUrl: (url: string) => void;
  readonly onReconnectWs?: () => void;
  readonly onLoadReplayBytes?: (bytes: ArrayBuffer, fileName: string) => void;
  readonly onGenerateDemoReplay?: () => void;
}

export function SchemaSidebar<TParams extends object>({
  modelLabel,
  schema,
  params,
  presets,
  activePresetId = null,
  hasCommCut,
  commCutActive,
  transport,
  wsUrl,
  wsStatus,
  onChangeParam,
  onApplyPreset,
  onSetCommCut,
  onSelectTransport,
  onChangeWsUrl,
  onReconnectWs,
  onLoadReplayBytes,
  onGenerateDemoReplay,
}: SchemaSidebarProps<TParams>) {
  const [expandedGroups, setExpandedGroups] = useState<Record<string, boolean>>({});

  const grouped = useMemo(() => {
    const map = new Map<string, ParameterField<TParams>[]>();
    for (const field of schema) {
      const list = map.get(field.group) ?? [];
      list.push(field);
      map.set(field.group, list);
    }
    return Array.from(map.entries());
  }, [schema]);

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file || !onLoadReplayBytes) return;
    void file.arrayBuffer().then((buf) => {
      onLoadReplayBytes(buf, file.name);
    });
  };

  return (
    <aside className="lab-sidebar lab-surface" aria-label="Model Parameter Controls">
      <div>
        <div className="lab-section-title">Transport Backend</div>
        <div className="lab-segmented" style={{ width: "100%" }}>
          <button
            type="button"
            style={{ flex: 1 }}
            className={transport === "in-browser-ts" ? "active" : ""}
            onClick={() => onSelectTransport("in-browser-ts")}
          >
            In-Browser TS
          </button>
          <button
            type="button"
            style={{ flex: 1 }}
            className={transport === "ws-python-lab" ? "active" : ""}
            onClick={() => onSelectTransport("ws-python-lab")}
          >
            Python WS
          </button>
          <button
            type="button"
            style={{ flex: 1 }}
            className={transport === "static-bin-replay" ? "active" : ""}
            onClick={() => onSelectTransport("static-bin-replay")}
          >
            .bin Replay
          </button>
        </div>
      </div>

      {transport === "ws-python-lab" && (
        <div className="lab-group-card">
          <div className="lab-field-head">
            <span className="lab-field-label">Local Python WebSocket</span>
            {wsStatus && <span className="lab-field-value">{wsStatus}</span>}
          </div>
          <input
            type="text"
            className="lab-input"
            value={wsUrl}
            onChange={(e) => onChangeWsUrl(e.target.value)}
            placeholder="ws://127.0.0.1:8765/sim"
            aria-label="Python WebSocket URL"
          />
          {onReconnectWs && (
            <button type="button" className="lab-btn primary" onClick={onReconnectWs}>
              Connect / Reconnect
            </button>
          )}
        </div>
      )}

      {transport === "static-bin-replay" && (
        <div className="lab-group-card">
          <div className="lab-field-head">
            <span className="lab-field-label">Static .bin Trajectory Stream</span>
          </div>
          {onLoadReplayBytes && (
            <input
              type="file"
              accept=".bin,application/octet-stream"
              onChange={handleFileChange}
              style={{ fontSize: "11px", color: "#cbd5e1" }}
            />
          )}
          {onGenerateDemoReplay && (
            <button type="button" className="lab-btn primary" onClick={onGenerateDemoReplay}>
              Record Local Demo .bin (40 frames)
            </button>
          )}
        </div>
      )}

      {hasCommCut && (
        <div className={`lab-commcut-banner${commCutActive ? " active" : ""}`}>
          <div>
            <div style={{ fontSize: "11.5px", fontWeight: 650, color: "#f8fafc" }}>
              Atlas Tile 01 · commCut
            </div>
            <div style={{ fontSize: "10px", color: commCutActive ? "#fecaca" : "#cbd5e1" }}>
              {commCutActive
                ? "Blanket severed (W_ij = 0, world sensing intact)"
                : "Inter-agent Markov blanket open"}
            </div>
          </div>
          <button
            type="button"
            className={`lab-btn ${commCutActive ? "danger" : "primary"}`}
            onClick={() => onSetCommCut(!commCutActive)}
            aria-pressed={commCutActive}
          >
            {commCutActive ? "Restore" : "Cut Comm"}
          </button>
        </div>
      )}

      <div className="lab-scroll">
        <div>
          <div className="lab-section-title">{modelLabel}</div>
          {presets.length > 0 && (
            <div className="lab-presets" role="group" aria-label="Model Presets">
              {presets.map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  title={preset.summary}
                  className={`lab-chip${activePresetId === preset.id ? " active" : ""}`}
                  onClick={() => onApplyPreset(preset.id)}
                >
                  {preset.label}
                </button>
              ))}
            </div>
          )}
        </div>

        {grouped.map(([groupName, fields]) => {
          const isCollapsible = groupName.startsWith("Advanced");
          const isExpanded = !isCollapsible || Boolean(expandedGroups[groupName]);

          return (
            <div key={groupName} className="lab-group-card" style={{ flexShrink: 0 }}>
              {isCollapsible ? (
                <button
                  type="button"
                  className="lab-section-title"
                  aria-expanded={isExpanded}
                  onClick={() =>
                    setExpandedGroups((prev) => ({
                      ...prev,
                      [groupName]: !prev[groupName],
                    }))
                  }
                  style={{
                    marginBottom: 0,
                    padding: 0,
                    border: "none",
                    background: "transparent",
                    width: "100%",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: "6px",
                    cursor: "pointer",
                    textAlign: "left",
                    flexShrink: 0,
                  }}
                >
                  <span style={{ display: "inline-flex", alignItems: "center", gap: "5px" }}>
                    <span aria-hidden="true" style={{ fontSize: "10px", color: "#64748b" }}>
                      {isExpanded ? "▾" : "▸"}
                    </span>
                    <span>{groupName}</span>
                  </span>
                  <span
                    style={{
                      fontSize: "9.5px",
                      fontWeight: 700,
                      padding: "1px 6px",
                      borderRadius: "999px",
                      background: "rgba(148, 163, 184, 0.14)",
                      border: "1px solid rgba(148, 163, 184, 0.24)",
                      color: "#cbd5e1",
                      fontVariantNumeric: "tabular-nums",
                      letterSpacing: "0.02em",
                      textTransform: "none",
                    }}
                  >
                    {fields.length}
                  </span>
                </button>
              ) : (
                <div className="lab-section-title" style={{ marginBottom: 0, flexShrink: 0 }}>
                  {groupName}
                </div>
              )}
              {isExpanded &&
                fields.map((field) => {
              const tierStyle = field.provenance ? PROVENANCE_STYLES[field.provenance] : null;
              const rawVal = (params as Record<string, unknown>)[field.key];

              if (field.kind === "number") {
                const numVal = typeof rawVal === "number" ? rawVal : field.min;
                const isLog = field.scale === "log" && field.min > 0;
                const sliderMin = isLog ? 0 : field.min;
                const sliderMax = isLog ? LOG_SLIDER_STEPS : field.max;
                const sliderStep = isLog ? 1 : field.step;
                const sliderVal = isLog ? valueToLogSlider(numVal, field.min, field.max) : numVal;

                return (
                  <div key={field.key} className="lab-field" title={field.description}>
                    <div className="lab-field-head">
                      <span className="lab-field-label">
                        {field.label}
                        {tierStyle && (
                          <span
                            className="lab-tier-badge"
                            style={{
                              color: tierStyle.fg,
                              background: tierStyle.bg,
                              borderColor: tierStyle.border,
                            }}
                          >
                            {tierStyle.shortCode}
                          </span>
                        )}
                      </span>
                      <span className="lab-field-value">
                        {formatNumericValue(numVal, field.step, field.unit)}
                      </span>
                    </div>
                    <input
                      type="range"
                      className="lab-slider"
                      min={sliderMin}
                      max={sliderMax}
                      step={sliderStep}
                      value={sliderVal}
                      aria-label={field.label}
                      onChange={(e) => {
                        const raw = Number(e.target.value);
                        const next = isLog
                          ? logSliderToValue(raw, field.min, field.max, field.step)
                          : raw;
                        onChangeParam({ [field.key]: next } as Partial<TParams>);
                      }}
                    />
                    {(field.leftHint || field.rightHint) && (
                      <div className="lab-hints">
                        <span>{field.leftHint ?? ""}</span>
                        <span>{field.rightHint ?? ""}</span>
                      </div>
                    )}
                  </div>
                );
              }

              if (field.kind === "boolean") {
                const boolVal = Boolean(rawVal);
                return (
                  <div key={field.key} className="lab-switch-row" title={field.description}>
                    <span className="lab-field-label" style={{ fontSize: "11.5px" }}>
                      {field.label}
                      {tierStyle && (
                        <span
                          className="lab-tier-badge"
                          style={{
                            color: tierStyle.fg,
                            background: tierStyle.bg,
                            borderColor: tierStyle.border,
                          }}
                        >
                          {tierStyle.shortCode}
                        </span>
                      )}
                    </span>
                    <button
                      type="button"
                      className={`lab-btn ${boolVal ? "primary" : ""}`}
                      aria-pressed={boolVal}
                      onClick={() => {
                        if (field.key === "commCut") {
                          onSetCommCut(!boolVal);
                        } else {
                          onChangeParam({ [field.key]: !boolVal } as Partial<TParams>);
                        }
                      }}
                    >
                      {boolVal ? "ON" : "OFF"}
                    </button>
                  </div>
                );
              }

              // Enum field
              const enumVal = typeof rawVal === "string" ? rawVal : (field.options[0]?.value ?? "");
              return (
                <div key={field.key} className="lab-field" title={field.description}>
                  <div className="lab-field-head">
                    <span className="lab-field-label">
                      {field.label}
                      {tierStyle && (
                        <span
                          className="lab-tier-badge"
                          style={{
                            color: tierStyle.fg,
                            background: tierStyle.bg,
                            borderColor: tierStyle.border,
                          }}
                        >
                          {tierStyle.shortCode}
                        </span>
                      )}
                    </span>
                  </div>
                  <div className="lab-segmented" style={{ width: "100%" }}>
                    {field.options.map((opt) => (
                      <button
                        key={opt.value}
                        type="button"
                        style={{ flex: 1 }}
                        className={enumVal === opt.value ? "active" : ""}
                        onClick={() =>
                          onChangeParam({ [field.key]: opt.value } as Partial<TParams>)
                        }
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>
              );
            })}
            </div>
          );
        })}
      </div>
    </aside>
  );
}
