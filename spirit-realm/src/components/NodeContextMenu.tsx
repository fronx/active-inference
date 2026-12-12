import { useEffect, useRef } from "react";
import {
  clamp,
  hasCustomAgentOverrides,
  type FieldSnapshot,
} from "../engine/fieldEngine";

export interface ContextMenuState {
  kind: "canvas";
  x: number;
  y: number;
  worldX?: number;
  worldY?: number;
}

interface Props {
  menu: ContextMenuState | null;
  snapshot: FieldSnapshot;
  selectedIds: number[];
  onClose: () => void;
  onSelectIds: (ids: number[]) => void;
  onAddInfluenceAt: (x?: number, y?: number) => void;
  onResetAllOverrides: () => void;
}

export function NodeContextMenu({
  menu,
  snapshot,
  selectedIds,
  onClose,
  onSelectIds,
  onAddInfluenceAt,
  onResetAllOverrides,
}: Props) {
  const ref = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!menu) return;
    const onDown = (e: PointerEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) {
        onClose();
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("pointerdown", onDown, true);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("pointerdown", onDown, true);
      window.removeEventListener("keydown", onKey);
    };
  }, [menu, onClose]);

  if (!menu) return null;

  const canPlaceInfluence = menu.worldX !== undefined && menu.worldY !== undefined;
  const anyCustom = snapshot.agents.some((a) => a.alive && hasCustomAgentOverrides(a));
  const maskingOrOutIds = snapshot.agents
    .filter((a) => a.alive && (a.maskGap > 0.16 || a.stage === "pomo" || a.stage === "apostate"))
    .map((a) => a.id);

  const itemCount =
    1 +
    (canPlaceInfluence ? 1 : 0) +
    (maskingOrOutIds.length > 0 ? 1 : 0) +
    (selectedIds.length > 0 ? 1 : 0) +
    (anyCustom ? 1 : 0);

  const vw = typeof window !== "undefined" ? window.innerWidth : 1440;
  const vh = typeof window !== "undefined" ? window.innerHeight : 900;
  const menuW = 224;
  const estH = 44 + itemCount * 32;
  const left = clamp(menu.x + 4, 12, Math.max(12, vw - menuW - 14));
  const top = clamp(menu.y + 4, 56, Math.max(56, vh - estH - 14));

  return (
    <div
      ref={ref}
      className="sr-ctx-menu"
      style={{ left, top, width: menuW }}
      role="menu"
      aria-label="Canvas context menu"
      onContextMenu={(e) => e.preventDefault()}
    >
      <div className="sr-ctx-head">
        <div className="sr-ctx-title">
          <strong>Canvas</strong>
        </div>
        <button type="button" className="sr-close-btn" onClick={onClose} aria-label="Close menu">
          ×
        </button>
      </div>
      <div className="sr-ctx-list">
        {canPlaceInfluence && (
          <button
            type="button"
            className="sr-ctx-item accent"
            onClick={() => {
              onAddInfluenceAt(menu.worldX, menu.worldY);
              onClose();
            }}
          >
            <span>Place influence here</span>
          </button>
        )}
        <button
          type="button"
          className="sr-ctx-item"
          onClick={() => {
            onSelectIds(snapshot.agents.filter((a) => a.alive).map((a) => a.id));
            onClose();
          }}
        >
          <span>Select all agents</span>
          <span className="sr-ctx-count">{snapshot.metrics.aliveCount}</span>
        </button>
        {maskingOrOutIds.length > 0 && (
          <button
            type="button"
            className="sr-ctx-item"
            onClick={() => {
              onSelectIds(maskingOrOutIds);
              onClose();
            }}
          >
            <span>Select masking &amp; outcasts</span>
            <span className="sr-ctx-count">{maskingOrOutIds.length}</span>
          </button>
        )}
        {selectedIds.length > 0 && (
          <button
            type="button"
            className="sr-ctx-item"
            onClick={() => {
              onSelectIds([]);
              onClose();
            }}
          >
            <span>Clear selection</span>
            <span className="sr-ctx-count">{selectedIds.length}</span>
          </button>
        )}
        {anyCustom && (
          <button
            type="button"
            className="sr-ctx-item danger"
            onClick={() => {
              onResetAllOverrides();
              onClose();
            }}
          >
            <span>Reset all custom settings</span>
          </button>
        )}
      </div>
    </div>
  );
}
