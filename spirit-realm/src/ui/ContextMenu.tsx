import { useEffect, useRef } from "react";
import { clamp } from "./colorMap.js";
import type { RealmContextAction } from "./realmTypes.js";

export interface ContextMenuPos {
  readonly x: number;
  readonly y: number;
  readonly worldX?: number;
  readonly worldY?: number;
}

interface Props {
  menu: ContextMenuPos | null;
  title?: string;
  actions: readonly RealmContextAction[];
  onClose: () => void;
}

export function ContextMenu({
  menu,
  title = "Canvas",
  actions,
  onClose,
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

  const vw = typeof window !== "undefined" ? window.innerWidth : 1440;
  const vh = typeof window !== "undefined" ? window.innerHeight : 900;
  const menuW = 248;
  const estH = 44 + actions.length * 32;
  const left = clamp(menu.x + 4, 12, Math.max(12, vw - menuW - 14));
  const top = clamp(menu.y + 4, 56, Math.max(56, vh - estH - 14));

  return (
    <div
      ref={ref}
      className="sr-ctx-menu"
      style={{ left, top, width: menuW }}
      role="menu"
      aria-label={`${title} menu`}
      onContextMenu={(e) => e.preventDefault()}
    >
      <div className="sr-ctx-head">
        <div className="sr-ctx-title">
          <strong>{title}</strong>
        </div>
        <button type="button" className="sr-close-btn" onClick={onClose} aria-label="Close menu">
          ×
        </button>
      </div>
      <div className="sr-ctx-list">
        {actions.map((act) => (
          <button
            key={act.id}
            type="button"
            className={`sr-ctx-item${act.tone === "accent" ? " accent" : act.tone === "danger" ? " danger" : ""}`}
            onClick={() => {
              act.onSelect();
              onClose();
            }}
          >
            <span>{act.label}</span>
            {act.badge !== undefined && <span className="sr-ctx-count">{act.badge}</span>}
          </button>
        ))}
      </div>
    </div>
  );
}
