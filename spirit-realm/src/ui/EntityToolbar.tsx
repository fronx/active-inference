import { useEffect, useRef, useState } from "react";
import type { RealmEventItem, RealmToolbarItem } from "./realmTypes.js";

interface Props {
  items: readonly RealmToolbarItem[];
  events: readonly RealmEventItem[];
  centerOffsetPx: number;
  align?: "center" | "right";
  screenToWorld: (clientX: number, clientY: number) => [number, number] | null;
  onPlaceItem: (kind: string, wx?: number, wy?: number) => void;
  onTriggerEvent: (kind: string) => void;
}

interface DragGhost {
  item: RealmToolbarItem;
  startX: number;
  startY: number;
  x: number;
  y: number;
  dragging: boolean;
  overMap: boolean;
}

export function EntityToolbar({
  items,
  events,
  centerOffsetPx,
  align = "center",
  screenToWorld,
  onPlaceItem,
  onTriggerEvent,
}: Props) {
  const [ghost, setGhost] = useState<DragGhost | null>(null);
  const [hovered, setHovered] = useState<string | null>(null);
  const [hoveredEvent, setHoveredEvent] = useState<string | null>(null);
  const ghostRef = useRef<DragGhost | null>(null);
  const propsRef = useRef({ screenToWorld, onPlaceItem });

  useEffect(() => {
    propsRef.current = { screenToWorld, onPlaceItem };
  });

  const isPointerTracking = ghost !== null;
  useEffect(() => {
    if (!isPointerTracking) return;
    const onMove = (e: PointerEvent) => {
      const cur = ghostRef.current;
      if (!cur) return;
      const dist = Math.hypot(e.clientX - cur.startX, e.clientY - cur.startY);
      const dragging = cur.dragging || dist > 7;
      const overMap = dragging && propsRef.current.screenToWorld(e.clientX, e.clientY) !== null;
      const next: DragGhost = { ...cur, x: e.clientX, y: e.clientY, dragging, overMap };
      ghostRef.current = next;
      setGhost(next);
      if (dragging && !cur.dragging) setHovered(null);
    };

    const onUp = (e: PointerEvent) => {
      const cur = ghostRef.current;
      ghostRef.current = null;
      setGhost(null);
      if (!cur) return;

      const { screenToWorld: toWorldFn, onPlaceItem: placeFn } = propsRef.current;
      if (cur.dragging) {
        const pt = toWorldFn(e.clientX, e.clientY);
        if (pt) placeFn(cur.item.kind, pt[0], pt[1]);
        return;
      }
      placeFn(cur.item.kind);
    };

    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
    };
  }, [isPointerTracking]);

  const startDrag = (item: RealmToolbarItem, e: React.PointerEvent<HTMLButtonElement>) => {
    if (e.button !== 0 || item.mode !== "drag-or-click") return;
    e.preventDefault();
    const initial: DragGhost = {
      item,
      startX: e.clientX,
      startY: e.clientY,
      x: e.clientX,
      y: e.clientY,
      dragging: false,
      overMap: false,
    };
    ghostRef.current = initial;
    setGhost(initial);
  };

  return (
    <>
      <div
        className={`sr-entity-toolbar${align === "right" ? " right-aligned" : ""}`}
        style={align === "right" ? undefined : { left: `calc(50% + ${centerOffsetPx}px)` }}
        role="toolbar"
        aria-label="Add to map"
      >
        {items.map((item) => (
          <button
            key={item.kind}
            type="button"
            aria-label={`${item.name}: ${item.what}`}
            className={`sr-entity-icon ${item.styleClass}${item.active ? " placed" : ""}${item.selected ? " selected" : ""}`}
            onPointerDown={(e) => startDrag(item, e)}
            onClick={() => {
              if (item.mode === "toggle") onPlaceItem(item.kind);
            }}
            onPointerEnter={() => setHovered(item.kind)}
            onPointerLeave={() => setHovered((h) => (h === item.kind ? null : h))}
            onFocus={() => setHovered(item.kind)}
            onBlur={() => setHovered(null)}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                onPlaceItem(item.kind);
              }
            }}
          >
            <span aria-hidden="true">{item.icon}</span>
            {item.countBadge !== undefined && item.countBadge > 0 ? (
              <span className="sr-entity-badge">{item.countBadge}</span>
            ) : (
              item.active && <span className="sr-entity-placed-dot" />
            )}
          </button>
        ))}

        {events.length > 0 && <span className="sr-entity-sep" aria-hidden="true" />}

        {events.map((ev) => (
          <button
            key={ev.kind}
            type="button"
            className="sr-entity-event"
            aria-label={`${ev.name}: ${ev.what}`}
            onClick={() => onTriggerEvent(ev.kind)}
            onPointerEnter={() => setHoveredEvent(ev.kind)}
            onPointerLeave={() => setHoveredEvent((h) => (h === ev.kind ? null : h))}
            onFocus={() => setHoveredEvent(ev.kind)}
            onBlur={() => setHoveredEvent(null)}
          >
            {ev.name}
          </button>
        ))}

        {hoveredEvent && !hovered && (() => {
          const ev = events.find((it) => it.kind === hoveredEvent);
          if (!ev) return null;
          return (
            <div className="sr-entity-tip" role="tooltip">
              <strong>{ev.name}</strong> · {ev.what}
              <span>Happens once · sliders stay as they are</span>
            </div>
          );
        })()}

        {hovered && (() => {
          const item = items.find((it) => it.kind === hovered);
          if (!item) return null;
          return (
            <div className="sr-entity-tip" role="tooltip">
              <strong>{item.name}</strong> · {item.what}
              <span>{item.dragHint ?? (item.mode === "toggle" ? "Click to toggle" : "Click or drag onto map")}</span>
            </div>
          );
        })()}
      </div>

      {ghost && ghost.dragging && (
        <div
          className={`sr-drag-ghost ${ghost.item.styleClass}${ghost.overMap ? " ready" : ""}`}
          style={{ left: ghost.x, top: ghost.y }}
          aria-hidden="true"
        >
          <span>{ghost.item.icon}</span>
        </div>
      )}
    </>
  );
}
