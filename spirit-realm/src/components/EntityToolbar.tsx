import { useEffect, useRef, useState } from "react";
import type { FieldEventKind, FieldParams, FieldSnapshot } from "../engine/fieldEngine";
import type { FieldEntitySelection } from "./SelectionDock";

export type PlaceableEntityKind = "predator" | "reality" | "influence";

interface Props {
  params: FieldParams;
  snapshot: FieldSnapshot;
  selectedEntity: FieldEntitySelection | null;
  centerOffsetPx: number;
  screenToWorld: (clientX: number, clientY: number) => [number, number] | null;
  onPlaceEntity: (kind: PlaceableEntityKind, wx?: number, wy?: number) => void;
  onSelectEntity: (entity: FieldEntitySelection | null) => void;
  onHealAll: () => void;
  onTriggerEvent: (kind: FieldEventKind) => void;
}

interface DragGhost {
  kind: PlaceableEntityKind;
  startX: number;
  startY: number;
  x: number;
  y: number;
  dragging: boolean;
  overMap: boolean;
}

const ENTITY_ITEMS: Array<{ kind: PlaceableEntityKind; icon: string; name: string; what: string }> = [
  {
    kind: "predator",
    icon: "▲",
    name: "Predator",
    what: "A self-assured outsider that recruits unsure agents",
  },
  {
    kind: "reality",
    icon: "◎",
    name: "Reality",
    what: "Outside evidence that contradicts the group",
  },
  {
    kind: "influence",
    icon: "◆",
    name: "Influence",
    what: "An idea broadcast over an area",
  },
];

/** One-off events: they happen once and leave the sliders untouched */
const EVENT_ITEMS: Array<{ kind: FieldEventKind; name: string; what: string }> = [
  { kind: "prophet", name: "Prophet", what: "A challenger with the opposite view confronts the current leader" },
  { kind: "wedge", name: "Shock", what: "Jolts beliefs apart: into two camps under black-and-white thinking, otherwise in three directions" },
  { kind: "expose_apex", name: "Expose apex", what: "Shakes the leader's certainty and confronts it with outside evidence" },
];

/**
 * Top-of-map icon bar. One flat surface, no outlines inside it; hovering an icon names it in a tooltip.
 * Click to drop (or edit, if already placed), or drag straight onto the map.
 */
export function EntityToolbar({
  params,
  snapshot,
  selectedEntity,
  centerOffsetPx,
  screenToWorld,
  onPlaceEntity,
  onSelectEntity,
  onHealAll,
  onTriggerEvent,
}: Props) {
  const [ghost, setGhost] = useState<DragGhost | null>(null);
  const [hovered, setHovered] = useState<PlaceableEntityKind | null>(null);
  const [hoveredEvent, setHoveredEvent] = useState<FieldEventKind | null>(null);
  const ghostRef = useRef<DragGhost | null>(null);
  const propsRef = useRef({
    screenToWorld,
    onPlaceEntity,
    onSelectEntity,
    predActive: params.beaconActive && params.beaconMode === "predator",
    realActive: params.beaconActive && params.beaconMode === "reality",
  });

  useEffect(() => {
    propsRef.current = {
      screenToWorld,
      onPlaceEntity,
      onSelectEntity,
      predActive: params.beaconActive && params.beaconMode === "predator",
      realActive: params.beaconActive && params.beaconMode === "reality",
    };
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

      const {
        screenToWorld: toWorldFn,
        onPlaceEntity: placeFn,
        onSelectEntity: selectFn,
        predActive,
        realActive,
      } = propsRef.current;

      if (cur.dragging) {
        const pt = toWorldFn(e.clientX, e.clientY);
        if (pt) {
          placeFn(cur.kind, pt[0], pt[1]);
        }
        return;
      }

      // Quick click (no drag): if Predator/Reality is already active, focus it in the Detail Dock;
      // otherwise place a fresh one cleanly! Influences always add a fresh stackable diamond.
      if (cur.kind === "predator") {
        if (predActive) selectFn({ kind: "predator" });
        else placeFn("predator");
      } else if (cur.kind === "reality") {
        if (realActive) selectFn({ kind: "reality" });
        else placeFn("reality");
      } else {
        placeFn("influence");
      }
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

  const startDrag = (kind: PlaceableEntityKind, e: React.PointerEvent<HTMLButtonElement>) => {
    if (e.button !== 0) return;
    e.preventDefault();
    const initial: DragGhost = {
      kind,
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

  const predActive = params.beaconActive && params.beaconMode === "predator";
  const realActive = params.beaconActive && params.beaconMode === "reality";
  const infCount = snapshot.influences.length;
  const aliveCount = snapshot.metrics.aliveCount;

  return (
    <>
      <div
        className="sr-entity-toolbar"
        style={{ left: `calc(50% + ${centerOffsetPx}px)` }}
        role="toolbar"
        aria-label="Add to map"
      >
        {ENTITY_ITEMS.map((item) => {
          const placed =
            item.kind === "predator" ? predActive : item.kind === "reality" ? realActive : infCount > 0;
          return (
            <button
              key={item.kind}
              type="button"
              aria-label={`${item.name}: ${item.what}`}
              className={`sr-entity-icon ${item.kind}${placed ? " placed" : ""}${selectedEntity?.kind === item.kind ? " selected" : ""}`}
              onPointerDown={(e) => startDrag(item.kind, e)}
              onPointerEnter={() => setHovered(item.kind)}
              onPointerLeave={() => setHovered((h) => (h === item.kind ? null : h))}
              onFocus={() => setHovered(item.kind)}
              onBlur={() => setHovered(null)}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  if (placed && item.kind !== "influence") onSelectEntity({ kind: item.kind });
                  else onPlaceEntity(item.kind);
                }
              }}
            >
              <span aria-hidden="true">{item.icon}</span>
              {item.kind === "influence" && infCount > 0 ? (
                <span className="sr-entity-badge">{infCount}</span>
              ) : (
                placed && <span className="sr-entity-placed-dot" />
              )}
            </button>
          );
        })}

        <span className="sr-entity-sep" aria-hidden="true" />

        {EVENT_ITEMS.map((ev) => (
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

        {aliveCount < 24 && (
          <button
            type="button"
            className="sr-entity-heal"
            onClick={onHealAll}
            title="Restore all knocked-out agents"
          >
            Heal ({aliveCount}/24)
          </button>
        )}

        {hoveredEvent && !hovered && (() => {
          const ev = EVENT_ITEMS.find((it) => it.kind === hoveredEvent);
          if (!ev) return null;
          return (
            <div className="sr-entity-tip" role="tooltip">
              <strong>{ev.name}</strong> · {ev.what}
              <span>Happens once · sliders stay as they are</span>
            </div>
          );
        })()}

        {hovered && !ghost?.dragging && (() => {
          const item = ENTITY_ITEMS.find((it) => it.kind === hovered)!;
          const placed =
            hovered === "predator" ? predActive : hovered === "reality" ? realActive : false;
          const hint =
            hovered === "influence"
              ? infCount > 0
                ? `${infCount} on the map · click to add another`
                : "Click or drag onto the map"
              : placed
                ? "On the map · click to edit"
                : "Click or drag onto the map";
          return (
            <div className="sr-entity-tip" role="tooltip">
              <strong>{item.name}</strong> · {item.what}
              <span>{hint}</span>
            </div>
          );
        })()}
      </div>

      {ghost && ghost.dragging && (
        <div
          className={`sr-drag-ghost ${ghost.kind}${ghost.overMap ? " over-map" : ""}`}
          style={{ left: ghost.x, top: ghost.y }}
          aria-hidden="true"
        >
          <span className="sr-drag-ghost-ring" />
          <span className="sr-drag-ghost-core">
            {ghost.kind === "predator" ? "▲" : ghost.kind === "reality" ? "◎" : "◆"}
          </span>
          <span className="sr-drag-ghost-tag">
            {ghost.overMap
              ? ghost.kind === "predator"
                ? "Drop Predator"
                : ghost.kind === "reality"
                  ? "Drop Reality"
                  : "Drop ◆ Influence"
              : "Move over map"}
          </span>
        </div>
      )}
    </>
  );
}
