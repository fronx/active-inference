import { useEffect, useRef, useState } from "react";
import type { FieldParams, FieldSnapshot } from "../engine/fieldEngine";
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

/**
 * Top-of-map floating palette for placing external field entities directly onto the canvas.
 * Click any chip to drop/select it, OR drag & drop directly out of the stack onto any map coordinate!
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
}: Props) {
  const [ghost, setGhost] = useState<DragGhost | null>(null);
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
        aria-label="Place field entities onto the map"
      >
        <span className="sr-entity-tb-label">Place</span>

        <button
          type="button"
          className={`sr-entity-chip predator${predActive ? " active" : ""}${selectedEntity?.kind === "predator" ? " selected" : ""}`}
          onPointerDown={(e) => startDrag("predator", e)}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              if (predActive) onSelectEntity({ kind: "predator" });
              else onPlaceEntity("predator");
            }
          }}
          title="Drag onto map or click to place / edit Predator"
        >
          <span className="sr-entity-ico predator" aria-hidden="true">
            ▲
          </span>
          <span>Predator</span>
          {predActive && <span className="sr-entity-dot predator" />}
        </button>

        <button
          type="button"
          className={`sr-entity-chip reality${realActive ? " active" : ""}${selectedEntity?.kind === "reality" ? " selected" : ""}`}
          onPointerDown={(e) => startDrag("reality", e)}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              if (realActive) onSelectEntity({ kind: "reality" });
              else onPlaceEntity("reality");
            }
          }}
          title="Drag onto map or click to place / edit Counter-Reality beacon"
        >
          <span className="sr-entity-ico reality" aria-hidden="true">
            ◎
          </span>
          <span>Reality</span>
          {realActive && <span className="sr-entity-dot reality" />}
        </button>

        <button
          type="button"
          className={`sr-entity-chip influence${infCount > 0 ? " active" : ""}${selectedEntity?.kind === "influence" ? " selected" : ""}`}
          onPointerDown={(e) => startDrag("influence", e)}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              onPlaceEntity("influence");
            }
          }}
          title="Drag onto map or click to drop a stackable External Influence (◆)"
        >
          <span className="sr-entity-ico influence" aria-hidden="true">
            ◆
          </span>
          <span>Influence</span>
          {infCount > 0 && <span className="sr-entity-count">{infCount}</span>}
        </button>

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
