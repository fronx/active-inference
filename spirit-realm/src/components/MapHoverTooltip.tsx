import { useId } from "react";
import type { FieldSnapshot } from "../engine/fieldEngine";
import { describeHover, type HoverTarget, type LayerIcon } from "./mapHover";

/** Draw one visual layer inside a 16×16 box (rings sit around a neutral core when shown alone) */
function LayerShape({ icon, alone, gradId }: { icon: LayerIcon; alone: boolean; gradId: string }) {
  const core = alone ? <circle cx="8" cy="8" r="3.2" fill="#475569" /> : null;
  switch (icon.type) {
    case "fill":
      return <circle cx="8" cy="8" r="4.6" fill={icon.color} />;
    case "outline":
      return (
        <>
          {alone && <circle cx="8" cy="8" r="4.6" fill="#1e293b" />}
          <circle cx="8" cy="8" r="4.6" fill="none" stroke={icon.color} strokeWidth={icon.width} />
        </>
      );
    case "ring":
      return (
        <>
          {core}
          <circle
            cx="8"
            cy="8"
            r="7"
            fill="none"
            stroke={icon.color}
            strokeWidth={icon.width ?? 1.5}
            strokeDasharray={icon.dash}
          />
        </>
      );
    case "line":
      return <line x1="2" y1="12.5" x2="14" y2="3.5" stroke={icon.color} strokeWidth={icon.width} strokeLinecap="round" />;
    case "curve":
      return (
        <>
          <defs>
            <linearGradient id={gradId} x1="0" y1="0" x2="1" y2="1">
              <stop offset="0" stopColor={icon.from} />
              <stop offset="1" stopColor={icon.to} />
            </linearGradient>
          </defs>
          <path
            d="M3 2.5 Q2.5 12 13.5 13.5"
            fill="none"
            stroke={`url(#${gradId})`}
            strokeWidth={icon.width}
            strokeLinecap="round"
          />
        </>
      );
    case "trail":
      return <path d="M1.5 13 Q7 12 14 4" fill="none" stroke={icon.color} strokeWidth="2" strokeLinecap="round" opacity="0.75" />;
    case "cross":
      return <path d="M4 4 L12 12 M12 4 L4 12" stroke="#f43f5e" strokeWidth="1.8" strokeLinecap="round" />;
    case "arrowhead":
      return <path d="M2.5 8 L13.5 3.5 L10 8 L13.5 12.5 Z" fill={icon.fill} stroke={icon.stroke} strokeWidth="1.2" strokeLinejoin="round" />;
    case "diamond":
      return <path d="M8 2.5 L13.5 8 L8 13.5 L2.5 8 Z" fill={icon.fill} stroke="#f8fafc" strokeWidth="1.3" />;
    case "reach":
      return <circle cx="8" cy="8" r="7" fill="none" stroke={icon.color} strokeWidth="1.1" strokeDasharray="2.2 2.2" />;
    case "dot":
      return <circle cx="8" cy="8" r="3.4" fill={icon.fill} stroke={icon.stroke} strokeWidth="1.1" />;
  }
}

function Glyph({ icons, size, alone }: { icons: LayerIcon[]; size: number; alone: boolean }) {
  const base = useId();
  return (
    <svg className="sr-map-tip-glyph" width={size} height={size} viewBox="0 0 16 16" aria-hidden="true">
      {icons.map((icon, i) => (
        <LayerShape key={i} icon={icon} alone={alone} gradId={`${base}-${i}`} />
      ))}
    </svg>
  );
}

/**
 * Decomposition tooltip that follows the pointer over agents, links and map objects:
 * the thing as drawn on the map, then each visual layer on its own with its meaning.
 */
export function MapHoverTooltip({
  hover,
  snapshot,
  showErrors,
}: {
  hover: { t: HoverTarget; x: number; y: number };
  snapshot: FieldSnapshot;
  showErrors: boolean;
}) {
  const text = describeHover(hover.t, snapshot, showErrors);
  if (!text) return null;
  // Keep it on screen: flip to the left / above near the right and bottom edges
  const flipX = hover.x > window.innerWidth - 310;
  const flipY = hover.y > window.innerHeight - 220;
  const style = {
    left: flipX ? undefined : hover.x + 16,
    right: flipX ? window.innerWidth - hover.x + 16 : undefined,
    top: flipY ? undefined : hover.y + 16,
    bottom: flipY ? window.innerHeight - hover.y + 16 : undefined,
  };
  return (
    <div className="sr-map-tip" style={style} role="tooltip">
      <div className="sr-map-tip-head">
        {text.composite.length > 0 && <Glyph icons={text.composite} size={26} alone={false} />}
        <div>
          <strong>{text.title}</strong>
          {text.sub && <span className="sr-map-tip-sub">{text.sub}</span>}
        </div>
      </div>
      {text.layers.length > 0 && (
        <ul>
          {text.layers.map((l) => (
            <li key={l.name}>
              <Glyph icons={[l.icon]} size={16} alone />
              <span>
                <b>{l.name}</b> {l.text}
              </span>
            </li>
          ))}
        </ul>
      )}
      {text.hint && <span className="sr-map-tip-hint">{text.hint}</span>}
    </div>
  );
}
