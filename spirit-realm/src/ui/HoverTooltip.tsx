import { useId, type RefObject } from "react";
import type { RealmHoverText, RealmLayerIcon } from "./realmTypes.js";

function LayerShape({
  icon,
  alone,
  gradId,
}: {
  icon: RealmLayerIcon;
  alone: boolean;
  gradId: string;
}) {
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
      return (
        <line
          x1="2"
          y1="12.5"
          x2="14"
          y2="3.5"
          stroke={icon.color}
          strokeWidth={icon.width}
          strokeLinecap="round"
        />
      );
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
      return (
        <path
          d="M1.5 13 Q7 12 14 4"
          fill="none"
          stroke={icon.color}
          strokeWidth="2"
          strokeLinecap="round"
          opacity="0.75"
        />
      );
    case "reach":
      return (
        <circle
          cx="8"
          cy="8"
          r="7"
          fill="none"
          stroke={icon.color}
          strokeWidth="1.1"
          strokeDasharray="2.2 2.2"
        />
      );
    case "dot":
      return <circle cx="8" cy="8" r="3.4" fill={icon.fill} stroke={icon.stroke} strokeWidth="1.1" />;
  }
}

function Glyph({
  icons,
  size,
  alone,
}: {
  icons: readonly RealmLayerIcon[];
  size: number;
  alone: boolean;
}) {
  const base = useId();
  return (
    <svg className="sr-map-tip-glyph" width={size} height={size} viewBox="0 0 16 16" aria-hidden="true">
      {icons.map((icon, i) => (
        <LayerShape key={i} icon={icon} alone={alone} gradId={`${base}-${i}`} />
      ))}
    </svg>
  );
}

export function positionTooltipElement(el: HTMLDivElement, x: number, y: number): void {
  const flipX = x > window.innerWidth - 310;
  const flipY = y > window.innerHeight - 220;
  el.style.left = flipX ? "" : `${x + 16}px`;
  el.style.right = flipX ? `${window.innerWidth - x + 16}px` : "";
  el.style.top = flipY ? "" : `${y + 16}px`;
  el.style.bottom = flipY ? `${window.innerHeight - y + 16}px` : "";
}

export function HoverTooltip({
  hover,
  tipRef,
}: {
  hover: { text: RealmHoverText; x: number; y: number };
  tipRef?: RefObject<HTMLDivElement | null>;
}) {
  const { text, x, y } = hover;
  const flipX = x > window.innerWidth - 310;
  const flipY = y > window.innerHeight - 220;
  const style = {
    left: flipX ? undefined : x + 16,
    right: flipX ? window.innerWidth - x + 16 : undefined,
    top: flipY ? undefined : y + 16,
    bottom: flipY ? window.innerHeight - y + 16 : undefined,
  };
  return (
    <div ref={tipRef} className="sr-map-tip" style={style} role="tooltip">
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
