import type { ReactNode } from "react";
import { AIF_ROLES, type AifRole, type MathSymbolInfo } from "./mathRoles";

/** Italic serif mathematical variable with optional subscript / superscript */
export function MVar({
  v,
  sub,
  sup,
  vec = false,
  roman = false,
}: {
  v: string;
  sub?: ReactNode;
  sup?: ReactNode;
  vec?: boolean;
  roman?: boolean;
}) {
  return (
    <span className={`sr-m-var${vec ? " vec" : ""}${roman ? " roman" : ""}`}>
      {v}
      {sub !== undefined && <sub className="sr-m-sub">{sub}</sub>}
      {sup !== undefined && <sup className="sr-m-sup">{sup}</sup>}
    </span>
  );
}

/** True vertical stacked fraction (e.g., ∂F/∂b or σᵢ²/σⱼ²) */
export function MFrac({
  num,
  den,
  compact = false,
}: {
  num: ReactNode;
  den: ReactNode;
  compact?: boolean;
}) {
  return (
    <span className={`sr-m-frac${compact ? " compact" : ""}`}>
      <span className="sr-m-num">{num}</span>
      <span className="sr-m-bar" aria-hidden="true" />
      <span className="sr-m-den">{den}</span>
    </span>
  );
}

/** Euclidean norm wrapper ‖...‖² */
export function MNorm({
  children,
  sq = true,
}: {
  children: ReactNode;
  sq?: boolean;
}) {
  return (
    <span className="sr-m-norm">
      <span className="sr-m-delim">‖</span>
      {children}
      <span className="sr-m-delim">‖</span>
      {sq && <sup className="sr-m-sup">2</sup>}
    </span>
  );
}

/** Mathematical operator with clean horizontal breathing room */
export function MOp({ children }: { children: ReactNode }) {
  return <span className="sr-m-op">{children}</span>;
}

/** 3Blue1Brown-style annotated underbrace grouping one conceptual chunk of an equation */
export function MBrace({
  label,
  role,
  dim = false,
  lit = false,
  children,
  onHover,
  onClick,
}: {
  label: string;
  role: AifRole;
  dim?: boolean;
  lit?: boolean;
  children: ReactNode;
  onHover?: (role: AifRole | null) => void;
  onClick?: (role: AifRole) => void;
}) {
  const meta = AIF_ROLES[role];
  return (
    <span
      className={`sr-m-brace${dim ? " dim" : ""}${lit ? " lit" : ""}`}
      style={{
        ["--brace-color" as string]: meta.color,
        ["--brace-tint" as string]: meta.tint,
      }}
      onMouseEnter={() => onHover?.(role)}
      onMouseLeave={() => onHover?.(null)}
      onClick={() => onClick?.(role)}
      role={onClick ? "button" : undefined}
      tabIndex={onClick ? 0 : undefined}
      onKeyDown={
        onClick
          ? (e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                onClick(role);
              }
            }
          : undefined
      }
    >
      <span className="sr-m-brace-expr">{children}</span>
      <span className="sr-m-brace-bracket" aria-hidden="true" />
      <span className="sr-m-brace-label">{label}</span>
    </span>
  );
}

/** Interactive color-coded symbol button inside any typeset equation */
export function MTerm({
  info,
  showNumbers = false,
  activeRole = null,
  activeSymId = null,
  onInspect,
  children,
}: {
  info: MathSymbolInfo;
  showNumbers?: boolean;
  activeRole?: AifRole | null;
  activeSymId?: string | null;
  onInspect?: (info: MathSymbolInfo | null, pin?: boolean) => void;
  children: ReactNode;
}) {
  const meta = AIF_ROLES[info.role];
  const isLit = activeSymId === info.id || (activeRole !== null && activeRole === info.role);

  return (
    <button
      type="button"
      className={`sr-m-term${isLit ? " lit" : ""}`}
      style={{
        color: meta.color,
        borderBottomColor: isLit ? meta.color : `${meta.color}66`,
        background: isLit ? meta.tint : "transparent",
      }}
      onMouseEnter={() => onInspect?.(info, false)}
      onMouseLeave={() => onInspect?.(null, false)}
      onClick={(e) => {
        e.stopPropagation();
        onInspect?.(info, true);
      }}
      title={`${info.name}${info.val ? ` (${info.val})` : ""}`}
    >
      {showNumbers && info.val !== undefined ? (
        <span className="sr-m-numval">{info.val}</span>
      ) : (
        children
      )}
    </button>
  );
}
