/**
 * Pure Layer-3 Stage-A Interactive Active Inference Lab (`spirit-realm/src/lab/`).
 *
 * Strictly isolated from legacy `spirit-realm/src/engine/*` modules:
 * imports ONLY `packages/aif-ts/src/` and React.
 */

export {
  DEFAULT_CAMERA,
  MAX_CAMERA_ZOOM,
  MIN_CAMERA_ZOOM,
  WEBGL2_AUTO_THRESHOLD,
  clampZoom,
  hitTestAgentSoA,
  logSliderToValue,
  resolveRenderBackend,
  screenToWorld,
  selectEdgeLod,
  valueToLogSlider,
  visibleWorldBounds,
  worldScalePx,
  worldToScreen,
  type Camera2D,
  type EdgeLodLevel,
  type RenderBackendMode,
  type RenderBackendPreference,
  type WorldBounds,
} from "./camera.js";

export {
  PROVENANCE_STYLES,
  beliefVecToCss,
  beliefVecToRgb,
  hslToRgb,
  type ProvenanceStyle,
  type RgbTuple,
} from "./colorMap.js";

export { Canvas2DRenderer, type CanvasRenderOptions } from "./Canvas2DRenderer.js";
export {
  MAX_WEBGL2_INSTANCES,
  WEBGL2_SHADER_SOURCES,
  WebGL2Renderer,
  type WebGL2FrameStats,
} from "./WebGL2Renderer.js";

export {
  WorldCanvas,
  type WorldCanvasHandle,
  type WorldCanvasProps,
} from "./WorldCanvas.js";

export {
  SchemaSidebar,
  type LabTransportChoice,
  type SchemaSidebarProps,
} from "./SchemaSidebar.js";

export { ProvenanceInspector, type ProvenanceInspectorProps } from "./ProvenanceInspector.js";

export {
  DEFAULT_IN_BROWSER_PARAMS,
  IN_BROWSER_MODEL_SPEC,
  IN_BROWSER_PARAMETER_SCHEMA,
  IN_BROWSER_PRESETS,
  InBrowserSession,
  type InBrowserLabParams,
  type InBrowserSessionOptions,
} from "./InBrowserSession.js";

export {
  WebSocketPythonSession,
  type WebSocketFactory,
  type WebSocketLike,
  type WebSocketPythonSessionOptions,
  type WsConnectionStatus,
} from "./WebSocketPythonSession.js";

export { LabShell, type LabShellProps } from "./LabShell.js";
