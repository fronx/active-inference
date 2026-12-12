/**
 * Real WebGL2 Instanced Renderer for high-scale Active Inference populations (`N <= 100,000`).
 *
 * Strictly Layer 3 — reads ONLY `WorldFrameSoA` `Float32Array` channels (+ camera/selection/breakdown):
 * - Pass 1 (Grid Field): `RGBA32F` fullscreen quad shader for `SpatialGridField` (`zx, zy, lambda, alpha`)
 *   with smooth manual bilinear interpolation (core WebGL2, zero extensions required) + arena ring.
 * - Pass 2 (3-Level Spatial LOD Edges):
 *   - Level 0 (`macro`): `32x32` binned trust-density heatmap quad (avoids unreadable 160k hairball).
 *   - Level 1 (`medium`): Frustum-culled top-K strongest trust edges in 1 `gl.LINES` call.
 *   - Level 2 (`inspect`): Selected agent's outgoing (cyan) & incoming (amber) edges + per-term
 *     `-\nabla_x F_k` force vectors colored by `ProvenanceTier`.
 *   - Automatically suppressed when `commCutActive === true`.
 * - Pass 3 (Agents): **1 single `gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count)` call**
 *   directly uploading `WorldFrameSoA`'s 10 `Float32Array` attribute channels into per-instance VBOs
 *   (zero CPU interleaving copies) and shading crisp SDF discs, perceptual belief hues, certainty rings,
 *   enacted speech mask halos, empowerment glows, and selection reticles in GLSL ES 3.00.
 */

import type {
  UiTermBreakdown,
  WorldFrameSoA,
} from "../../../packages/aif-ts/src/runtime/protocol.js";
import {
  type EdgeLodLevel,
  selectEdgeLod,
  visibleWorldBounds,
  worldScalePx,
} from "./camera.js";
import type { CanvasRenderOptions } from "./Canvas2DRenderer.js";

export const MAX_WEBGL2_INSTANCES = 100_000;
const MAX_LINE_SEGMENTS = 6_144;
const MACRO_DENSITY_RES = 32;

// ---------------------------------------------------------------------------
// GLSL ES 3.00 Shaders
// ---------------------------------------------------------------------------

const GLSL_BELIEF_COLOR_FN = /* glsl */ `
vec3 hsl2rgb(float h, float s, float l) {
  float hue = mod(mod(h, 360.0) + 360.0, 360.0);
  float c = (1.0 - abs(2.0 * l - 1.0)) * s;
  float x = c * (1.0 - abs(mod(hue / 60.0, 2.0) - 1.0));
  float m = l - 0.5 * c;
  vec3 rgb;
  if (hue < 60.0)       rgb = vec3(c, x, 0.0);
  else if (hue < 120.0) rgb = vec3(x, c, 0.0);
  else if (hue < 180.0) rgb = vec3(0.0, c, x);
  else if (hue < 240.0) rgb = vec3(0.0, x, c);
  else if (hue < 300.0) rgb = vec3(x, 0.0, c);
  else                  rgb = vec3(c, 0.0, x);
  return rgb + vec3(m);
}

vec3 beliefColor(vec2 b) {
  float mag = length(b);
  float t = clamp(mag / 0.9, 0.0, 1.0);
  float angleDeg = degrees(atan(b.y, b.x));
  float hue = mod(angleDeg + 195.0 + 360.0, 360.0);
  float sat = 0.12 + 0.78 * t;
  float lig = 0.44 + 0.18 * t;
  return hsl2rgb(hue, sat, lig);
}
`;

// Pass 1: Fullscreen SpatialGridField + Arena Ring + Macro Trust-Density Overlay
const GRID_VERT_SRC = /* glsl */ `#version 300 es
precision highp float;

const vec2 QUAD[4] = vec2[4](
  vec2(-1.0, -1.0),
  vec2( 1.0, -1.0),
  vec2(-1.0,  1.0),
  vec2( 1.0,  1.0)
);

out vec2 v_ndc;

void main() {
  vec2 p = QUAD[gl_VertexID];
  v_ndc = p;
  gl_Position = vec4(p, 0.0, 1.0);
}
`;

const GRID_FRAG_SRC = /* glsl */ `#version 300 es
precision highp float;

in vec2 v_ndc;
out vec4 fragColor;

uniform vec2 u_viewport;
uniform vec2 u_camCenter;
uniform float u_worldScale;
uniform float u_arenaRadius;
uniform float u_gridHalfExtent;
uniform int u_hasGrid;
uniform int u_gridN;
uniform sampler2D u_gridTex;
uniform int u_hasMacroDensity;
uniform sampler2D u_macroTex;

${GLSL_BELIEF_COLOR_FN}

vec4 sampleBilinearGrid(sampler2D tex, vec2 uv, int dim) {
  float fdim = float(dim);
  vec2 pos = uv * fdim - 0.5;
  vec2 f = fract(pos);
  ivec2 i0 = clamp(ivec2(floor(pos)), ivec2(0), ivec2(dim - 1));
  ivec2 i1 = clamp(i0 + ivec2(1), ivec2(0), ivec2(dim - 1));
  vec4 c00 = texelFetch(tex, i0, 0);
  vec4 c10 = texelFetch(tex, ivec2(i1.x, i0.y), 0);
  vec4 c01 = texelFetch(tex, ivec2(i0.x, i1.y), 0);
  vec4 c11 = texelFetch(tex, i1, 0);
  return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

void main() {
  vec2 screenOffsetPx = v_ndc * (0.5 * u_viewport);
  vec2 worldPos = u_camCenter + screenOffsetPx / max(u_worldScale, 1e-4);

  vec3 col = vec3(0.027, 0.043, 0.078); // #070b14

  if (u_hasGrid == 1 && u_gridN >= 2) {
    vec2 uv = (worldPos + vec2(u_gridHalfExtent)) / (2.0 * u_gridHalfExtent);
    if (uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0) {
      vec4 cell = sampleBilinearGrid(u_gridTex, uv, u_gridN);
      vec2 z = cell.xy;
      float lam = cell.z;
      float alpha = clamp(cell.w, 0.0, 1.0);
      float zMag = length(z);
      vec3 fieldCol = beliefColor(z);
      float tint = clamp(0.05 + zMag * 0.18 + alpha * 0.26, 0.0, 0.45);
      col = mix(col, fieldCol, tint);

      // Darken high-stubbornness terrain regions subtly
      float stub = clamp((lam - 0.7) / 2.2, 0.0, 1.0);
      col = mix(col, vec3(0.015, 0.025, 0.055), stub * 0.34);
    }
  }

  // Level-0 Macro LOD trust-density heatmap overlay
  if (u_hasMacroDensity == 1) {
    float macroHalf = max(u_arenaRadius * 1.15, 1.0);
    vec2 muv = (worldPos + vec2(macroHalf)) / (2.0 * macroHalf);
    if (muv.x >= 0.0 && muv.x <= 1.0 && muv.y >= 0.0 && muv.y <= 1.0) {
      vec4 m = sampleBilinearGrid(u_macroTex, muv, ${MACRO_DENSITY_RES});
      float density = clamp(m.r, 0.0, 1.0);
      vec3 heatCol = mix(vec3(0.14, 0.56, 0.85), vec3(0.32, 0.92, 0.78), density);
      col = mix(col, heatCol, density * 0.32);
    }
  }

  // Crisp antialiased arena boundary ring
  float rDist = abs(length(worldPos) - u_arenaRadius) * u_worldScale;
  float ringAlpha = 1.0 - smoothstep(0.5, 1.8, rDist);
  col = mix(col, vec3(0.58, 0.64, 0.72), ringAlpha * 0.28);

  fragColor = vec4(col, 1.0);
}
`;

// Pass 2: Dynamic Line Overlay Shader (Medium/Inspect Edges + Per-Term Force Vectors)
const LINE_VERT_SRC = /* glsl */ `#version 300 es
precision highp float;

layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec4 a_color;

uniform vec2 u_viewport;
uniform vec2 u_camCenter;
uniform float u_worldScale;

out vec4 v_color;

void main() {
  vec2 px = (a_pos - u_camCenter) * u_worldScale;
  vec2 ndc = (px * 2.0) / max(u_viewport, vec2(1.0));
  gl_Position = vec4(ndc, 0.0, 1.0);
  v_color = a_color;
}
`;

const LINE_FRAG_SRC = /* glsl */ `#version 300 es
precision highp float;

in vec4 v_color;
out vec4 fragColor;

void main() {
  fragColor = v_color;
}
`;

// Pass 3: Single-Call Instanced Agent SDF Shader (up to 100k agents)
const AGENT_VERT_SRC = /* glsl */ `#version 300 es
precision highp float;

layout(location = 0)  in vec2  a_quad;
layout(location = 1)  in float a_x;
layout(location = 2)  in float a_y;
layout(location = 3)  in float a_bx;
layout(location = 4)  in float a_by;
layout(location = 5)  in float a_sx;
layout(location = 6)  in float a_sy;
layout(location = 7)  in float a_sigma2;
layout(location = 8)  in float a_emp;
layout(location = 9)  in float a_maskGap;
layout(location = 10) in float a_gate;

uniform vec2 u_viewport;
uniform vec2 u_camCenter;
uniform float u_worldScale;
uniform float u_baseRadiusPx;
uniform int u_selectedId;

out vec2 v_local;
out vec2 v_belief;
out vec2 v_speech;
out float v_sigma2;
out float v_emp;
out float v_maskGap;
out float v_gate;
out float v_selected;
out float v_radiusPx;

void main() {
  float isSel = (gl_InstanceID == u_selectedId) ? 1.0 : 0.0;
  float emp = clamp(a_emp, 0.0, 1.0);
  float corePx = u_baseRadiusPx * (0.9 + 0.32 * emp);
  // Expand quad envelope to accommodate empowerment glow, mask halo, and selection reticle
  float quadHalfPx = corePx * 2.1 + (isSel > 0.5 ? 7.0 : 2.5);

  vec2 centerPx = (vec2(a_x, a_y) - u_camCenter) * u_worldScale;
  vec2 posPx = centerPx + a_quad * quadHalfPx;
  vec2 ndc = (posPx * 2.0) / max(u_viewport, vec2(1.0));

  gl_Position = vec4(ndc, 0.0, 1.0);
  v_local = a_quad * (quadHalfPx / max(corePx, 1.0));
  v_belief = vec2(a_bx, a_by);
  v_speech = vec2(a_sx, a_sy);
  v_sigma2 = max(a_sigma2, 0.0);
  v_emp = emp;
  v_maskGap = max(a_maskGap, 0.0);
  v_gate = clamp(a_gate, 0.0, 1.0);
  v_selected = isSel;
  v_radiusPx = corePx;
}
`;

const AGENT_FRAG_SRC = /* glsl */ `#version 300 es
precision highp float;

in vec2 v_local;
in vec2 v_belief;
in vec2 v_speech;
in float v_sigma2;
in float v_emp;
in float v_maskGap;
in float v_gate;
in float v_selected;
in float v_radiusPx;

out vec4 fragColor;

${GLSL_BELIEF_COLOR_FN}

void main() {
  float d = length(v_local);
  float aa = 1.35 / max(v_radiusPx, 1.5);

  vec3 bCol = beliefColor(v_belief);
  vec3 sCol = beliefColor(v_speech);

  vec3 outRgb = vec3(0.0);
  float outAlpha = 0.0;

  // 1. Empowerment soft outer aura
  if (v_emp > 0.05) {
    float aura = (1.0 - smoothstep(0.95, 2.0, d)) * (0.14 + 0.24 * v_emp);
    outRgb = bCol;
    outAlpha = aura;
  }

  // 2. Mask halo (enacted speech s_i ring outside core disc when maskGap > 0.05)
  if (v_maskGap > 0.05) {
    float haloCenter = 1.36;
    float haloHalfW = 0.18 + min(0.18, v_maskGap * 0.16);
    float halo = 1.0 - smoothstep(haloHalfW - aa, haloHalfW + aa, abs(d - haloCenter));
    float haloA = halo * clamp(0.32 + v_maskGap * 0.85, 0.0, 0.96);
    outRgb = mix(outRgb, sCol, haloA);
    outAlpha = max(outAlpha, haloA);
  }

  // 3. Core belief SDF disc
  float disc = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, d);
  if (disc > 0.001) {
    // Subtle inner sensory-gate luminance pip
    float gatePip = (1.0 - smoothstep(0.22, 0.34, d)) * (0.18 + 0.42 * v_gate);
    vec3 coreCol = mix(bCol, vec3(0.97, 0.98, 1.0), gatePip);

    // Certainty ring around disc rim: 1 / (1 + 3.2 * sigma2)
    float certainty = 1.0 / (1.0 + v_sigma2 * 3.2);
    float rim = 1.0 - smoothstep(0.08, 0.18 + aa, abs(d - 0.92));
    coreCol = mix(coreCol, vec3(0.95, 0.98, 1.0), rim * (0.24 + 0.72 * certainty));

    outRgb = mix(outRgb, coreCol, disc);
    outAlpha = max(outAlpha, disc * 0.97);
  }

  // 4. Crisp white selection reticle
  if (v_selected > 0.5) {
    float selR = 1.72;
    float selRing = 1.0 - smoothstep(0.07, 0.15 + aa, abs(d - selR));
    outRgb = mix(outRgb, vec3(1.0), selRing);
    outAlpha = max(outAlpha, selRing);
  }

  if (outAlpha < 0.01) discard;
  fragColor = vec4(outRgb, outAlpha);
}
`;

// ---------------------------------------------------------------------------
// Shader & Texture Helpers
// ---------------------------------------------------------------------------

function compileShader(gl: WebGL2RenderingContext, type: number, source: string): WebGLShader {
  const shader = gl.createShader(type);
  if (!shader) {
    throw new Error("WebGL2Renderer: failed to create shader.");
  }
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(shader) ?? "unknown compile error";
    gl.deleteShader(shader);
    throw new Error(`WebGL2Renderer shader compile failed: ${info}`);
  }
  return shader;
}

function linkProgram(gl: WebGL2RenderingContext, vertSrc: string, fragSrc: string): WebGLProgram {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vertSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fragSrc);
  const prog = gl.createProgram();
  if (!prog) {
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    throw new Error("WebGL2Renderer: failed to create program.");
  }
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(prog) ?? "unknown link error";
    gl.deleteProgram(prog);
    throw new Error(`WebGL2Renderer program link failed: ${info}`);
  }
  return prog;
}

function tierColorRgba(tier: string): readonly [number, number, number, number] {
  switch (tier) {
    case "T0_PURE_AIF":
      return [0.20, 0.83, 0.60, 0.95];
    case "T1_WORLD_PHYSICS":
      return [0.22, 0.74, 0.97, 0.95];
    case "T2_REGIME_PRIOR":
      return [0.65, 0.55, 0.98, 0.95];
    default:
      return [0.97, 0.44, 0.44, 0.95];
  }
}

/** Exported shader sources for deterministic static/unit inspection without a GPU context. */
export const WEBGL2_SHADER_SOURCES = {
  gridVert: GRID_VERT_SRC,
  gridFrag: GRID_FRAG_SRC,
  lineVert: LINE_VERT_SRC,
  lineFrag: LINE_FRAG_SRC,
  agentVert: AGENT_VERT_SRC,
  agentFrag: AGENT_FRAG_SRC,
} as const;

export interface WebGL2FrameStats {
  readonly drawCalls: number;
  readonly instancesDrawn: number;
  readonly edgesDrawn: number;
  readonly edgeLod: EdgeLodLevel;
}

/**
 * Production WebGL2 Instanced Renderer for `WorldFrameSoA`.
 */
export class WebGL2Renderer {
  private readonly canvas: HTMLCanvasElement;
  private readonly gl: WebGL2RenderingContext;

  // Programs
  private readonly gridProg: WebGLProgram;
  private readonly lineProg: WebGLProgram;
  private readonly agentProg: WebGLProgram;

  // Grid uniforms & textures
  private readonly gridVao: WebGLVertexArrayObject;
  private readonly gridTex: WebGLTexture;
  private readonly macroTex: WebGLTexture;
  private gridTexDim = 0;
  private gridPackBuf = new Float32Array(0);
  private readonly macroPackBuf = new Float32Array(MACRO_DENSITY_RES * MACRO_DENSITY_RES * 4);

  // Line overlay buffers (6 floats per vertex: x, y, r, g, b, a)
  private readonly lineVao: WebGLVertexArrayObject;
  private readonly lineVbo: WebGLBuffer;
  private readonly lineData = new Float32Array(MAX_LINE_SEGMENTS * 2 * 6);

  // Instanced agent VAO & 10 zero-copy SoA Float32 VBOs
  private readonly agentVao: WebGLVertexArrayObject;
  private readonly quadVbo: WebGLBuffer;
  private readonly soaVbos: readonly WebGLBuffer[];
  private instanceCapacity = 0;

  // Uniform locations
  private readonly uGridViewport: WebGLUniformLocation | null;
  private readonly uGridCamCenter: WebGLUniformLocation | null;
  private readonly uGridWorldScale: WebGLUniformLocation | null;
  private readonly uGridArenaRadius: WebGLUniformLocation | null;
  private readonly uGridHalfExtent: WebGLUniformLocation | null;
  private readonly uGridHasGrid: WebGLUniformLocation | null;
  private readonly uGridN: WebGLUniformLocation | null;
  private readonly uGridTex: WebGLUniformLocation | null;
  private readonly uGridHasMacro: WebGLUniformLocation | null;
  private readonly uGridMacroTex: WebGLUniformLocation | null;

  private readonly uLineViewport: WebGLUniformLocation | null;
  private readonly uLineCamCenter: WebGLUniformLocation | null;
  private readonly uLineWorldScale: WebGLUniformLocation | null;

  private readonly uAgentViewport: WebGLUniformLocation | null;
  private readonly uAgentCamCenter: WebGLUniformLocation | null;
  private readonly uAgentWorldScale: WebGLUniformLocation | null;
  private readonly uAgentBaseRadius: WebGLUniformLocation | null;
  private readonly uAgentSelectedId: WebGLUniformLocation | null;

  private disposed = false;

  /** Check whether WebGL2 can be acquired on a canvas. */
  static isSupported(canvas?: HTMLCanvasElement): boolean {
    if (typeof document === "undefined" && !canvas) return false;
    const target = canvas ?? document.createElement("canvas");
    try {
      return target.getContext("webgl2") !== null;
    } catch {
      return false;
    }
  }

  constructor(canvas: HTMLCanvasElement, existingContext?: WebGL2RenderingContext | null) {
    this.canvas = canvas;
    const gl =
      existingContext ??
      canvas.getContext("webgl2", {
        alpha: false,
        antialias: true,
        depth: false,
        powerPreference: "high-performance",
        preserveDrawingBuffer: false,
      });

    if (!gl) {
      throw new Error("WebGL2Renderer: WebGL2 context unavailable.");
    }
    this.gl = gl;

    // Compile all 3 passes
    this.gridProg = linkProgram(gl, GRID_VERT_SRC, GRID_FRAG_SRC);
    this.lineProg = linkProgram(gl, LINE_VERT_SRC, LINE_FRAG_SRC);
    this.agentProg = linkProgram(gl, AGENT_VERT_SRC, AGENT_FRAG_SRC);

    // Cache uniform locations
    this.uGridViewport = gl.getUniformLocation(this.gridProg, "u_viewport");
    this.uGridCamCenter = gl.getUniformLocation(this.gridProg, "u_camCenter");
    this.uGridWorldScale = gl.getUniformLocation(this.gridProg, "u_worldScale");
    this.uGridArenaRadius = gl.getUniformLocation(this.gridProg, "u_arenaRadius");
    this.uGridHalfExtent = gl.getUniformLocation(this.gridProg, "u_gridHalfExtent");
    this.uGridHasGrid = gl.getUniformLocation(this.gridProg, "u_hasGrid");
    this.uGridN = gl.getUniformLocation(this.gridProg, "u_gridN");
    this.uGridTex = gl.getUniformLocation(this.gridProg, "u_gridTex");
    this.uGridHasMacro = gl.getUniformLocation(this.gridProg, "u_hasMacroDensity");
    this.uGridMacroTex = gl.getUniformLocation(this.gridProg, "u_macroTex");

    this.uLineViewport = gl.getUniformLocation(this.lineProg, "u_viewport");
    this.uLineCamCenter = gl.getUniformLocation(this.lineProg, "u_camCenter");
    this.uLineWorldScale = gl.getUniformLocation(this.lineProg, "u_worldScale");

    this.uAgentViewport = gl.getUniformLocation(this.agentProg, "u_viewport");
    this.uAgentCamCenter = gl.getUniformLocation(this.agentProg, "u_camCenter");
    this.uAgentWorldScale = gl.getUniformLocation(this.agentProg, "u_worldScale");
    this.uAgentBaseRadius = gl.getUniformLocation(this.agentProg, "u_baseRadiusPx");
    this.uAgentSelectedId = gl.getUniformLocation(this.agentProg, "u_selectedId");

    // Pass 1 VAO & RGBA32F textures
    this.gridVao = this.mustVao();
    this.gridTex = this.createFloatTexture();
    this.macroTex = this.createFloatTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.macroTex);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA32F,
      MACRO_DENSITY_RES,
      MACRO_DENSITY_RES,
      0,
      gl.RGBA,
      gl.FLOAT,
      this.macroPackBuf,
    );

    // Pass 2 VAO & dynamic line VBO
    this.lineVao = this.mustVao();
    this.lineVbo = this.mustBuffer();
    gl.bindVertexArray(this.lineVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.lineVbo);
    gl.bufferData(gl.ARRAY_BUFFER, this.lineData.byteLength, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 6 * 4, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 6 * 4, 2 * 4);

    // Pass 3 VAO, static quad VBO, and 10 per-instance SoA Float32 VBOs
    this.agentVao = this.mustVao();
    this.quadVbo = this.mustBuffer();
    gl.bindVertexArray(this.agentVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadVbo);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
      gl.STATIC_DRAW,
    );
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(0, 0);

    const vbos: WebGLBuffer[] = [];
    for (let attr = 1; attr <= 10; attr++) {
      const vbo = this.mustBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.enableVertexAttribArray(attr);
      gl.vertexAttribPointer(attr, 1, gl.FLOAT, false, 0, 0);
      gl.vertexAttribDivisor(attr, 1);
      vbos.push(vbo);
    }
    this.soaVbos = vbos;
    gl.bindVertexArray(null);

    this.ensureInstanceCapacity(1024);

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  }

  /** Render one `WorldFrameSoA` in at most 3 GPU passes (1 instanced call for all agents). */
  render(soa: WorldFrameSoA, opts: CanvasRenderOptions): WebGL2FrameStats {
    if (this.disposed) {
      return { drawCalls: 0, instancesDrawn: 0, edgesDrawn: 0, edgeLod: "medium" };
    }

    const gl = this.gl;
    const dpr = typeof window !== "undefined" ? Math.min(window.devicePixelRatio || 1, 2) : 1;
    const cssW = Math.max(1, this.canvas.clientWidth || this.canvas.width || 800);
    const cssH = Math.max(1, this.canvas.clientHeight || this.canvas.height || 600);
    const targetW = Math.round(cssW * dpr);
    const targetH = Math.round(cssH * dpr);
    if (this.canvas.width !== targetW || this.canvas.height !== targetH) {
      this.canvas.width = targetW;
      this.canvas.height = targetH;
    }

    gl.viewport(0, 0, targetW, targetH);
    gl.clearColor(0.027, 0.043, 0.078, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);

    const { camera, arenaRadius, commCutActive, selectedAgentId } = opts;
    const scaleCss = worldScalePx(camera, cssW, cssH, arenaRadius);
    const scalePx = scaleCss * dpr;
    const count = Math.min(soa.count, MAX_WEBGL2_INSTANCES);
    const edgeLod = selectEdgeLod(camera, count, selectedAgentId);

    let drawCalls = 0;

    // Prepare Pass 1 textures: SpatialGridField + optional Level-0 macro density heatmap
    const hasGrid = Boolean((opts.showGrid ?? true) && soa.grid && soa.grid.gridN >= 2);
    if (hasGrid && soa.grid) {
      this.uploadGridTexture(soa.grid.gridN, soa.grid.zx, soa.grid.zy, soa.grid.lambda, soa.grid.alpha);
    }

    const useMacroDensity =
      (opts.showEdges ?? true) && !commCutActive && soa.edgeCount > 0 && edgeLod === "macro";
    if (useMacroDensity) {
      this.uploadMacroEdgeDensity(soa, arenaRadius);
    }

    // Pass 1: Fullscreen grid field + arena ring + macro trust density
    gl.useProgram(this.gridProg);
    gl.uniform2f(this.uGridViewport, targetW, targetH);
    gl.uniform2f(this.uGridCamCenter, camera.centerX, camera.centerY);
    gl.uniform1f(this.uGridWorldScale, scalePx);
    gl.uniform1f(this.uGridArenaRadius, arenaRadius);
    gl.uniform1f(
      this.uGridHalfExtent,
      soa.grid?.halfExtent ?? Math.max(arenaRadius * 1.1, 1.0),
    );
    gl.uniform1i(this.uGridHasGrid, hasGrid ? 1 : 0);
    gl.uniform1i(this.uGridN, soa.grid?.gridN ?? 0);
    gl.uniform1i(this.uGridHasMacro, useMacroDensity ? 1 : 0);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.gridTex);
    gl.uniform1i(this.uGridTex, 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.macroTex);
    gl.uniform1i(this.uGridMacroTex, 1);

    gl.bindVertexArray(this.gridVao);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    drawCalls += 1;

    // Pass 2: Medium / Inspect LOD edges + live per-term force vectors
    const edgesDrawn = this.drawLineOverlays(
      soa,
      opts,
      edgeLod,
      targetW,
      targetH,
      cssW,
      cssH,
      scalePx,
    );
    if (edgesDrawn > 0) {
      drawCalls += 1;
    }

    // Pass 3: 1 Single Instanced Agent Draw Call (up to 100k agents)
    if (count > 0) {
      this.ensureInstanceCapacity(count);
      const channels: readonly Float32Array[] = [
        soa.x,
        soa.y,
        soa.bx,
        soa.by,
        soa.sx,
        soa.sy,
        soa.sigma2,
        soa.empowerment,
        soa.maskGap,
        soa.gate,
      ];

      for (let c = 0; c < channels.length; c++) {
        const arr = channels[c]!;
        const slice = arr.length === count ? arr : arr.subarray(0, count);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.soaVbos[c]!);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, slice);
      }

      // Adaptive disc size for 300..100,000 agents
      const densityFactor = count > 2000 ? Math.max(0.45, Math.sqrt(2000 / count)) : 1.0;
      const baseRadiusPx = Math.max(2.6, Math.min(13, 0.055 * scaleCss * densityFactor)) * dpr;

      gl.useProgram(this.agentProg);
      gl.uniform2f(this.uAgentViewport, targetW, targetH);
      gl.uniform2f(this.uAgentCamCenter, camera.centerX, camera.centerY);
      gl.uniform1f(this.uAgentWorldScale, scalePx);
      gl.uniform1f(this.uAgentBaseRadius, baseRadiusPx);
      gl.uniform1i(this.uAgentSelectedId, selectedAgentId ?? -1);

      gl.bindVertexArray(this.agentVao);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
      drawCalls += 1;
    }

    gl.bindVertexArray(null);
    return {
      drawCalls,
      instancesDrawn: count,
      edgesDrawn,
      edgeLod,
    };
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    const gl = this.gl;
    gl.deleteProgram(this.gridProg);
    gl.deleteProgram(this.lineProg);
    gl.deleteProgram(this.agentProg);
    gl.deleteVertexArray(this.gridVao);
    gl.deleteVertexArray(this.lineVao);
    gl.deleteVertexArray(this.agentVao);
    gl.deleteTexture(this.gridTex);
    gl.deleteTexture(this.macroTex);
    gl.deleteBuffer(this.lineVbo);
    gl.deleteBuffer(this.quadVbo);
    for (const vbo of this.soaVbos) {
      gl.deleteBuffer(vbo);
    }
  }

  private mustVao(): WebGLVertexArrayObject {
    const vao = this.gl.createVertexArray();
    if (!vao) throw new Error("WebGL2Renderer: failed to create VAO.");
    return vao;
  }

  private mustBuffer(): WebGLBuffer {
    const buf = this.gl.createBuffer();
    if (!buf) throw new Error("WebGL2Renderer: failed to create buffer.");
    return buf;
  }

  private createFloatTexture(): WebGLTexture {
    const gl = this.gl;
    const tex = gl.createTexture();
    if (!tex) throw new Error("WebGL2Renderer: failed to create texture.");
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }

  private ensureInstanceCapacity(required: number): void {
    if (required <= this.instanceCapacity) return;
    let next = Math.max(1024, this.instanceCapacity || 1024);
    while (next < required && next < MAX_WEBGL2_INSTANCES) {
      next *= 2;
    }
    next = Math.min(next, MAX_WEBGL2_INSTANCES);

    const gl = this.gl;
    const bytes = next * 4;
    for (const vbo of this.soaVbos) {
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.bufferData(gl.ARRAY_BUFFER, bytes, gl.DYNAMIC_DRAW);
    }
    this.instanceCapacity = next;
  }

  private uploadGridTexture(
    gridN: number,
    zx: Float32Array,
    zy: Float32Array,
    lambda: Float32Array,
    alpha: Float32Array,
  ): void {
    const gl = this.gl;
    const cellCount = gridN * gridN;
    if (this.gridPackBuf.length !== cellCount * 4) {
      this.gridPackBuf = new Float32Array(cellCount * 4);
    }
    const dst = this.gridPackBuf;
    for (let i = 0; i < cellCount; i++) {
      const o = i * 4;
      dst[o] = zx[i] ?? 0;
      dst[o + 1] = zy[i] ?? 0;
      dst[o + 2] = lambda[i] ?? 0.6;
      dst[o + 3] = alpha[i] ?? 0;
    }

    gl.bindTexture(gl.TEXTURE_2D, this.gridTex);
    if (this.gridTexDim !== gridN) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, gridN, gridN, 0, gl.RGBA, gl.FLOAT, dst);
      this.gridTexDim = gridN;
    } else {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gridN, gridN, gl.RGBA, gl.FLOAT, dst);
    }
  }

  private uploadMacroEdgeDensity(soa: WorldFrameSoA, arenaRadius: number): void {
    const src = soa.edgeSrc;
    const dst = soa.edgeDst;
    const weight = soa.edgeWeight;
    if (!src || !dst || !weight) return;

    const buf = this.macroPackBuf;
    buf.fill(0);
    const half = Math.max(arenaRadius * 1.15, 1.0);
    const invSpan = MACRO_DENSITY_RES / (2 * half);
    const limit = Math.min(soa.edgeCount, src.length, dst.length, weight.length);
    const xs = soa.x;
    const ys = soa.y;

    let maxVal = 1e-6;
    for (let e = 0; e < limit; e++) {
      const i = src[e]!;
      const j = dst[e]!;
      if (i >= soa.count || j >= soa.count) continue;
      const w = weight[e]!;
      if (w <= 0) continue;
      const mx = 0.5 * (xs[i]! + xs[j]!);
      const my = 0.5 * (ys[i]! + ys[j]!);
      const gx = Math.floor((mx + half) * invSpan);
      const gy = Math.floor((my + half) * invSpan);
      if (gx < 0 || gx >= MACRO_DENSITY_RES || gy < 0 || gy >= MACRO_DENSITY_RES) continue;
      const idx = (gy * MACRO_DENSITY_RES + gx) * 4;
      const next = buf[idx]! + w;
      buf[idx] = next;
      if (next > maxVal) maxVal = next;
    }

    const invMax = 1 / maxVal;
    for (let c = 0; c < MACRO_DENSITY_RES * MACRO_DENSITY_RES; c++) {
      buf[c * 4] = Math.min(1, buf[c * 4]! * invMax);
    }

    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.macroTex);
    gl.texSubImage2D(
      gl.TEXTURE_2D,
      0,
      0,
      0,
      MACRO_DENSITY_RES,
      MACRO_DENSITY_RES,
      gl.RGBA,
      gl.FLOAT,
      buf,
    );
  }

  private drawLineOverlays(
    soa: WorldFrameSoA,
    opts: CanvasRenderOptions,
    edgeLod: EdgeLodLevel,
    targetW: number,
    targetH: number,
    cssW: number,
    cssH: number,
    scalePx: number,
  ): number {
    const out = this.lineData;
    let segCount = 0;

    const pushSeg = (
      x0: number,
      y0: number,
      x1: number,
      y1: number,
      r: number,
      g: number,
      b: number,
      a: number,
    ): void => {
      if (segCount >= MAX_LINE_SEGMENTS) return;
      const o = segCount * 12;
      out[o] = x0;
      out[o + 1] = y0;
      out[o + 2] = r;
      out[o + 3] = g;
      out[o + 4] = b;
      out[o + 5] = a;
      out[o + 6] = x1;
      out[o + 7] = y1;
      out[o + 8] = r;
      out[o + 9] = g;
      out[o + 10] = b;
      out[o + 11] = a;
      segCount += 1;
    };

    // Level 1 (medium) & Level 2 (inspect) edges
    if (
      (opts.showEdges ?? true) &&
      !opts.commCutActive &&
      edgeLod !== "macro" &&
      soa.edgeCount > 0 &&
      soa.edgeSrc &&
      soa.edgeDst &&
      soa.edgeWeight
    ) {
      const bounds = visibleWorldBounds(opts.camera, cssW, cssH, opts.arenaRadius, 0.25);
      const src = soa.edgeSrc;
      const dst = soa.edgeDst;
      const weight = soa.edgeWeight;
      const xs = soa.x;
      const ys = soa.y;
      const limit = Math.min(soa.edgeCount, src.length, dst.length, weight.length);
      const sel = opts.selectedAgentId;
      const edgeBudget = MAX_LINE_SEGMENTS - 64;

      // Priority pass: incident edges of selected agent (Level 2 inspect)
      if (sel !== null && sel >= 0 && sel < soa.count) {
        for (let e = 0; e < limit && segCount < edgeBudget; e++) {
          const i = src[e]!;
          const j = dst[e]!;
          if (i !== sel && j !== sel) continue;
          if (i >= soa.count || j >= soa.count) continue;
          const w = weight[e]!;
          if (w < 0.03) continue;
          if (i === sel) {
            pushSeg(xs[i]!, ys[i]!, xs[j]!, ys[j]!, 0.22, 0.74, 0.97, 0.35 + 0.6 * Math.min(1, w));
          } else {
            pushSeg(xs[i]!, ys[i]!, xs[j]!, ys[j]!, 0.98, 0.75, 0.14, 0.35 + 0.6 * Math.min(1, w));
          }
        }
      }

      // Frustum-culled background/medium edges
      const weightFloor = edgeLod === "medium" ? 0.12 : 0.2;
      for (let e = 0; e < limit && segCount < edgeBudget; e++) {
        const i = src[e]!;
        const j = dst[e]!;
        if (i >= soa.count || j >= soa.count) continue;
        if (sel !== null && (i === sel || j === sel)) continue;
        const w = weight[e]!;
        if (w < weightFloor) continue;

        const x0 = xs[i]!;
        const y0 = ys[i]!;
        const x1 = xs[j]!;
        const y1 = ys[j]!;
        if (
          (x0 < bounds.minX && x1 < bounds.minX) ||
          (x0 > bounds.maxX && x1 > bounds.maxX) ||
          (y0 < bounds.minY && y1 < bounds.minY) ||
          (y0 > bounds.maxY && y1 > bounds.maxY)
        ) {
          continue;
        }
        const alpha = (sel !== null ? 0.1 : 0.26) * Math.min(1, w);
        pushSeg(x0, y0, x1, y1, 0.58, 0.64, 0.72, alpha);
      }
    }

    // Selected agent live per-term spatial force vectors (-grad_x F_k)
    const breakdown: UiTermBreakdown | null | undefined = opts.breakdown;
    const sel = opts.selectedAgentId;
    if (
      (opts.showForces ?? true) &&
      sel !== null &&
      sel >= 0 &&
      sel < soa.count &&
      breakdown
    ) {
      const ax = soa.x[sel]!;
      const ay = soa.y[sel]!;
      const worldPerPx = 1 / Math.max(worldScalePx(opts.camera, cssW, cssH, opts.arenaRadius), 1e-4);

      for (const term of breakdown.terms) {
        if (!term.enabled || !term.spatialForce) continue;
        const [fx, fy] = term.spatialForce;
        const mag = Math.hypot(fx, fy);
        if (mag < 1e-4) continue;

        const [r, g, b, a] = tierColorRgba(term.provenance);
        const lenWorld = Math.min(72, 16 + Math.log1p(mag * 4) * 24) * worldPerPx;
        const ex = ax + (fx / mag) * lenWorld;
        const ey = ay + (fy / mag) * lenWorld;
        pushSeg(ax, ay, ex, ey, r, g, b, a);
      }
    }

    if (segCount === 0) return 0;

    const gl = this.gl;
    gl.useProgram(this.lineProg);
    gl.uniform2f(this.uLineViewport, targetW, targetH);
    gl.uniform2f(this.uLineCamCenter, opts.camera.centerX, opts.camera.centerY);
    gl.uniform1f(this.uLineWorldScale, scalePx);

    gl.bindVertexArray(this.lineVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.lineVbo);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, out.subarray(0, segCount * 12));
    gl.drawArrays(gl.LINES, 0, segCount * 2);
    return segCount;
  }
}
