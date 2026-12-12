/**
 * Minimal, strict TypeScript declarations for WebGPU APIs (`src/gpu/webgpuTypes.ts`).
 *
 * Avoids adding `@webgpu/types` to `package.json` while keeping `tsc --noEmit`
 * and `eslint` strictly typed with zero `any` usage.
 *
 * Layer boundary: ZERO imports from `../engine/*`.
 */

export const GPU_BUFFER_USAGE = {
  MAP_READ: 0x0001,
  MAP_WRITE: 0x0002,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  INDEX: 0x0010,
  VERTEX: 0x0020,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
  INDIRECT: 0x0100,
  QUERY_RESOLVE: 0x0200,
} as const;

export const GPU_MAP_MODE = {
  READ: 0x0001,
  WRITE: 0x0002,
} as const;

export const GPU_SHADER_STAGE = {
  VERTEX: 0x1,
  FRAGMENT: 0x2,
  COMPUTE: 0x4,
} as const;

export interface GPUDeviceLostInfo {
  readonly reason: string;
  readonly message: string;
}

export interface GPUSupportedLimits {
  readonly maxStorageBufferBindingSize: number;
  readonly maxBufferSize: number;
  readonly maxComputeWorkgroupsPerDimension: number;
  readonly maxComputeInvocationsPerWorkgroup: number;
  readonly maxComputeWorkgroupStorageSize: number;
}

export interface GPUAdapter {
  readonly limits: GPUSupportedLimits;
  requestDevice(descriptor?: {
    readonly requiredLimits?: Readonly<Record<string, number>>;
  }): Promise<GPUDevice>;
}

export interface GPU {
  requestAdapter(options?: {
    readonly powerPreference?: "low-power" | "high-performance";
  }): Promise<GPUAdapter | null>;
  getPreferredCanvasFormat(): string;
}

export interface GPUBufferDescriptor {
  readonly label?: string;
  readonly size: number;
  readonly usage: number;
  readonly mappedAtCreation?: boolean;
}

export interface GPUBuffer {
  readonly size: number;
  readonly usage: number;
  readonly mapState?: "unmapped" | "pending" | "mapped";
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
  unmap(): void;
  destroy(): void;
}

export interface GPUShaderModuleDescriptor {
  readonly label?: string;
  readonly code: string;
}

export interface GPUCompilationMessage {
  readonly type: string;
  readonly lineNum: number;
  readonly linePos: number;
  readonly message: string;
}

export interface GPUCompilationInfo {
  readonly messages: readonly GPUCompilationMessage[];
}

export interface GPUShaderModule {
  readonly label?: string;
  getCompilationInfo?(): Promise<GPUCompilationInfo>;
}

export interface GPUBindGroupLayout {
  readonly label?: string;
}

export interface GPUPipelineLayout {
  readonly label?: string;
}

export interface GPUComputePipelineDescriptor {
  readonly label?: string;
  readonly layout: "auto" | GPUPipelineLayout;
  readonly compute: {
    readonly module: GPUShaderModule;
    readonly entryPoint: string;
  };
}

export interface GPUComputePipeline {
  getBindGroupLayout(index: number): GPUBindGroupLayout;
}

export interface GPUBlendComponent {
  readonly operation?: "add" | "subtract" | "reverse-subtract" | "min" | "max";
  readonly srcFactor?: string;
  readonly dstFactor?: string;
}

export interface GPURenderPipelineDescriptor {
  readonly label?: string;
  readonly layout: "auto" | GPUPipelineLayout;
  readonly vertex: {
    readonly module: GPUShaderModule;
    readonly entryPoint: string;
  };
  readonly fragment: {
    readonly module: GPUShaderModule;
    readonly entryPoint: string;
    readonly targets: readonly {
      readonly format: string;
      readonly blend?: {
        readonly color: GPUBlendComponent;
        readonly alpha: GPUBlendComponent;
      };
    }[];
  };
  readonly primitive?: {
    readonly topology?: "point-list" | "line-list" | "line-strip" | "triangle-list" | "triangle-strip";
    readonly cullMode?: "none" | "front" | "back";
  };
}

export interface GPURenderPipeline {
  getBindGroupLayout(index: number): GPUBindGroupLayout;
}

export interface GPUBindGroupEntry {
  readonly binding: number;
  readonly resource: {
    readonly buffer: GPUBuffer;
    readonly offset?: number;
    readonly size?: number;
  };
}

export interface GPUBindGroupDescriptor {
  readonly label?: string;
  readonly layout: GPUBindGroupLayout;
  readonly entries: readonly GPUBindGroupEntry[];
}

export interface GPUBindGroup {
  readonly label?: string;
}

export interface GPUComputePassEncoder {
  setPipeline(pipeline: GPUComputePipeline): void;
  setBindGroup(index: number, bindGroup: GPUBindGroup): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}

export interface GPUTextureView {
  readonly label?: string;
}

export interface GPUTexture {
  createView(): GPUTextureView;
  destroy(): void;
}

export interface GPURenderPassColorAttachment {
  readonly view: GPUTextureView;
  readonly loadOp: "clear" | "load";
  readonly storeOp: "store" | "discard";
  readonly clearValue?: {
    readonly r: number;
    readonly g: number;
    readonly b: number;
    readonly a: number;
  };
}

export interface GPURenderPassDescriptor {
  readonly label?: string;
  readonly colorAttachments: readonly GPURenderPassColorAttachment[];
}

export interface GPURenderPassEncoder {
  setPipeline(pipeline: GPURenderPipeline): void;
  setBindGroup(index: number, bindGroup: GPUBindGroup): void;
  draw(vertexCount: number, instanceCount?: number, firstVertex?: number, firstInstance?: number): void;
  end(): void;
}

export interface GPUCommandBuffer {
  readonly label?: string;
}

export interface GPUCommandEncoder {
  beginComputePass(descriptor?: { readonly label?: string }): GPUComputePassEncoder;
  beginRenderPass(descriptor: GPURenderPassDescriptor): GPURenderPassEncoder;
  copyBufferToBuffer(
    source: GPUBuffer,
    sourceOffset: number,
    destination: GPUBuffer,
    destinationOffset: number,
    size: number,
  ): void;
  finish(): GPUCommandBuffer;
}

export interface GPUQueue {
  submit(commandBuffers: readonly GPUCommandBuffer[]): void;
  writeBuffer(
    buffer: GPUBuffer,
    bufferOffset: number,
    data: ArrayBufferView | ArrayBuffer,
    dataOffset?: number,
    size?: number,
  ): void;
  onSubmittedWorkDone(): Promise<void>;
}

export interface GPUUncapturedErrorEvent {
  readonly error: { readonly message: string };
}

export interface GPUDevice {
  readonly queue: GPUQueue;
  readonly limits: GPUSupportedLimits;
  readonly lost: Promise<GPUDeviceLostInfo>;
  addEventListener?(
    type: "uncapturederror",
    listener: (ev: GPUUncapturedErrorEvent) => void,
  ): void;
  createBuffer(descriptor: GPUBufferDescriptor): GPUBuffer;
  createShaderModule(descriptor: GPUShaderModuleDescriptor): GPUShaderModule;
  createComputePipeline(descriptor: GPUComputePipelineDescriptor): GPUComputePipeline;
  createRenderPipeline(descriptor: GPURenderPipelineDescriptor): GPURenderPipeline;
  createBindGroup(descriptor: GPUBindGroupDescriptor): GPUBindGroup;
  createCommandEncoder(descriptor?: { readonly label?: string }): GPUCommandEncoder;
  destroy(): void;
}

export interface GPUCanvasConfiguration {
  readonly device: GPUDevice;
  readonly format: string;
  readonly alphaMode?: "opaque" | "premultiplied";
}

export interface GPUCanvasContext {
  configure(configuration: GPUCanvasConfiguration): void;
  unconfigure(): void;
  getCurrentTexture(): GPUTexture;
}

interface NavigatorWithGpu {
  readonly gpu?: GPU;
}

/** Retrieve `navigator.gpu` safely in both browser and SSR/Node test environments. */
export function getNavigatorGpu(): GPU | null {
  if (typeof navigator === "undefined") return null;
  const nav = navigator as unknown as NavigatorWithGpu;
  return nav.gpu ?? null;
}

/** Runtime feature detection for WebGPU support. */
export function isWebGpuSupported(): boolean {
  return getNavigatorGpu() !== null;
}
