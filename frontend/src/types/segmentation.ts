export type ModelId = 'unet_base' | 'segformer' | 'yolov8_base' | 'unet_hybrid' | 'attresunet' | 'p2_yolov8';
export type Paradigm = 'CNN' | 'Transformer' | 'YOLO-Seg';
export interface BenchmarkMetric {
  id: ModelId; name: string; shortName: string; paradigm: Paradigm; isProposed: boolean;
  macroDice: number; boneDice: number; fractureDice: number; fracturePrecision: number;
  fractureRecall: number; fractureIoU: number; hausdorffPx: number; paramsM: number;
  gflops: number; latencyMs: number; notes: string;
}
export type Anatomy = 'Distal Radius' | 'Proximal Phalanx' | 'Distal Tibia' | 'Carpal Overlap (Edge Case)';
export type Difficulty = 'Standard' | 'Hairline' | 'Challenging Overlap';
export interface SampleScan {
  id: string; title: string; anatomy: Anatomy; difficulty: Difficulty; clinicalNote: string;
  isFailureCase: boolean; width: 256; height: 256;
}
export interface InferenceResult {
  modelId: ModelId;
  latencyBreakdown: { claheMs: number; inferenceMs: number; postprocessMs: number; totalMs: number };
  fractureProbMap: Float32Array;
  boneMask: Uint8Array;
  attentionMap: Float32Array;
}
