import type { BenchmarkMetric, SampleScan } from '../types/segmentation';

export const benchmarkProtocol = { dataset: 'FracAtlas', scans: 1000, train: 700, validation: 150, test: 150, seed: 42, resolution: '256x256' as const };

export const benchmarkData: BenchmarkMetric[] = [
  { id: 'unet_base', name: 'B1: U-Net', shortName: 'B1', paradigm: 'CNN', isProposed: false, macroDice: 0.6160, boneDice: 0.8768, fractureDice: 0.0000, fracturePrecision: 0.0000, fractureRecall: 0.0000, fractureIoU: 0.0000, hausdorffPx: 256.0, paramsM: 7.76, gflops: 13.72, latencyMs: 5.46, notes: 'Unweighted Cross-Entropy collapses on <1% fracture pixels.' },
  { id: 'segformer', name: 'B2: SegFormer-B0', shortName: 'B2', paradigm: 'Transformer', isProposed: false, macroDice: 0.6883, boneDice: 0.9315, fractureDice: 0.1487, fracturePrecision: 0.4090, fractureRecall: 0.0909, fractureIoU: 0.0803, hausdorffPx: 159.4, paramsM: 3.72, gflops: 1.69, latencyMs: 2.43, notes: 'Global self-attention achieves #1 Bone Dice & fastest speed, but Stride-4 All-MLP decoder blurs hairline cracks.' },
  { id: 'yolov8_base', name: 'B3: YOLOv8-Seg', shortName: 'B3', paradigm: 'YOLO-Seg', isProposed: false, macroDice: 0.7169, boneDice: 0.8954, fractureDice: 0.2799, fracturePrecision: 0.4514, fractureRecall: 0.2029, fractureIoU: 0.1627, hausdorffPx: 171.7, paramsM: 3.39, gflops: 1.92, latencyMs: 12.38, notes: 'Starts pyramid at Stride-8 (P3), missing narrow 1-2 px cortical fissures.' },
  { id: 'unet_hybrid', name: 'Abl: U-Net + Hybrid Loss', shortName: 'Abl', paradigm: 'CNN', isProposed: false, macroDice: 0.7077, boneDice: 0.8478, fractureDice: 0.3149, fracturePrecision: 0.2665, fractureRecall: 0.3848, fractureIoU: 0.1869, hausdorffPx: 117.2, paramsM: 7.76, gflops: 13.72, latencyMs: 5.46, notes: 'Hybrid Loss (Soft Dice + Focal + Boundary) cures minority class collapse and cuts HD by 54.2%.' },
  { id: 'attresunet', name: 'P1: AttResUNet + Hybrid', shortName: 'P1', paradigm: 'CNN', isProposed: true, macroDice: 0.7699, boneDice: 0.8845, fractureDice: 0.4545, fracturePrecision: 0.4691, fractureRecall: 0.4407, fractureIoU: 0.2941, hausdorffPx: 119.0, paramsM: 7.81, gflops: 14.65, latencyMs: 7.59, notes: 'Residual shortcuts + skip Attention Gates suppress trabecular noise and achieve #1 Macro & Fracture Dice.' },
  { id: 'p2_yolov8', name: 'P2: P2-HighRes-YOLOv8-Seg', shortName: 'P2', paradigm: 'YOLO-Seg', isProposed: true, macroDice: 0.7269, boneDice: 0.8844, fractureDice: 0.3237, fracturePrecision: 0.2961, fractureRecall: 0.3571, fractureIoU: 0.1931, hausdorffPx: 119.1, paramsM: 3.18, gflops: 2.11, latencyMs: 16.34, notes: 'Stride-4 P2 pyramid + high-res Protonet boosts fracture recall by +76.0% with the lightest footprint (3.18M params).' }
];

export const sampleScans: SampleScan[] = [
  { id: 'scan_01', title: 'Distal Radius — Oblique Hairline', anatomy: 'Distal Radius', difficulty: 'Standard', clinicalNote: 'Subtle oblique cortical lucency at the distal radius.', isFailureCase: false, width: 256, height: 256 },
  { id: 'scan_02', title: 'Proximal Phalanx — Transverse Fissure', anatomy: 'Proximal Phalanx', difficulty: 'Hairline', clinicalNote: 'Narrow transverse fissure with minimal cortical displacement.', isFailureCase: false, width: 256, height: 256 },
  { id: 'scan_03', title: 'Distal Tibia — Spiral Stress Crack', anatomy: 'Distal Tibia', difficulty: 'Standard', clinicalNote: 'Fine spiral stress crack crossing the cortical shaft.', isFailureCase: false, width: 256, height: 256 },
  { id: 'scan_04', title: 'Carpal / Wrist — Overlap Edge Case', anatomy: 'Carpal Overlap (Edge Case)', difficulty: 'Challenging Overlap', clinicalNote: 'Overlapping carpal contours create projection ambiguity at the fracture-like lucency.', isFailureCase: true, width: 256, height: 256 }
];
