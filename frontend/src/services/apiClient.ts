import { sampleScans } from '../data/benchmarkData';
import { loadSampleRadiograph, sampleImageUrls, syntheticScans } from '../utils/sampleEngine';
import type { InferenceResult, ModelId, SampleScan } from '../types/segmentation';

const API_BASE = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/+$/, '');
export type EngineMode = 'onnx' | 'fallback_heuristic' | 'client_offline';
export interface StudioInference extends InferenceResult { engineMode: EngineMode; imageData: ImageData; sampleFallback?: boolean; }
export interface BackendHealth { online: boolean; engineMode: EngineMode; loadedModels: string[]; }

export async function checkBackendHealth(): Promise<BackendHealth> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), 1500);
  try {
    const response = await fetch(`${API_BASE}/api/health`, { signal: controller.signal });
    if (!response.ok) throw new Error('Backend health request failed');
    const body = await response.json();
    const loadedModels = Array.isArray(body.loadedOnnxModels) ? body.loadedOnnxModels : [];
    const hasOnnx = loadedModels.length > 0;
    return { online: true, engineMode: hasOnnx ? 'onnx' : 'fallback_heuristic', loadedModels };
  } catch {
    return { online: false, engineMode: 'client_offline', loadedModels: [] };
  } finally { window.clearTimeout(timer); }
}

export async function runSegmentationInference(params: {
  scan?: SampleScan; customFile?: File; modelId: ModelId; claheClip?: number; claheGrid?: number;
}): Promise<StudioInference> {
  const { scan, customFile, modelId, claheClip = 2, claheGrid = 8 } = params;
  const health = await checkBackendHealth();
  if (health.online || customFile) {
    try {
      const sample = customFile ? { file: customFile, sampleFallback: false } : await sampleAsFile(scan ?? sampleScans[0]);
      const file = sample.file;
      const form = new FormData();
      form.append('file', file);
      form.append('model_id', modelId);
      form.append('clahe_clip', String(claheClip));
      form.append('clahe_grid', String(claheGrid));
      const controller = new AbortController();
      const timer = window.setTimeout(() => controller.abort(), 20000);
      let response: Response;
      try { response = await fetch(`${API_BASE}/api/predict`, { method: 'POST', body: form, signal: controller.signal }); }
      finally { window.clearTimeout(timer); }
      if (!response.ok) throw new Error(`Inference request failed (${response.status})`);
      const body = await response.json();
      return {
        modelId: body.modelId as ModelId,
        engineMode: body.engineMode as EngineMode,
        latencyBreakdown: body.latencyBreakdown,
        boneMask: Uint8Array.from(body.boneMask),
        fractureProbMap: Float32Array.from(body.fractureProbMap),
        attentionMap: Float32Array.from(body.attentionMap),
        imageData: await base64ToImageData(body.claheImageBase64),
        sampleFallback: sample.sampleFallback,
      };
    } catch (error) {
      if (!customFile) return localSample(scan ?? sampleScans[0], modelId);
      return localCustom(customFile, modelId);
    }
  }
  return customFile ? localCustom(customFile, modelId) : localSample(scan ?? sampleScans[0], modelId);
}

async function localSample(scan: SampleScan, modelId: ModelId): Promise<StudioInference> {
  try {
    const response = await fetch(sampleImageUrls[scan.id]);
    if (!response.ok) throw new Error('Sample image is unavailable');
    const blob = await response.blob();
    const file = new File([blob], `test_${scan.id}${extensionFor(blob.type)}`, { type: blob.type || 'image/jpeg' });
    return { ...(await localCustom(file, modelId)), engineMode: 'client_offline', sampleFallback: false };
  } catch {
    const match = syntheticScans.find((item) => item.scan.id === scan.id) ?? syntheticScans[0];
    return { ...match.inferenceByModel[modelId], engineMode: 'client_offline', imageData: match.image, sampleFallback: true };
  }
}

async function sampleAsFile(scan: SampleScan): Promise<{ file: File; sampleFallback: boolean }> {
  const url = sampleImageUrls[scan.id];
  if (url) {
    try {
      const response = await fetch(url);
      if (response.ok) {
        const blob = await response.blob();
        return { file: new File([blob], url.split('/').pop() ?? `${scan.id}.jpg`, { type: blob.type || 'image/jpeg' }), sampleFallback: false };
      }
    } catch { /* fall through to procedural sample when a public asset cannot load */ }
  }
  const image = await loadSampleRadiograph(scan.id);
  const canvas = document.createElement('canvas'); canvas.width = 256; canvas.height = 256;
  canvas.getContext('2d')!.putImageData(image, 0, 0);
  const blob = await new Promise<Blob>((resolve, reject) => canvas.toBlob((value) => value ? resolve(value) : reject(new Error('Could not encode sample image')), 'image/png'));
  return { file: new File([blob], `${scan.id}.png`, { type: 'image/png' }), sampleFallback: true };
}

function extensionFor(mimeType: string): string { return mimeType.includes('png') ? '.png' : mimeType.includes('webp') ? '.webp' : '.jpg'; }

async function base64ToImageData(encoded: string): Promise<ImageData> {
  const image = new Image(); image.src = `data:image/png;base64,${encoded}`;
  await image.decode();
  const canvas = document.createElement('canvas'); canvas.width = 256; canvas.height = 256;
  const context = canvas.getContext('2d', { willReadFrequently: true })!;
  context.drawImage(image, 0, 0, 256, 256);
  return context.getImageData(0, 0, 256, 256);
}

async function localCustom(file: File, modelId: ModelId): Promise<StudioInference> {
  const started = performance.now();
  const image = await createImageBitmap(file);
  const canvas = document.createElement('canvas'); canvas.width = 256; canvas.height = 256;
  const context = canvas.getContext('2d', { willReadFrequently: true })!;
  context.drawImage(image, 0, 0, 256, 256); image.close();
  const imageData = context.getImageData(0, 0, 256, 256);
  const gray = new Float32Array(256 * 256), boneMask = new Uint8Array(256 * 256), fractureProbMap = new Float32Array(256 * 256), attentionMap = new Float32Array(256 * 256);
  for (let i = 0; i < gray.length; i++) gray[i] = (0.299 * imageData.data[i * 4] + 0.587 * imageData.data[i * 4 + 1] + 0.114 * imageData.data[i * 4 + 2]) / 255;
  const sorted = Array.from(gray).sort((a, b) => a - b), cutoff = sorted[Math.floor(sorted.length * .68)] ?? .55;
  const peak = modelId === 'unet_base' ? .02 : modelId === 'attresunet' ? .88 : modelId === 'p2_yolov8' ? .82 : .56;
  for (let y = 1; y < 255; y++) for (let x = 1; x < 255; x++) {
    const i = y * 256 + x, value = gray[i];
    const bone = value > cutoff; boneMask[i] = bone ? 1 : 0;
    const gx = Math.abs(gray[i + 1] - gray[i - 1]), gy = Math.abs(gray[i + 256] - gray[i - 256]);
    const edge = Math.min(1, (gx + gy) * 3.2);
    const darkLine = Math.max(0, (gray[i - 1] + gray[i + 1] + gray[i - 256] + gray[i + 256]) / 4 - value - .05) * 5;
    const p = bone && modelId !== 'unet_base' ? Math.min(peak, peak * Math.min(1, darkLine * .72 + edge * .2)) : modelId === 'unet_base' ? Math.min(.02, edge * .02) : 0;
    fractureProbMap[i] = p; attentionMap[i] = Math.min(1, edge * .68 + p * .32);
  }
  const inferenceMs = performance.now() - started;
  return { modelId, engineMode: 'client_offline', imageData, boneMask, fractureProbMap, attentionMap,
    latencyBreakdown: { claheMs: 0, inferenceMs, postprocessMs: 0, totalMs: inferenceMs } };
}
