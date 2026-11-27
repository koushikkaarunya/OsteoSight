import type { BenchmarkMetric, InferenceResult } from '../types/segmentation';

export type TriagePriority = 'CRITICAL / HIGH SUSPICION' | 'MODERATE / REVIEW RECOMMENDED' | 'LOW / NO FISSURE DETECTED AT τ';
export interface TriageMetrics { bonePixels: number; fracturePixels: number; fractureToBoneRatioPct: number; peakConfidencePct: number; triagePriority: TriagePriority; }
export interface TriageExportOptions {
  imageData: ImageData; inference: InferenceResult; scanTitle: string; model: BenchmarkMetric;
  threshold: number; boneOn: boolean; fractureOn: boolean; boneOpacity: number; fractureOpacity: number;
}

export function computeTriageMetrics(boneMask: Uint8Array, fractureProbMap: Float32Array, threshold: number): TriageMetrics {
  let bonePixels = 0, fracturePixels = 0, peak = 0;
  for (let i = 0; i < boneMask.length; i++) {
    if (boneMask[i] === 1) bonePixels++;
    const probability = fractureProbMap[i] ?? 0;
    if (probability >= threshold) fracturePixels++;
    if (probability > peak) peak = probability;
  }
  const triagePriority: TriagePriority = fracturePixels >= 18 ? 'CRITICAL / HIGH SUSPICION'
    : fracturePixels >= 4 ? 'MODERATE / REVIEW RECOMMENDED' : 'LOW / NO FISSURE DETECTED AT τ';
  return { bonePixels, fracturePixels, fractureToBoneRatioPct: fracturePixels / Math.max(1, bonePixels) * 100,
    peakConfidencePct: peak * 100, triagePriority };
}

export async function exportTriageCardPng(options: TriageExportOptions): Promise<void> {
  const { imageData, inference, scanTitle, model, threshold, boneOn, fractureOn, boneOpacity, fractureOpacity } = options;
  const metrics = computeTriageMetrics(inference.boneMask, inference.fractureProbMap, threshold);
  const canvas = document.createElement('canvas'); canvas.width = 1200; canvas.height = 850;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('This browser could not create a report canvas');
  // The source is already origin-clean ImageData (including API base64 and local uploads),
  // so no cross-origin image can taint this export canvas.
  ctx.fillStyle = '#020617'; ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = '#0f172a'; ctx.fillRect(34, 34, 1132, 782);
  ctx.fillStyle = '#38bdf8'; ctx.font = '700 18px Inter, Arial'; ctx.fillText('OSTEOSIGHT  /  TRIAGE & INFERENCE REPORT', 66, 82);
  ctx.fillStyle = '#e2e8f0'; ctx.font = '700 30px Inter, Arial'; ctx.fillText(scanTitle, 66, 127);
  const imageCanvas = document.createElement('canvas'); imageCanvas.width = 256; imageCanvas.height = 256;
  const imageCtx = imageCanvas.getContext('2d')!; imageCtx.putImageData(imageData, 0, 0);
  const scaledImage = document.createElement('canvas'); scaledImage.width = 512; scaledImage.height = 512;
  const overlayCtx = scaledImage.getContext('2d')!; overlayCtx.imageSmoothingEnabled = false; overlayCtx.drawImage(imageCanvas, 0, 0, 512, 512);
  const overlay = overlayCtx.createImageData(256, 256);
  for (let i = 0; i < inference.boneMask.length; i++) {
    const offset = i * 4;
    if (boneOn && inference.boneMask[i] === 1) { overlay.data[offset] = 56; overlay.data[offset + 1] = 189; overlay.data[offset + 2] = 248; overlay.data[offset + 3] = Math.round(boneOpacity * 255); }
    if (fractureOn && inference.fractureProbMap[i] >= threshold) {
      const x = i % 256, y = Math.floor(i / 256);
      const edge = x === 0 || x === 255 || y === 0 || y === 255
        || inference.fractureProbMap[i - 1] < threshold || inference.fractureProbMap[i + 1] < threshold
        || inference.fractureProbMap[i - 256] < threshold || inference.fractureProbMap[i + 256] < threshold;
      overlay.data[offset] = edge ? 255 : 244; overlay.data[offset + 1] = edge ? 145 : 63;
      overlay.data[offset + 2] = edge ? 164 : 94; overlay.data[offset + 3] = Math.round(fractureOpacity * 255);
    }
  }
  const overlaySource = document.createElement('canvas'); overlaySource.width = 256; overlaySource.height = 256;
  overlaySource.getContext('2d')!.putImageData(overlay, 0, 0);
  overlayCtx.drawImage(overlaySource, 0, 0, 512, 512);
  ctx.drawImage(scaledImage, 66, 160, 512, 512);
  ctx.fillStyle = '#1e293b'; ctx.fillRect(610, 160, 524, 512);
  ctx.fillStyle = '#94a3b8'; ctx.font = '600 14px Inter, Arial'; ctx.fillText('MODEL CONFIGURATION', 642, 202);
  ctx.fillStyle = '#f8fafc'; ctx.font = '700 22px Inter, Arial'; ctx.fillText(model.name, 642, 238);
  ctx.fillStyle = '#94a3b8'; ctx.font = '15px Inter, Arial'; ctx.fillText(`Threshold τ  ${threshold.toFixed(2)}     Engine  ${'engineMode' in inference ? (inference as InferenceResult & {engineMode:string}).engineMode : 'client'}`, 642, 274);
  ctx.fillText(`Latency  CLAHE ${inference.latencyBreakdown.claheMs.toFixed(2)} ms · Forward ${inference.latencyBreakdown.inferenceMs.toFixed(2)} ms · Post ${inference.latencyBreakdown.postprocessMs.toFixed(2)} ms`, 642, 306);
  ctx.fillStyle = '#0f172a'; ctx.fillRect(642, 342, 460, 196);
  const rows = [ ['Fracture Area', `${metrics.fracturePixels.toLocaleString()} px`], ['Bone Area', `${metrics.bonePixels.toLocaleString()} px`], ['Fracture / Bone', `${metrics.fractureToBoneRatioPct.toFixed(3)}%`], ['Peak Probability', `${metrics.peakConfidencePct.toFixed(2)}%`] ];
  rows.forEach(([label, value], index) => { const y = 378 + index * 39; ctx.fillStyle = '#94a3b8'; ctx.font = '15px Inter, Arial'; ctx.fillText(label, 662, y); ctx.fillStyle = '#e2e8f0'; ctx.font = '700 16px Inter, Arial'; ctx.textAlign = 'right'; ctx.fillText(value, 1080, y); ctx.textAlign = 'left'; });
  const triageColor = metrics.fracturePixels >= 18 ? '#fb7185' : metrics.fracturePixels >= 4 ? '#fbbf24' : '#34d399';
  ctx.fillStyle = triageColor; ctx.fillRect(642, 565, 460, 36);
  ctx.fillStyle = '#020617'; ctx.font = '700 15px Inter, Arial'; ctx.fillText(metrics.triagePriority, 656, 588);
  ctx.fillStyle = '#64748b'; ctx.font = '13px Inter, Arial'; ctx.fillText('Synthetic/offline and model output should be interpreted by a qualified clinician.', 642, 638);
  ctx.fillText(`Generated ${new Date().toLocaleString()} · OsteoSight diagnostic studio`, 66, 754);
  const blob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((value) => value ? resolve(value) : reject(new Error('The browser could not encode the report as PNG')), 'image/png');
  });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = 'osteosight-triage-report.png';
  link.style.position = 'fixed'; link.style.left = '-9999px';
  document.body.appendChild(link);
  try { link.click(); }
  finally {
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1500);
  }
}
