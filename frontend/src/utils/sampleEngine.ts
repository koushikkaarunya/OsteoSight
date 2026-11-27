import { sampleScans } from '../data/benchmarkData';
import type { InferenceResult, ModelId, SampleScan } from '../types/segmentation';

export interface SyntheticScan {
  scan: SampleScan;
  image: ImageData;
  groundTruthMask: Uint8Array;
  boneMask: Uint8Array;
  inferenceByModel: Record<ModelId, InferenceResult>;
}
const SIZE = 256;
const MODEL_IDS: ModelId[] = ['unet_base', 'segformer', 'yolov8_base', 'unet_hybrid', 'attresunet', 'p2_yolov8'];
const clamp = (v: number, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, v));
const gaussian = (x: number, y: number, cx: number, cy: number, sx: number, sy: number) => Math.exp(-(((x-cx)/sx)**2 + ((y-cy)/sy)**2) / 2);

function hashSeed(text: string): number { let h = 2166136261; for (let i=0;i<text.length;i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619); return h >>> 0; }
function rng(seed: number) { let s = seed >>> 0; return () => { s = (Math.imul(1664525, s) + 1013904223) >>> 0; return s / 4294967296; }; }
function segments(scanIndex: number) {
  const shapes: {cx:number; cy:number; rx:number; ry:number; angle:number}[][] = [
    [{cx:126,cy:145,rx:34,ry:106,angle:-0.08},{cx:202,cy:169,rx:17,ry:80,angle:0.12}],
    [{cx:128,cy:127,rx:26,ry:112,angle:0.03},{cx:179,cy:140,rx:22,ry:104,angle:-0.04}],
    [{cx:117,cy:145,rx:37,ry:112,angle:0.04},{cx:177,cy:128,rx:27,ry:114,angle:-0.06}],
    [{cx:92,cy:120,rx:39,ry:61,angle:-0.48},{cx:151,cy:118,rx:37,ry:59,angle:0.45},{cx:123,cy:163,rx:40,ry:39,angle:0.1},{cx:184,cy:163,rx:31,ry:33,angle:-0.3}]
  ];
  return shapes[scanIndex];
}
function fissure(scanIndex:number, x:number,y:number) {
  let d: number;
  if (scanIndex===0) d = Math.abs((x-120) + 0.72*(y-145));
  else if (scanIndex===1) d = Math.abs(y-110 + 0.10*(x-128));
  else if (scanIndex===2) { const t=(y-80)/130; d=Math.abs(x-(105+44*t+9*Math.sin(t*5))); }
  else d=Math.abs(x-134-0.25*(y-130));
  return d;
}

export function generateSampleScans(): SyntheticScan[] {
  return sampleScans.map((scan, index) => {
    const random = rng(hashSeed(scan.id));
    const boneMask = new Uint8Array(SIZE*SIZE), groundTruthMask = new Uint8Array(SIZE*SIZE);
    const pixels = new Uint8ClampedArray(SIZE*SIZE*4);
    const defs=segments(index);
    for(let y=0;y<SIZE;y++) for(let x=0;x<SIZE;x++) {
      const i=y*SIZE+x; let inside=0, edge=0, trab=0;
      for(const b of defs) {
        const dx=x-b.cx,dy=y-b.cy, c=Math.cos(b.angle),s=Math.sin(b.angle),u=dx*c+dy*s,v=-dx*s+dy*c;
        const q=(u/b.rx)**2+(v/b.ry)**2;
        if(q<1) { inside=Math.max(inside,1); edge=Math.max(edge,Math.exp(-(((Math.sqrt(q)-0.91)/0.055)**2))); trab=Math.max(trab,Math.sin(x*.23+Math.sin(y*.11)*2)*Math.sin(y*.31+x*.025)); }
      }
      const fractureD=fissure(index,x,y);
      const fractureRegion=fractureD<1.6 && (index!==3 || (x>108&&x<161));
      if(inside) boneMask[i]=1;
      if(fractureRegion) groundTruthMask[i]=1;
      const noise=(random()-.5)*15;
      const soft=14+7*gaussian(x,y,128,135,110,125);
      let value=soft + inside*(115+edge*65+trab*11) + noise;
      if(fractureRegion) value-=index===1?55:43;
      if(index===3) value+=defs.filter(b=>{const dx=x-b.cx,dy=y-b.cy;return (dx/b.rx)**2+(dy/b.ry)**2<1;}).length>1?12:0;
      value=clamp(value/255,0,1)*255;
      pixels[i*4]=pixels[i*4+1]=pixels[i*4+2]=value; pixels[i*4+3]=255;
    }
    const image = new ImageData(pixels,SIZE,SIZE);
    const inferenceByModel = Object.fromEntries(MODEL_IDS.map(modelId=>{
      const fractureProbMap=new Float32Array(SIZE*SIZE), attentionMap=new Float32Array(SIZE*SIZE);
      for(let y=0;y<SIZE;y++) for(let x=0;x<SIZE;x++) {
        const i=y*SIZE+x, d=fissure(index,x,y), trueCrack=gaussian(d,0,0,0,modelId==='attresunet'?1.45:modelId==='p2_yolov8'?2.9:2,1);
        const cortex=defs.reduce((m,b)=>{const dx=x-b.cx,dy=y-b.cy,c=Math.cos(b.angle),s=Math.sin(b.angle),u=dx*c+dy*s,v=-dx*s+dy*c,q=(u/b.rx)**2+(v/b.ry)**2;return Math.max(m,Math.exp(-(((Math.sqrt(q)-1)/.13)**2)));},0);
        let p=0.006 + 0.018*trueCrack;
        if(modelId==='unet_base') p=0.008+0.012*trueCrack;
        if(modelId==='segformer') p=.035+.22*trueCrack;
        if(modelId==='yolov8_base') p=.012+.48*trueCrack;
        if(modelId==='unet_hybrid') p=.01+.58*trueCrack;
        if(modelId==='p2_yolov8') p=.015+.75*trueCrack;
        if(modelId==='attresunet') p=.008+.86*trueCrack;
        if(index===3 && !groundTruthMask[i] && modelId!=='unet_base') p+=.12*cortex;
        fractureProbMap[i]=clamp(p);
        attentionMap[i]=modelId==='attresunet'?clamp(.04+.56*cortex+.4*trueCrack):0;
      }
      const latency={unet_base:5.46,segformer:2.43,yolov8_base:12.38,unet_hybrid:5.46,attresunet:7.59,p2_yolov8:16.34}[modelId];
      const claheMs=.72, postprocessMs=.38;
      const result: InferenceResult={modelId,latencyBreakdown:{claheMs,inferenceMs:latency,totalMs:claheMs+latency+postprocessMs,postprocessMs},fractureProbMap,boneMask,attentionMap};
      return [modelId,result];
    })) as Record<ModelId,InferenceResult>;
    return {scan,image,groundTruthMask,boneMask,inferenceByModel};
  });
}

export const syntheticScans = generateSampleScans();

export const sampleImageUrls: Record<string, string> = {
  scan_01: '/samples/test_scan_1.jpg',
  scan_02: '/samples/test_scan_2.jpg',
  scan_03: '/samples/test_scan_3.jpg',
  scan_04: '/samples/test_scan_4.jpg',
};

/** Load a real public FracAtlas radiograph into the studio's fixed 256×256 buffer. */
export async function loadSampleRadiograph(scanId: string): Promise<ImageData> {
  const fallback = syntheticScans.find((item) => item.scan.id === scanId)?.image ?? syntheticScans[0].image;
  const url = sampleImageUrls[scanId];
  if (!url) return fallback;
  return new Promise((resolve) => {
    const image = new Image();
    image.onload = () => {
      const canvas = document.createElement('canvas');
      canvas.width = SIZE; canvas.height = SIZE;
      const context = canvas.getContext('2d', { willReadFrequently: true });
      if (!context) { resolve(fallback); return; }
      context.imageSmoothingEnabled = true;
      context.imageSmoothingQuality = 'high';
      context.drawImage(image, 0, 0, SIZE, SIZE);
      resolve(context.getImageData(0, 0, SIZE, SIZE));
    };
    image.onerror = () => resolve(fallback);
    image.crossOrigin = 'anonymous';
    image.src = url;
  });
}
