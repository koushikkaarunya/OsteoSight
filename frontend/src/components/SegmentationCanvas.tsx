import { useEffect, useMemo, useRef, useState } from 'react';
import { Crosshair, Move, RotateCcw, ZoomIn, ZoomOut } from 'lucide-react';
import type { StudioInference } from '../services/apiClient';

interface Props {
  inference: StudioInference; threshold: number; groundTruthMask?: Uint8Array;
  boneOn: boolean; fractureOn: boolean; boneOpacity: number; fractureOpacity: number;
  setBoneOn: (value: boolean) => void; setFractureOn: (value: boolean) => void;
  setBoneOpacity: (value: number) => void; setFractureOpacity: (value: number) => void;
}
const VIEW = 512;
const ZOOMS = [1, 1.5, 2, 3];

export default function SegmentationCanvas({ inference, threshold, groundTruthMask, boneOn, fractureOn, boneOpacity, fractureOpacity, setBoneOn, setFractureOn, setBoneOpacity, setFractureOpacity }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const baseRef = useRef<HTMLCanvasElement | null>(null);
  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  const propsRef = useRef({ inference, threshold, groundTruthMask });
  const [groundTruthOn, setGroundTruthOn] = useState(false);
  const [zoom, setZoom] = useState(1), [pan, setPan] = useState({ x: 0, y: 0 });
  const [hover, setHover] = useState<{x:number;y:number;p:number;label:string;screenX:number;screenY:number} | null>(null);
  const dragRef = useRef<{x:number;y:number;panX:number;panY:number} | null>(null);
  propsRef.current = { inference, threshold, groundTruthMask };

  useEffect(() => {
    const base = document.createElement('canvas'); base.width = 256; base.height = 256;
    base.getContext('2d')!.putImageData(inference.imageData, 0, 0); baseRef.current = base;
    const overlay = document.createElement('canvas'); overlay.width = 256; overlay.height = 256; overlayRef.current = overlay;
  }, [inference.imageData]);

  useEffect(() => {
    const canvas = canvasRef.current; if (!canvas) return;
    const ctx = canvas.getContext('2d', { alpha: false })!;
    canvas.width = VIEW; canvas.height = VIEW;
    let frame = 0;
    const overlayCanvas = overlayRef.current;
    if (!overlayCanvas) return;
    const overlayCtx = overlayCanvas.getContext('2d')!;
    const layer = overlayCtx.createImageData(256, 256), truthLayer = overlayCtx.createImageData(256, 256);
    const truthCanvas = document.createElement('canvas'); truthCanvas.width = 256; truthCanvas.height = 256;
    const truthCtx = truthCanvas.getContext('2d')!;
    const render = () => {
      const current = propsRef.current, result = current.inference;
      if (baseRef.current) {
        layer.data.fill(0); truthLayer.data.fill(0);
        for (let i = 0; i < 256 * 256; i++) {
          const offset = i * 4, prob = result.fractureProbMap[i];
          if (boneOn && result.boneMask[i] === 1) { layer.data[offset] = 56; layer.data[offset + 1] = 189; layer.data[offset + 2] = 248; layer.data[offset + 3] = Math.round(boneOpacity * 255); }
          if (fractureOn && prob >= current.threshold) {
            const x = i % 256, y = Math.floor(i / 256);
            const edge = x === 0 || x === 255 || y === 0 || y === 255 || result.fractureProbMap[i-1] < current.threshold || result.fractureProbMap[i+1] < current.threshold || result.fractureProbMap[i-256] < current.threshold || result.fractureProbMap[i+256] < current.threshold;
            layer.data[offset] = edge ? 255 : 244; layer.data[offset + 1] = edge ? 145 : 63; layer.data[offset + 2] = edge ? 164 : 94; layer.data[offset + 3] = Math.round(fractureOpacity * 255);
          }
          if (groundTruthOn && current.groundTruthMask?.[i]) {
            const x = i % 256, y = Math.floor(i / 256), edge = x === 0 || y === 0 || x === 255 || y === 255 || !current.groundTruthMask[i-1] || !current.groundTruthMask[i+1] || !current.groundTruthMask[i-256] || !current.groundTruthMask[i+256];
            if (edge && ((x + y) % 8 < 5)) { truthLayer.data[offset] = 251; truthLayer.data[offset + 1] = 191; truthLayer.data[offset + 2] = 36; truthLayer.data[offset + 3] = 245; }
          }
        }
        overlayCtx.putImageData(layer, 0, 0); truthCtx.putImageData(truthLayer, 0, 0);
        ctx.fillStyle = '#020617'; ctx.fillRect(0, 0, VIEW, VIEW);
        ctx.save(); ctx.translate(VIEW / 2 + pan.x, VIEW / 2 + pan.y); ctx.scale(zoom, zoom);
        ctx.imageSmoothingEnabled = false; ctx.drawImage(baseRef.current, -128, -128, 256, 256); ctx.drawImage(overlayCanvas, -128, -128, 256, 256);
        if (groundTruthOn) ctx.drawImage(truthCanvas, -128, -128, 256, 256);
        ctx.restore();
      }
      frame = requestAnimationFrame(render);
    };
    frame = requestAnimationFrame(render);
    return () => cancelAnimationFrame(frame);
  }, [boneOn, fractureOn, groundTruthOn, boneOpacity, fractureOpacity, zoom, pan]);

  const zoomIndex = useMemo(() => ZOOMS.indexOf(zoom), [zoom]);
  const inspect = (event: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = event.currentTarget.getBoundingClientRect(), sx = (event.clientX - rect.left) * VIEW / rect.width, sy = (event.clientY - rect.top) * VIEW / rect.height;
    const x = Math.max(0, Math.min(255, Math.floor((sx - VIEW / 2 - pan.x) / zoom + 128))), y = Math.max(0, Math.min(255, Math.floor((sy - VIEW / 2 - pan.y) / zoom + 128)));
    const i = y * 256 + x, p = inference.fractureProbMap[i], label = p >= threshold ? 'C2 Fracture' : inference.boneMask[i] === 1 ? 'C1 Bone' : 'C0 Background';
    setHover({ x, y, p, label, screenX: event.clientX - rect.left, screenY: event.clientY - rect.top });
  };
  return <div className="overflow-hidden rounded-2xl border border-slate-800 bg-slate-900 shadow-2xl shadow-black/20">
    <div className="flex flex-wrap items-center gap-2 border-b border-slate-800 bg-slate-950/60 px-3 py-2 text-xs">
      <Toggle active={boneOn} color="text-sky-300" onClick={() => setBoneOn(!boneOn)}>C1 Bone</Toggle><label className="flex items-center gap-1 text-slate-500">Opacity<input aria-label="Bone opacity" type="range" min="0" max="1" step=".05" value={boneOpacity} onChange={e=>setBoneOpacity(Number(e.target.value))} className="w-16 accent-sky-400"/></label>
      <Toggle active={fractureOn} color="text-rose-300" onClick={() => setFractureOn(!fractureOn)}>C2 Fracture</Toggle><label className="flex items-center gap-1 text-slate-500">Opacity<input aria-label="Fracture opacity" type="range" min="0" max="1" step=".05" value={fractureOpacity} onChange={e=>setFractureOpacity(Number(e.target.value))} className="w-16 accent-rose-400"/></label>
      {groundTruthMask && <Toggle active={groundTruthOn} color="text-amber-300" onClick={() => setGroundTruthOn(!groundTruthOn)}>Ground Truth</Toggle>}
      <span className="ml-auto flex items-center gap-1 text-slate-500"><Move size={13}/> Drag to pan</span>
      <div className="flex items-center rounded-lg border border-slate-800"><button aria-label="Zoom out" className="p-1.5 text-slate-400 hover:text-white" onClick={()=>setZoom(ZOOMS[Math.max(0,zoomIndex-1)])}><ZoomOut size={14}/></button><span className="min-w-10 text-center text-slate-300">{zoom.toFixed(1)}×</span><button aria-label="Zoom in" className="p-1.5 text-slate-400 hover:text-white" onClick={()=>setZoom(ZOOMS[Math.min(ZOOMS.length-1,zoomIndex+1)])}><ZoomIn size={14}/></button></div>
      <button onClick={()=>{setZoom(1);setPan({x:0,y:0})}} className="rounded-lg border border-slate-800 p-1.5 text-slate-400 hover:text-white" title="Reset view"><RotateCcw size={14}/></button>
    </div>
    <div className="relative mx-auto aspect-square w-full max-w-[512px] bg-black">
      <canvas ref={canvasRef} className="h-full w-full touch-none cursor-crosshair" onPointerMove={e=>{inspect(e); if(dragRef.current){setPan({x:dragRef.current.panX+e.clientX-dragRef.current.x,y:dragRef.current.panY+e.clientY-dragRef.current.y})}}} onPointerLeave={()=>setHover(null)} onPointerDown={e=>{if(zoom>1){dragRef.current={x:e.clientX,y:e.clientY,panX:pan.x,panY:pan.y};e.currentTarget.setPointerCapture(e.pointerId)}}} onPointerUp={()=>{dragRef.current=null}} />
      {hover && <div className="pointer-events-none absolute z-10 rounded-lg border border-slate-700 bg-slate-950/95 px-2.5 py-2 text-[11px] shadow-xl" style={{left:Math.min(hover.screenX+12,380),top:Math.max(8,hover.screenY-48)}}><div className="flex items-center gap-1.5 font-semibold text-white"><Crosshair size={12}/>{hover.label}</div><div className="mt-1 text-slate-400">({hover.x}, {hover.y}) · P(fracture) {(hover.p*100).toFixed(2)}%</div></div>}
      <div className="pointer-events-none absolute bottom-3 left-3 rounded-lg border border-slate-700/80 bg-slate-950/80 px-2 py-1 text-[10px] text-slate-400">256 × 256 <span className="px-1">·</span> Crisp nearest-neighbor render</div>
    </div>
  </div>;
}
function Toggle({active,color,onClick,children}:{active:boolean;color:string;onClick:()=>void;children:React.ReactNode}) { return <button onClick={onClick} className={`rounded-lg border px-2.5 py-1.5 font-medium transition ${active?`border-slate-700 bg-slate-800 ${color}`:'border-transparent text-slate-500 hover:text-slate-300'}`}>{children}</button>; }
