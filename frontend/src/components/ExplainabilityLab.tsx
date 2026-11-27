import { useEffect, useMemo, useRef, useState } from 'react';
import { Activity, Aperture, BrainCircuit, SlidersHorizontal } from 'lucide-react';
import { runSegmentationInference, type StudioInference } from '../services/apiClient';
import { loadSampleRadiograph } from '../utils/sampleEngine';
import { applyClientClahe } from '../utils/claheClient';
import { useWorkspace } from './WorkspaceContext';

export default function ExplainabilityLab(){
  const {scan,customFile}=useWorkspace();
  const [raw,setRaw]=useState<ImageData>(); const [attentionInference,setAttentionInference]=useState<StudioInference>();
  const [clip,setClip]=useState(2); const [grid,setGrid]=useState(8); const [wipe,setWipe]=useState(52); const [heatOpacity,setHeatOpacity]=useState(.62); const [loading,setLoading]=useState(false);
  const wipeRef=useRef<HTMLCanvasElement>(null); const heatRef=useRef<HTMLCanvasElement>(null);
  const enhanced=useMemo(()=>raw?applyClientClahe(raw,clip,grid):undefined,[raw,clip,grid]);
  useEffect(()=>{
    let active=true;
    const load=async()=>{
      if(customFile){const bitmap=await createImageBitmap(customFile);const canvas=document.createElement('canvas');canvas.width=256;canvas.height=256;const ctx=canvas.getContext('2d')!;ctx.drawImage(bitmap,0,0,256,256);bitmap.close();if(active)setRaw(ctx.getImageData(0,0,256,256));}
      else {const imageData=await loadSampleRadiograph(scan.id);if(active)setRaw(imageData);}
    };
    void load(); return()=>{active=false};
  },[scan,customFile]);
  useEffect(()=>{
    let active=true;setLoading(true);
    runSegmentationInference({scan:customFile?undefined:scan,customFile,modelId:'attresunet'}).then(result=>{if(active)setAttentionInference(result)}).finally(()=>{if(active)setLoading(false)});
    return()=>{active=false};
  },[scan,customFile]);
  useEffect(()=>{
    const canvas=wipeRef.current;if(!canvas||!raw||!enhanced)return;canvas.width=512;canvas.height=512;const ctx=canvas.getContext('2d')!;
    const source=document.createElement('canvas');source.width=256;source.height=256;source.getContext('2d')!.putImageData(raw,0,0);
    const after=document.createElement('canvas');after.width=256;after.height=256;after.getContext('2d')!.putImageData(enhanced,0,0);
    ctx.imageSmoothingEnabled=false;ctx.drawImage(source,0,0,512,512);ctx.save();ctx.beginPath();ctx.rect(0,0,512*wipe/100,512);ctx.clip();ctx.drawImage(after,0,0,512,512);ctx.restore();
    ctx.fillStyle='rgba(2,6,23,.85)';ctx.fillRect(512*wipe/100-1,0,2,512);ctx.fillStyle='#67e8f9';ctx.beginPath();ctx.arc(512*wipe/100,256,13,0,Math.PI*2);ctx.fill();ctx.fillStyle='#082f49';ctx.beginPath();ctx.moveTo(512*wipe/100-3,256);ctx.lineTo(512*wipe/100+3,251);ctx.lineTo(512*wipe/100+3,261);ctx.fill();
  },[raw,enhanced,wipe]);
  useEffect(()=>{
    const canvas=heatRef.current;if(!canvas||!raw||!attentionInference)return;canvas.width=512;canvas.height=512;const ctx=canvas.getContext('2d')!;
    const base=document.createElement('canvas');base.width=256;base.height=256;base.getContext('2d')!.putImageData(raw,0,0);ctx.imageSmoothingEnabled=false;ctx.drawImage(base,0,0,512,512);
    const heat=new ImageData(256,256);
    for(let i=0;i<65536;i++){const value=Math.max(0,Math.min(1,attentionInference.attentionMap[i]));const color=inferno(value);const p=i*4;heat.data[p]=color[0];heat.data[p+1]=color[1];heat.data[p+2]=color[2];heat.data[p+3]=Math.round(heatOpacity*255);}
    const heatCanvas=document.createElement('canvas');heatCanvas.width=256;heatCanvas.height=256;heatCanvas.getContext('2d')!.putImageData(heat,0,0);ctx.drawImage(heatCanvas,0,0,512,512);
  },[raw,attentionInference,heatOpacity]);
  const setPreset=(v:number)=>setClip(v);
  return <main className="mx-auto max-w-[1500px] space-y-5 px-4 py-6 xl:px-6">
    <div className="flex flex-wrap items-end justify-between gap-3"><div><p className="text-[10px] font-bold uppercase tracking-[.2em] text-cyan-300">Workspace 02 · Feature attribution</p><h2 className="mt-1 text-2xl font-semibold">Preprocessing & Explainability Lab</h2><p className="mt-1 text-xs text-slate-500">Active radiograph: {customFile?.name??scan.title}</p></div><div className="rounded-xl border border-slate-800 bg-slate-900 px-3 py-2 text-[10px] text-slate-400">Local CLAHE · {loading?'refreshing attention map':'AttResUNet spatial gate'}</div></div>
    <div className="grid gap-5 xl:grid-cols-[1fr_340px]"><section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4"><div className="flex flex-wrap items-center justify-between gap-3"><div><h3 className="text-sm font-semibold">CLAHE before / after wipe</h3><p className="mt-1 text-[10px] text-slate-500">Drag the divider to inspect local contrast enhancement</p></div><div className="flex gap-1.5">{[['Subtle',1.5],['Optimal Clinical',2],['Over-Clipped Noise Demo',4.5]].map(([name,value])=><button key={String(name)} onClick={()=>setPreset(Number(value))} className={`rounded-lg border px-2.5 py-1.5 text-[10px] ${clip===value?'border-cyan-400/30 bg-cyan-400/10 text-cyan-200':'border-slate-700 text-slate-400 hover:text-white'}`}>{name} {Number(value).toFixed(1)}</button>)}</div></div>
      <div className="relative mx-auto mt-4 aspect-square w-full max-w-[640px] overflow-hidden rounded-xl border border-slate-800 bg-black"><canvas ref={wipeRef} className="h-full w-full"/><input aria-label="Before after image wipe" type="range" min="0" max="100" value={wipe} onChange={e=>setWipe(Number(e.target.value))} className="absolute inset-x-0 top-1/2 h-8 w-full -translate-y-1/2 cursor-ew-resize opacity-0"/><div className="pointer-events-none absolute left-3 top-3 rounded-md bg-slate-950/80 px-2 py-1 text-[10px] font-semibold text-cyan-200">AFTER · CLAHE</div><div className="pointer-events-none absolute right-3 top-3 rounded-md bg-slate-950/80 px-2 py-1 text-[10px] font-semibold text-slate-300">BEFORE · RAW</div></div>
      <div className="mt-4 grid gap-4 sm:grid-cols-2"><label className="text-[10px] text-slate-400">Clip limit <span className="ml-1 font-mono text-cyan-200">{clip.toFixed(1)}</span><input type="range" min="1" max="5" step=".1" value={clip} onChange={e=>setClip(Number(e.target.value))} className="mt-2 w-full accent-cyan-400"/></label><label className="text-[10px] text-slate-400">Tile grid size <select value={grid} onChange={e=>setGrid(Number(e.target.value))} className="ml-2 rounded border border-slate-700 bg-slate-950 px-2 py-1 text-slate-200">{[4,8,16].map(v=><option key={v}>{v}</option>)}</select><span className="ml-2">{grid} × {grid}</span></label></div>
    </section>
    <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4"><div className="flex items-center justify-between"><div><h3 className="text-sm font-semibold">Attention Gate spatial weights</h3><p className="mt-1 text-[10px] text-slate-500">α coefficients from skip-connection gating</p></div><Aperture size={18} className="text-amber-300"/></div><div className="mt-4 overflow-hidden rounded-xl border border-slate-800 bg-black"><canvas ref={heatRef} className="aspect-square w-full"/></div><div className="mt-3 flex items-center justify-between text-[9px] font-mono text-slate-500"><span>0.0 · Suppressed</span><div className="h-2 flex-1 mx-3 rounded-full bg-gradient-to-r from-[#160b39] via-[#087f8c] via-60% to-[#ffd166]"/><span>1.0 · Attended</span></div><label className="mt-4 block text-[10px] text-slate-400">Heatmap opacity <span className="ml-1 font-mono">{Math.round(heatOpacity*100)}%</span><input type="range" min="0" max="1" step=".05" value={heatOpacity} onChange={e=>setHeatOpacity(Number(e.target.value))} className="mt-2 w-full accent-amber-400"/></label><div className="mt-4 rounded-xl border border-amber-500/15 bg-amber-400/[.04] p-3"><div className="flex items-center gap-2 text-[10px] font-semibold text-amber-200"><BrainCircuit size={14}/>Gate behavior</div><p className="mt-2 text-[10px] leading-5 text-slate-400">Additive gating computes <span className="font-mono text-slate-300">α = σ₂(ψᵀ(σ₁(Wₓx + Wgg + bg)) + bψ)</span>. High α preserves cortical features; low α suppresses trabecular and soft-tissue clutter before skip concatenation.</p></div></section></div>
    <div className="flex items-center gap-2 rounded-xl border border-slate-800 bg-slate-900/40 px-4 py-3 text-[10px] text-slate-500"><SlidersHorizontal size={14} className="text-cyan-300"/>CLAHE computed locally in the browser; contrast changes never trigger a network inference request.<span className="ml-auto hidden items-center gap-1 sm:flex"><Activity size={12}/>Rendered at 256 × 256</span></div>
  </main>;
}
function inferno(v:number):[number,number,number]{
  const stops:[[number,number,number],[number,number,number]][]=[[[22,11,57],[25,7,71]],[[25,7,71],[18,107,119]],[[18,107,119],[239,140,48]],[[239,140,48],[255,222,93]]];
  const segment=Math.min(3,Math.floor(v*4)),fraction=v*4-segment,a=stops[segment][0],b=stops[segment][1];return [0,1,2].map(i=>Math.round(a[i]+(b[i]-a[i])*fraction)) as [number,number,number];
}
