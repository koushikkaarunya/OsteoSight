import { lazy, Suspense, useEffect, useState } from 'react';
import { Activity, Bone, FlaskConical, GitCompareArrows, LayoutDashboard, RefreshCw, ShieldAlert } from 'lucide-react';
import DiagnosticStudio from './components/DiagnosticStudio';
const ExplainabilityLab = lazy(() => import('./components/ExplainabilityLab'));
const ParadigmArena = lazy(() => import('./components/ParadigmArena'));
const BenchmarkExplorer = lazy(() => import('./components/BenchmarkExplorer'));
import { WorkspaceProvider, useWorkspace } from './components/WorkspaceContext';
import { checkBackendHealth, type BackendHealth } from './services/apiClient';
import { sampleScans } from './data/benchmarkData';

type WorkspaceTab = 'diagnostic'|'explainability'|'arena'|'benchmark';
const tabs: {id:WorkspaceTab;label:string;icon:typeof Activity}[]=[
  {id:'diagnostic',label:'Diagnostic Studio',icon:LayoutDashboard},
  {id:'explainability',label:'Explainability Lab',icon:FlaskConical},
  {id:'arena',label:'Cross-Paradigm Arena',icon:GitCompareArrows},
  {id:'benchmark',label:'Benchmark & Failure Modes',icon:ShieldAlert}
];
export default function App(){return <WorkspaceProvider><WorkspaceShell/></WorkspaceProvider>}
function WorkspaceShell(){
  const [active,setActive]=useState<WorkspaceTab>('diagnostic');
  const [health,setHealth]=useState<BackendHealth>({online:false,engineMode:'client_offline',loadedModels:[]});
  const {setScan,setCustomFile}=useWorkspace();
  const refresh=async()=>setHealth(await checkBackendHealth());
  useEffect(()=>{void refresh()},[]);
  const healthLabel=health.engineMode==='onnx'?'FastAPI + ONNX Connected':health.online?'FastAPI Fallback Mode':'Client Edge Engine';
  const healthColor=health.engineMode==='onnx'?'text-emerald-300 bg-emerald-400/10 border-emerald-400/20':health.online?'text-amber-300 bg-amber-400/10 border-amber-400/20':'text-sky-300 bg-sky-400/10 border-sky-400/20';
  const loadEdgeCase=()=>{setCustomFile(undefined);setScan(sampleScans[3]);setActive('diagnostic')};
  return <main className="min-h-screen bg-slate-950 text-slate-100">
    <header className="sticky top-0 z-30 border-b border-slate-800/90 bg-slate-950/95 backdrop-blur-xl"><div className="flex min-h-[68px] flex-wrap items-center justify-between gap-4 px-4 py-3 xl:px-6"><div className="flex items-center gap-3"><div className="rounded-xl border border-cyan-300/20 bg-cyan-300/10 p-2.5 text-cyan-300"><Bone size={21}/></div><div><div className="flex items-center gap-2"><h1 className="text-base font-bold tracking-tight">OsteoSight</h1><span className="rounded bg-slate-800 px-1.5 py-0.5 text-[8px] font-bold uppercase tracking-wider text-slate-400">Research</span></div><p className="mt-0.5 text-[10px] text-slate-500">3-Class Musculoskeletal X-Ray Segmentation Studio</p></div></div><div className="flex items-center gap-2"><span className={`hidden items-center gap-1.5 rounded-full border px-2.5 py-1.5 text-[10px] font-semibold sm:flex ${healthColor}`}><span className="h-1.5 w-1.5 rounded-full bg-current"/>{healthLabel}</span><button onClick={()=>void refresh()} title="Refresh backend health" className="rounded-lg border border-slate-800 p-2 text-slate-400 hover:text-white"><RefreshCw size={14}/></button></div></div>
      <nav className="flex gap-1 overflow-x-auto px-4 xl:px-6">{tabs.map((tab,index)=>{const Icon=tab.icon;return <button key={tab.id} onClick={()=>setActive(tab.id)} className={`flex shrink-0 items-center gap-2 border-b-2 px-3 py-2.5 text-[11px] font-medium transition ${active===tab.id?'border-cyan-300 text-cyan-200':'border-transparent text-slate-500 hover:text-slate-300'}`}><Icon size={14}/><span className="text-[9px] text-slate-600">{index+1}.</span>{tab.label}</button>})}</nav></header>
    {active==='diagnostic'?<DiagnosticStudio/>:<Suspense fallback={<section className="grid min-h-[65vh] place-items-center text-xs text-slate-500">Loading workspace…</section>}>{active==='explainability'?<ExplainabilityLab/>:active==='arena'?<ParadigmArena/>:<BenchmarkExplorer onLoadEdgeCase={loadEdgeCase}/>}</Suspense>}
    <footer className="border-t border-slate-900 px-6 py-4 text-center text-[9px] tracking-wide text-slate-600">OSTEOSIGHT RESEARCH INTERFACE <span className="px-2 text-slate-800">·</span> FRACTURE SEGMENTATION SUPPORTS CLINICAL REVIEW; IT DOES NOT REPLACE CLINICIAN JUDGMENT</footer>
  </main>;
}
