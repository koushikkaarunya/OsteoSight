import { createContext, useContext, useState, type Dispatch, type PropsWithChildren, type SetStateAction } from 'react';
import { sampleScans } from '../data/benchmarkData';
import type { ModelId, SampleScan } from '../types/segmentation';
import type { StudioInference } from '../services/apiClient';

interface WorkspaceState {
  scan: SampleScan; setScan: Dispatch<SetStateAction<SampleScan>>;
  customFile?: File; setCustomFile: Dispatch<SetStateAction<File | undefined>>;
  modelId: ModelId; setModelId: Dispatch<SetStateAction<ModelId>>;
  inference?: StudioInference; setInference: Dispatch<SetStateAction<StudioInference | undefined>>;
}
const WorkspaceContext = createContext<WorkspaceState | null>(null);
export function WorkspaceProvider({ children }: PropsWithChildren) {
  const [scan, setScan] = useState(sampleScans[0]);
  const [customFile, setCustomFile] = useState<File>();
  const [modelId, setModelId] = useState<ModelId>('attresunet');
  const [inference, setInference] = useState<StudioInference>();
  return <WorkspaceContext.Provider value={{scan,setScan,customFile,setCustomFile,modelId,setModelId,inference,setInference}}>{children}</WorkspaceContext.Provider>;
}
export function useWorkspace() {
  const state = useContext(WorkspaceContext);
  if (!state) throw new Error('WorkspaceProvider is missing');
  return state;
}
