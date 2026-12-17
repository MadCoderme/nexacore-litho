import type {
  BuiltinDesignItem,
  CadMetadata,
  CompareRow,
  MachineEntry,
  MachineProfile,
  PrintabilityResponse,
  StopResponse,
  UploadInspectResult,
} from '../types/litho';

async function parseJsonOrThrow<T>(res: Response): Promise<T> {
  const txt = await res.text();
  const data = txt ? JSON.parse(txt) : {};
  if (!res.ok) {
    throw new Error(data?.error || `Request failed (${res.status})`);
  }
  return data as T;
}

export async function fetchMachines(): Promise<MachineEntry[]> {
  const res = await fetch('/api/machines');
  const data = await parseJsonOrThrow<{ machines: MachineEntry[] }>(res);
  return data.machines;
}

export async function buildCustomMachine(basePresetId: string, overrides: Record<string, unknown>): Promise<MachineEntry> {
  const res = await fetch('/api/machines/custom', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ base_preset_id: basePresetId, overrides }),
  });
  return parseJsonOrThrow<MachineEntry>(res);
}

export async function fetchDesigns(): Promise<BuiltinDesignItem[]> {
  const res = await fetch('/api/designs');
  const data = await parseJsonOrThrow<{ designs: BuiltinDesignItem[] }>(res);
  return data.designs;
}

export async function fetchCadBundle(
  profile: MachineProfile,
  includeHood: boolean
): Promise<{ glbBuffer: ArrayBuffer; metadata: CadMetadata }> {
  if (profile.preset_id === 'custom') {
    const [glbRes, metaRes] = await Promise.all([
      fetch('/api/cad/custom/model.glb', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ profile, include_hood: includeHood }),
      }),
      fetch('/api/cad/custom/model.glb?format=meta', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ profile, include_hood: includeHood }),
      }),
    ]);
    if (!glbRes.ok) {
      throw new Error('Failed to load custom 3D CAD geometry');
    }
    const [glbBuffer, metadata] = await Promise.all([
      glbRes.arrayBuffer(),
      parseJsonOrThrow<CadMetadata>(metaRes),
    ]);
    return { glbBuffer, metadata };
  }

  const q = `?include_hood=${includeHood ? 'true' : 'false'}`;
  const [glbRes, metaRes] = await Promise.all([
    fetch(`/api/cad/${profile.preset_id}/model.glb${q}`),
    fetch(`/api/cad/${profile.preset_id}/metadata${q}`),
  ]);
  if (!glbRes.ok) {
    throw new Error('Failed to load 3D CAD geometry');
  }
  const [glbBuffer, metadata] = await Promise.all([
    glbRes.arrayBuffer(),
    parseJsonOrThrow<CadMetadata>(metaRes),
  ]);
  return { glbBuffer, metadata };
}

export async function inspectUploadedDesign(file: File): Promise<UploadInspectResult> {
  const fd = new FormData();
  fd.append('file', file);
  const res = await fetch('/api/designs/inspect-upload', { method: 'POST', body: fd });
  return parseJsonOrThrow<UploadInspectResult>(res);
}

export interface SimulatePrintabilityParams {
  profile: MachineProfile;
  designName: string;
  uploadFile?: File | null;
  cellName?: string;
  layerFilter?: [number, number] | null;
  roiCenterUm?: [number, number] | null;
  windowWidthUm?: number;
  threshold?: number;
  invertPolarity?: boolean;
  sourceMode?: string;
  defocusNm?: number;
  runDilt?: boolean;
  diltIters?: number;
  barcEnabled?: boolean;
  substrateName?: string;
}

export async function simulatePrintability(params: SimulatePrintabilityParams): Promise<PrintabilityResponse> {
  const payload = {
    profile: params.profile,
    design_name: params.designName,
    cell_name: params.cellName,
    layer_filter: params.layerFilter ?? null,
    roi_center_um: params.roiCenterUm ?? null,
    window_width_um: params.windowWidthUm ?? 2.0,
    threshold: params.threshold ?? 0.5,
    invert_polarity: Boolean(params.invertPolarity),
    source_mode: params.sourceMode ?? 'Auto',
    defocus_nm: params.defocusNm ?? 0.0,
    run_dilt: params.runDilt ?? true,
    dilt_iters: params.diltIters ?? 65,
    barc_enabled: params.barcEnabled ?? true,
    substrate_name: params.substrateName ?? 'Bare Silicon',
  };

  if (params.uploadFile) {
    const fd = new FormData();
    fd.append('file', params.uploadFile);
    fd.append('payload', JSON.stringify(payload));
    const res = await fetch('/api/simulate/printability', { method: 'POST', body: fd });
    return parseJsonOrThrow<PrintabilityResponse>(res);
  }

  const res = await fetch('/api/simulate/printability', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<PrintabilityResponse>(res);
}

export async function compareDesignAllMachines(
  designName: string,
  uploadFile?: File | null,
  options?: {
    cellName?: string;
    layerFilter?: [number, number] | null;
    roiCenterUm?: [number, number] | null;
    windowWidthUm?: number;
    threshold?: number;
    invertPolarity?: boolean;
  }
): Promise<{ design_name: string; cached: boolean; rows: CompareRow[] }> {
  const payload = {
    design_name: designName,
    cell_name: options?.cellName,
    layer_filter: options?.layerFilter ?? null,
    roi_center_um: options?.roiCenterUm ?? null,
    window_width_um: options?.windowWidthUm ?? 2.0,
    threshold: options?.threshold ?? 0.5,
    invert_polarity: Boolean(options?.invertPolarity),
  };
  if (uploadFile) {
    const fd = new FormData();
    fd.append('file', uploadFile);
    fd.append('payload', JSON.stringify(payload));
    const res = await fetch('/api/simulate/compare-all', { method: 'POST', body: fd });
    return parseJsonOrThrow(res);
  }
  const res = await fetch('/api/simulate/compare-all', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow(res);
}

export async function simulateStopCrashTest(params: {
  profile: MachineProfile;
  designName: string;
  auditId?: string | null;
  scenarioName: string;
  bridgeMaterial?: string;
  coldplatesOn?: boolean;
  isolatorsOn?: boolean;
  remoteLaserOn?: boolean;
  autofocusMode?: string;
  floorClass?: string;
  soakTimeHr?: number;
  fiducialRecalOn?: boolean;
}): Promise<StopResponse> {
  const res = await fetch('/api/simulate/stop', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      profile: params.profile,
      design_name: params.designName,
      audit_id: params.auditId ?? null,
      scenario_name: params.scenarioName,
      bridge_material: params.bridgeMaterial,
      coldplates_on: params.coldplatesOn,
      isolators_on: params.isolatorsOn,
      remote_laser_on: params.remoteLaserOn,
      autofocus_mode: params.autofocusMode,
      floor_class: params.floorClass,
      soak_time_hr: params.soakTimeHr,
      fiducial_recal_on: params.fiducialRecalOn,
    }),
  });
  return parseJsonOrThrow<StopResponse>(res);
}

export async function exportVideoAsMp4(videoBlob: Blob, filename: string): Promise<Blob> {
  const fd = new FormData();
  fd.append('video', videoBlob, filename.endsWith('.mp4') ? 'recording.webm' : filename);
  fd.append('filename', filename);
  const res = await fetch('/api/export/mp4', { method: 'POST', body: fd });
  if (!res.ok) {
    const txt = await res.text();
    let msg = `MP4 export failed (${res.status})`;
    try {
      const parsed = JSON.parse(txt);
      if (parsed?.error) msg = parsed.error;
    } catch {
      if (txt) msg = txt;
    }
    throw new Error(msg);
  }
  return res.blob();
}
