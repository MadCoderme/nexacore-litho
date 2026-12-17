import React, { useState } from 'react';
import {
  Activity,
  BarChart3,
  Box,
  Download,
  FileCode2,
  FlaskConical,
  ShieldAlert,
  SlidersHorizontal,
  X,
} from 'lucide-react';
import type {
  CadMetadata,
  CompareRow,
  MachineEntry,
  PrintabilityResponse,
  StopResponse,
} from '../types/litho';

interface EngineeringDrawerProps {
  open: boolean;
  onClose: () => void;
  machine: MachineEntry | null;
  cadMeta: CadMetadata | null;
  audit: PrintabilityResponse | null;
  sourceMode: string;
  onSourceModeChange: (v: string) => void;
  defocusNm: number;
  onDefocusChange: (v: number) => void;
  diltIters: number;
  onDiltItersChange: (v: number) => void;
  barcEnabled: boolean;
  onBarcEnabledChange: (v: boolean) => void;
  substrate: string;
  onSubstrateChange: (v: string) => void;
  onReRunAudit: () => void;
  isSimulating: boolean;
  compareRows: CompareRow[] | null;
  comparingAll: boolean;
  onCompareAll: () => void;
  stopResult: StopResponse | null;
  runningStop: boolean;
  onRunStop: (opts: {
    scenarioName: string;
    bridgeMaterial?: string;
    coldplatesOn?: boolean;
    isolatorsOn?: boolean;
    remoteLaserOn?: boolean;
    autofocusMode?: string;
    floorClass?: string;
    soakTimeHr?: number;
    fiducialRecalOn?: boolean;
  }) => void;
  explodePct: number;
  onExplodeChange: (v: number) => void;
  cutaway: boolean;
  onCutawayChange: (v: boolean) => void;
  xray: boolean;
  onXrayChange: (v: boolean) => void;
  includeHood: boolean;
  onIncludeHoodChange: (v: boolean) => void;
  hiddenSubsystems: string[];
  onToggleSubsystem: (sub: string) => void;
}

const STOP_SCENARIOS = [
  { name: 'Recommended Baseline', badge: 'Nominal Spec' },
  { name: 'Aluminum Budget Frame', badge: 'Al-6061 Stress' },
  { name: 'No Isolators (Workshop VC-A)', badge: 'Vib Stress' },
  { name: 'Thermal Runaway (No Coldplates, 8 hr)', badge: '8h Soak' },
];

export const EngineeringDrawer: React.FC<EngineeringDrawerProps> = ({
  open,
  onClose,
  machine,
  cadMeta,
  audit,
  sourceMode,
  onSourceModeChange,
  defocusNm,
  onDefocusChange,
  diltIters,
  onDiltItersChange,
  barcEnabled,
  onBarcEnabledChange,
  substrate,
  onSubstrateChange,
  onReRunAudit,
  isSimulating,
  compareRows,
  comparingAll,
  onCompareAll,
  stopResult,
  runningStop,
  onRunStop,
  explodePct,
  onExplodeChange,
  cutaway,
  onCutawayChange,
  xray,
  onXrayChange,
  includeHood,
  onIncludeHoodChange,
  hiddenSubsystems,
  onToggleSubsystem,
}) => {
  const [tab, setTab] = useState<'litho' | 'stop' | 'cad'>('litho');
  const [stopScenario, setStopScenario] = useState<string>('Recommended Baseline');
  const [stopBridge, setStopBridge] = useState<string>('Invar-36');
  const [stopFloor, setStopFloor] = useState<string>('VC-C');
  const [stopSoak, setStopSoak] = useState<number>(4.0);
  const [stopCold, setStopCold] = useState<boolean>(true);
  const [stopIso, setStopIso] = useState<boolean>(true);
  const [stopAf, setStopAf] = useState<string>('3-Axis (Z, Rx, Ry)');
  const [stopRecal, setStopRecal] = useState<boolean>(true);

  if (!open) return null;

  const badgeCls = (status?: string) =>
    status === 'PASS'
      ? 'text-emerald-700 dark:text-emerald-300 bg-emerald-500/12 border-emerald-500/35'
      : status === 'MARGINAL'
      ? 'text-amber-700 dark:text-amber-300 bg-amber-500/12 border-amber-500/35'
      : 'text-red-700 dark:text-red-300 bg-red-500/12 border-red-500/35';

  const triggerStopPreset = (scName: string) => {
    setStopScenario(scName);
    const p = machine?.profile;
    let b = p?.bridge_material || 'Invar-36';
    let cold = p?.has_coldplates ?? true;
    let iso = p?.has_isolators ?? true;
    let rem = p?.has_remote_laser ?? true;
    let flr = 'VC-C';
    let soak = 4.0;
    let recal = true;
    if (scName === 'Aluminum Budget Frame') {
      b = 'Al-6061';
      cold = false;
      recal = false;
    } else if (scName === 'No Isolators (Workshop VC-A)') {
      iso = false;
      flr = 'Noisy';
    } else if (scName === 'Thermal Runaway (No Coldplates, 8 hr)') {
      cold = false;
      rem = false;
      soak = 8.0;
      recal = false;
    }
    setStopBridge(b);
    setStopCold(cold);
    setStopIso(iso);
    setStopFloor(flr);
    setStopSoak(soak);
    setStopRecal(recal);
    onRunStop({
      scenarioName: scName,
      bridgeMaterial: b,
      coldplatesOn: cold,
      isolatorsOn: iso,
      remoteLaserOn: rem,
      autofocusMode: p?.autofocus_mode || '3-Axis (Z, Rx, Ry)',
      floorClass: flr,
      soakTimeHr: soak,
      fiducialRecalOn: recal,
    });
  };

  const renderSvgCurve = (xs: number[], ys: number[], color: string, label: string) => {
    if (!xs.length || xs.length !== ys.length) return null;
    const W = 320;
    const H = 105;
    const xmin = Math.min(...xs);
    const xmax = Math.max(...xs) || 1;
    const ymin = Math.min(...ys, 0);
    const ymax = Math.max(...ys, 1e-6);
    const pts = xs
      .map((x, i) => {
        const px = 12 + ((x - xmin) / Math.max(1e-6, xmax - xmin)) * (W - 24);
        const py = H - 14 - ((ys[i] - ymin) / Math.max(1e-6, ymax - ymin)) * (H - 26);
        return `${px.toFixed(1)},${py.toFixed(1)}`;
      })
      .join(' ');
    return (
      <div className="rounded-lg surface-subtle p-2.5">
        <div className="flex justify-between text-[10px] text-muted mb-1">
          <span>{label}</span>
          <span className="font-mono text-main">
            min {Math.min(...ys).toFixed(2)} / max {Math.max(...ys).toFixed(2)}
          </span>
        </div>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-24 overflow-visible">
          <polyline fill="none" stroke={color} strokeWidth="2.2" points={pts} />
        </svg>
      </div>
    );
  };

  const subsystems = cadMeta ? Array.from(new Set(cadMeta.parts.map((p) => p.subsystem))) : [];
  const exportPresetId =
    machine && machine.profile.preset_id !== 'custom' ? machine.profile.preset_id : 'flagship_b2_266';

  return (
    <aside className="fixed top-14 right-3 bottom-24 z-30 w-[440px] max-w-[94vw] hud-glass rounded-2xl flex flex-col overflow-hidden">
      <div className="flex items-center justify-between px-4 py-3 border-b border-hairline">
        <div className="flex items-center gap-2">
          <SlidersHorizontal className="h-4 w-4 text-sky-600" />
          <span className="text-xs font-semibold uppercase tracking-wider text-main">
            Engineering Inspector
          </span>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="rounded-lg p-1 text-muted hover:bg-slate-500/10 hover:text-main transition"
          aria-label="Close inspector"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Tab Switcher */}
      <div className="grid grid-cols-3 gap-1 p-2 border-b border-hairline surface-subtle text-[11px]">
        <button
          type="button"
          onClick={() => setTab('litho')}
          className={`flex items-center justify-center gap-1.5 rounded-lg py-1.5 font-medium transition ${
            tab === 'litho' ? 'surface-card shadow-xs text-sky-600 dark:text-sky-300' : 'text-muted hover:text-main'
          }`}
        >
          <FlaskConical className="h-3.5 w-3.5" />
          Litho &amp; DILT
        </button>
        <button
          type="button"
          onClick={() => setTab('stop')}
          className={`flex items-center justify-center gap-1.5 rounded-lg py-1.5 font-medium transition ${
            tab === 'stop' ? 'surface-card shadow-xs text-sky-600 dark:text-sky-300' : 'text-muted hover:text-main'
          }`}
        >
          <Activity className="h-3.5 w-3.5" />
          STOP Test
        </button>
        <button
          type="button"
          onClick={() => setTab('cad')}
          className={`flex items-center justify-center gap-1.5 rounded-lg py-1.5 font-medium transition ${
            tab === 'cad' ? 'surface-card shadow-xs text-sky-600 dark:text-sky-300' : 'text-muted hover:text-main'
          }`}
        >
          <Box className="h-3.5 w-3.5" />
          CAD &amp; BOM
        </button>
      </div>

      <div className="flex-1 overflow-y-auto custom-scrollbar p-4 space-y-4">
        {tab === 'litho' && (
          <>
            <div className="rounded-xl surface-subtle p-3 space-y-2.5 text-xs">
              <div className="font-semibold text-main">Optical &amp; Resist Controls</div>
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-[10px] text-muted mb-1">Illumination Pupil</label>
                  <select
                    value={sourceMode}
                    onChange={(e) => onSourceModeChange(e.target.value)}
                    className="w-full rounded-lg surface-input px-2 py-1.5 text-xs"
                  >
                    {['Auto', 'Quasar', 'Annular', 'Cross-Quad', 'X-Dipole', 'Y-Dipole', 'Conventional'].map((s) => (
                      <option key={s} value={s}>
                        {s}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="block text-[10px] text-muted mb-1">Wafer Substrate</label>
                  <select
                    value={substrate}
                    onChange={(e) => onSubstrateChange(e.target.value)}
                    className="w-full rounded-lg surface-input px-2 py-1.5 text-xs"
                  >
                    {['Bare Silicon', 'SiO2 (100 nm) on Si', 'Aluminum', 'GaN'].map((s) => (
                      <option key={s} value={s}>
                        {s}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div>
                <div className="flex justify-between text-[11px] text-muted">
                  <span>Defocus Offset</span>
                  <span className="font-mono text-main">{defocusNm} nm</span>
                </div>
                <input
                  type="range"
                  min={-300}
                  max={300}
                  step={20}
                  value={defocusNm}
                  onChange={(e) => onDefocusChange(Number(e.target.value))}
                  className="w-full"
                />
              </div>

              <div>
                <div className="flex justify-between text-[11px] text-muted">
                  <span>AI DILT Adam Iterations (Cap 100)</span>
                  <span className="font-mono text-main">{diltIters}</span>
                </div>
                <input
                  type="range"
                  min={15}
                  max={100}
                  step={5}
                  value={diltIters}
                  onChange={(e) => onDiltItersChange(Number(e.target.value))}
                  className="w-full"
                />
              </div>

              <div className="flex items-center justify-between pt-1">
                <label className="flex items-center gap-2 text-xs text-sub">
                  <input
                    type="checkbox"
                    checked={barcEnabled}
                    onChange={(e) => onBarcEnabledChange(e.target.checked)}
                  />
                  Enable BARC Coating
                </label>
                <button
                  type="button"
                  disabled={isSimulating}
                  onClick={onReRunAudit}
                  className="rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-sky-500 transition disabled:opacity-50"
                >
                  {isSimulating ? 'Running...' : 'Re-Run Audit'}
                </button>
              </div>
            </div>

            {audit && (
              <>
                <div className="grid grid-cols-2 gap-2 text-[11px]">
                  <div className="rounded-lg surface-subtle p-2">
                    <div className="text-muted mb-1">Target Design</div>
                    <img src={`data:image/png;base64,${audit.images.target_mask_png}`} alt="Target" className="w-full rounded" />
                  </div>
                  <div className="rounded-lg surface-subtle p-2">
                    <div className="text-muted mb-1">Raw SEM ({audit.summary.raw_epe_nm.toFixed(1)} nm)</div>
                    <img src={`data:image/png;base64,${audit.images.raw_sem_png}`} alt="Raw SEM" className="w-full rounded" />
                  </div>
                  {audit.images.dilt_mask_png && (
                    <div className="rounded-lg surface-subtle p-2">
                      <div className="text-muted mb-1">AI DILT Mask</div>
                      <img src={`data:image/png;base64,${audit.images.dilt_mask_png}`} alt="DILT Mask" className="w-full rounded" />
                    </div>
                  )}
                  {audit.images.dilt_sem_png && (
                    <div className="rounded-lg surface-subtle p-2">
                      <div className="text-sky-600 dark:text-sky-300 font-medium mb-1">
                        Post-DILT SEM ({audit.summary.post_dilt_epe_nm?.toFixed(2)} nm)
                      </div>
                      <img src={`data:image/png;base64,${audit.images.dilt_sem_png}`} alt="DILT SEM" className="w-full rounded" />
                    </div>
                  )}
                </div>

                <div className="grid grid-cols-2 gap-2 text-[11px] font-mono tabular-nums">
                  <div className={`rounded-lg border px-2.5 py-2 ${badgeCls(audit.gate_statuses.contrast)}`}>
                    <div className="text-[10px] opacity-80">Contrast</div>
                    <div className="font-semibold">{audit.summary.aerial_contrast.toFixed(3)}</div>
                  </div>
                  <div className={`rounded-lg border px-2.5 py-2 ${badgeCls(audit.gate_statuses.barc_reflectivity)}`}>
                    <div className="text-[10px] opacity-80">BARC R_sub (d={audit.barc_thickness_used_nm} nm)</div>
                    <div className="font-semibold">{audit.summary.barc_reflectivity_pct.toFixed(2)}%</div>
                  </div>
                </div>

                {audit.barc_curve &&
                  renderSvgCurve(
                    audit.barc_curve.thickness_nm,
                    audit.barc_curve.reflectivity_pct,
                    '#0284c7',
                    'BARC Reflectivity R_sub (%) vs Thickness (0–160 nm)'
                  )}

                {audit.loss_history.length > 0 &&
                  renderSvgCurve(
                    audit.loss_history.map((_, i) => i + 1),
                    audit.loss_history,
                    '#10b981',
                    'PyTorch AI DILT Gradient Loss'
                  )}

                <div className="grid grid-cols-2 gap-2">
                  {[
                    ['md', 'Report (.MD)'],
                    ['html', 'Report (.HTML)'],
                    ['gds', 'Repaired (.GDS)'],
                    ['sem', 'SEM Image (.PNG)'],
                  ].map(([kind, label]) => (
                    <a
                      key={kind}
                      href={`/api/exports/${audit.audit_id}/${kind}`}
                      download
                      className="inline-flex items-center justify-center gap-1.5 rounded-lg surface-subtle px-2.5 py-2 text-[11px] font-medium text-main hover:border-sky-500 transition"
                    >
                      <Download className="h-3.5 w-3.5 text-sky-600" />
                      {label}
                    </a>
                  ))}
                </div>
              </>
            )}

            <div className="rounded-xl surface-subtle p-3 space-y-2">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-main">
                  <BarChart3 className="h-3.5 w-3.5 text-sky-600" />
                  Compare Across All 4 Tiers
                </span>
                <button
                  type="button"
                  disabled={comparingAll}
                  onClick={onCompareAll}
                  className="rounded-md surface-card px-2.5 py-1 text-[11px] text-main hover:bg-sky-600 hover:text-white transition disabled:opacity-50"
                >
                  {comparingAll ? 'Running...' : 'Run Benchmark'}
                </button>
              </div>
              {compareRows && (
                <div className="overflow-x-auto">
                  <table className="w-full text-[10px] text-left border-collapse">
                    <thead>
                      <tr className="border-b border-hairline text-muted">
                        <th className="py-1 pr-2">Machine</th>
                        <th className="py-1 pr-2">BOM</th>
                        <th className="py-1 pr-2">EPE</th>
                        <th className="py-1">Verdict</th>
                      </tr>
                    </thead>
                    <tbody>
                      {compareRows.map((r) => (
                        <tr key={r['Preset ID']} className="border-b border-hairline text-main font-mono">
                          <td className="py-1.5 pr-2 font-sans">{r.Machine.split(' ')[0]}</td>
                          <td className="py-1.5 pr-2">{r['BOM ($)']}</td>
                          <td className="py-1.5 pr-2">{r['Active EPE (nm)']} nm</td>
                          <td
                            className={`py-1.5 font-sans font-semibold ${
                              r.Status === 'PASS'
                                ? 'text-emerald-600 dark:text-emerald-400'
                                : r.Status === 'MARGINAL'
                                ? 'text-amber-600 dark:text-amber-400'
                                : 'text-red-600 dark:text-red-400'
                            }`}
                          >
                            {r.Topology}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </>
        )}

        {tab === 'stop' && (
          <>
            <div className="grid grid-cols-2 gap-1.5">
              {STOP_SCENARIOS.map((sc) => (
                <button
                  key={sc.name}
                  type="button"
                  disabled={runningStop}
                  onClick={() => triggerStopPreset(sc.name)}
                  className={`rounded-lg border p-2 text-left transition ${
                    stopScenario === sc.name
                      ? 'border-sky-500 bg-sky-500/12 text-sky-700 dark:text-sky-200'
                      : 'border-hairline surface-subtle text-sub hover:text-main'
                  }`}
                >
                  <div className="text-[11px] font-semibold leading-tight">{sc.name}</div>
                  <div className="text-[10px] text-muted mt-0.5">{sc.badge}</div>
                </button>
              ))}
            </div>

            <div className="rounded-xl surface-subtle p-3 space-y-2.5 text-xs">
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-[10px] text-muted mb-1">Bridge Material</label>
                  <select
                    value={stopBridge}
                    onChange={(e) => setStopBridge(e.target.value)}
                    className="w-full rounded surface-input px-2 py-1 text-xs"
                  >
                    {['Zerodur', 'Invar-36', 'Steel-304', 'Al-6061'].map((m) => (
                      <option key={m} value={m}>
                        {m}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="block text-[10px] text-muted mb-1">Floor Class</label>
                  <select
                    value={stopFloor}
                    onChange={(e) => setStopFloor(e.target.value)}
                    className="w-full rounded surface-input px-2 py-1 text-xs"
                  >
                    {['VC-C', 'VC-A', 'Noisy'].map((f) => (
                      <option key={f} value={f}>
                        {f}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
              <div>
                <div className="flex justify-between text-[11px] text-muted">
                  <span>Continuous Thermal Soak</span>
                  <span className="font-mono text-main">{stopSoak.toFixed(1)} hr</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={8}
                  step={0.5}
                  value={stopSoak}
                  onChange={(e) => setStopSoak(Number(e.target.value))}
                  className="w-full"
                />
              </div>
              <div>
                <label className="block text-[10px] text-muted mb-1">Autofocus Loop</label>
                <select
                  value={stopAf}
                  onChange={(e) => setStopAf(e.target.value)}
                  className="w-full rounded surface-input px-2 py-1 text-xs"
                >
                  {['3-Axis (Z, Rx, Ry)', '1-Axis Z-Only', 'Fixed Z-Focus (Manual)'].map((a) => (
                    <option key={a} value={a}>
                      {a}
                    </option>
                  ))}
                </select>
              </div>
              <div className="flex flex-wrap gap-3 text-[11px] text-sub">
                <label className="flex items-center gap-1.5">
                  <input type="checkbox" checked={stopCold} onChange={(e) => setStopCold(e.target.checked)} />
                  Coldplates
                </label>
                <label className="flex items-center gap-1.5">
                  <input type="checkbox" checked={stopIso} onChange={(e) => setStopIso(e.target.checked)} />
                  Isolators
                </label>
                <label className="flex items-center gap-1.5">
                  <input type="checkbox" checked={stopRecal} onChange={(e) => setStopRecal(e.target.checked)} />
                  Fiducial Recal
                </label>
              </div>
              <button
                type="button"
                disabled={runningStop}
                onClick={() =>
                  onRunStop({
                    scenarioName: stopScenario,
                    bridgeMaterial: stopBridge,
                    coldplatesOn: stopCold,
                    isolatorsOn: stopIso,
                    autofocusMode: stopAf,
                    floorClass: stopFloor,
                    soakTimeHr: stopSoak,
                    fiducialRecalOn: stopRecal,
                  })
                }
                className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg bg-sky-600 py-2 text-xs font-semibold text-white hover:bg-sky-500 transition disabled:opacity-50"
              >
                <ShieldAlert className="h-3.5 w-3.5" />
                {runningStop ? 'Running Coupled STOP FEA...' : 'Run STOP Crash-Test'}
              </button>
            </div>

            {stopResult && (
              <div className="space-y-3">
                <div className="grid grid-cols-2 gap-2 text-[11px] font-mono tabular-nums">
                  <div className={`rounded-lg border px-2.5 py-2 ${badgeCls(stopResult.summary.gate_wfe)}`}>
                    <div className="text-[10px] opacity-80">Post-STOP WFE</div>
                    <div className="font-semibold">
                      {stopResult.summary.post_wfe_nm.toFixed(2)} nm (Nom {stopResult.nom_wfe_nm.toFixed(2)})
                    </div>
                  </div>
                  <div className={`rounded-lg border px-2.5 py-2 ${badgeCls(stopResult.summary.gate_strehl)}`}>
                    <div className="text-[10px] opacity-80">Post-STOP Strehl</div>
                    <div className="font-semibold">{stopResult.summary.post_strehl.toFixed(4)}</div>
                  </div>
                  <div className={`rounded-lg border px-2.5 py-2 ${badgeCls(stopResult.summary.gate_overlay)}`}>
                    <div className="text-[10px] opacity-80">3σ Overlay Budget</div>
                    <div className="font-semibold">{stopResult.summary.overlay_3s_nm.toFixed(2)} nm</div>
                  </div>
                  <div className={`rounded-lg border px-2.5 py-2 ${badgeCls(stopResult.summary.gate_design)}`}>
                    <div className="text-[10px] opacity-80">Post-STOP Print</div>
                    <div className="font-semibold">
                      {stopResult.summary.post_design_topology} ({stopResult.summary.post_design_epe_nm.toFixed(2)} nm)
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2 text-[11px]">
                  <div className="rounded-lg surface-subtle p-2">
                    <div className="text-muted mb-1">Nominal SEM</div>
                    <img src={`data:image/png;base64,${stopResult.images.nom_sem_png}`} alt="Nom SEM" className="w-full rounded" />
                  </div>
                  <div className="rounded-lg surface-subtle p-2">
                    <div className="text-muted mb-1">Post-STOP SEM</div>
                    <img src={`data:image/png;base64,${stopResult.images.post_sem_png}`} alt="Post STOP SEM" className="w-full rounded" />
                  </div>
                </div>
              </div>
            )}
          </>
        )}

        {tab === 'cad' && (
          <>
            <div className="rounded-xl surface-subtle p-3 space-y-2.5 text-xs">
              <div>
                <div className="flex justify-between text-[11px] text-muted">
                  <span>Exploded Assembly</span>
                  <span className="font-mono text-main">{explodePct}%</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={100}
                  step={5}
                  value={explodePct}
                  onChange={(e) => onExplodeChange(Number(e.target.value))}
                  className="w-full"
                />
              </div>
              <div className="grid grid-cols-2 gap-2 text-[11px] text-sub pt-1">
                <label className="flex items-center gap-2">
                  <input type="checkbox" checked={cutaway} onChange={(e) => onCutawayChange(e.target.checked)} />
                  Cutaway (X &gt; 0)
                </label>
                <label className="flex items-center gap-2">
                  <input type="checkbox" checked={xray} onChange={(e) => onXrayChange(e.target.checked)} />
                  X-Ray Housing
                </label>
                <label className="flex items-center gap-2">
                  <input type="checkbox" checked={includeHood} onChange={(e) => onIncludeHoodChange(e.target.checked)} />
                  Enclosure Hood
                </label>
              </div>
            </div>

            {subsystems.length > 0 && (
              <div className="rounded-xl surface-subtle p-3 space-y-1.5">
                <div className="text-xs font-semibold text-main mb-1">Subsystem Visibility</div>
                {subsystems.map((sub) => (
                  <label key={sub} className="flex items-center justify-between text-[11px] text-sub cursor-pointer">
                    <span>{sub}</span>
                    <input
                      type="checkbox"
                      checked={!hiddenSubsystems.includes(sub)}
                      onChange={() => onToggleSubsystem(sub)}
                    />
                  </label>
                ))}
              </div>
            )}

            {cadMeta && (
              <div className="rounded-xl surface-subtle p-3 space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-main">Ray-to-Metal Clash Audit</span>
                  <span className="font-mono text-emerald-600 dark:text-emerald-400">
                    {cadMeta.total_clashes} Clashes · {cadMeta.min_ray_margin_mm.toFixed(2)} mm
                  </span>
                </div>
                <div className="max-h-40 overflow-y-auto custom-scrollbar space-y-1 text-[10px] font-mono">
                  {cadMeta.clash_rows.map((r) => (
                    <div key={r.part_name} className="flex justify-between border-b border-hairline py-1 text-sub">
                      <span className="truncate pr-2 font-sans">{r.part_name}</span>
                      <span className="text-emerald-600 dark:text-emerald-400 shrink-0">{r.min_ray_margin_mm.toFixed(1)} mm</span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {machine && (
              <div className="rounded-xl surface-subtle p-3 space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-main">Costed BOM Breakdown</span>
                  <span className="font-mono text-sky-600 dark:text-cyan-300 font-semibold">${machine.bom_total_usd.toLocaleString()}</span>
                </div>
                <div className="max-h-44 overflow-y-auto custom-scrollbar space-y-1 text-[10px]">
                  {machine.bom_items.map((b, idx) => (
                    <div key={idx} className="flex justify-between border-b border-hairline py-1 text-sub">
                      <span className="truncate pr-2">{b.description}</span>
                      <span className="font-mono shrink-0">${b.total_usd.toLocaleString()}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div className="grid grid-cols-3 gap-2">
              {[
                ['step', 'CAD .STEP'],
                ['stl', 'Mesh .STL'],
                ['csv', 'BOM .CSV'],
              ].map(([fmt, label]) => (
                <a
                  key={fmt}
                  href={`/api/cad/${exportPresetId}/export/${fmt}`}
                  download
                  className="inline-flex items-center justify-center gap-1 rounded-lg surface-subtle py-2 text-[11px] font-medium text-main hover:border-sky-500 transition"
                >
                  <FileCode2 className="h-3.5 w-3.5 text-sky-600" />
                  {label}
                </a>
              ))}
            </div>
          </>
        )}
      </div>
    </aside>
  );
};
