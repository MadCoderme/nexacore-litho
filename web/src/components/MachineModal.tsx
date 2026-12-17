import React, { useState } from 'react';
import { Check, Cpu, Sliders, X } from 'lucide-react';
import type { MachineEntry, MachineProfile } from '../types/litho';
import { buildCustomMachine } from '../api/client';

interface MachineModalProps {
  open: boolean;
  theme: 'light' | 'dark';
  machines: MachineEntry[];
  activeMachine: MachineEntry | null;
  canDismiss: boolean;
  onSelect: (entry: MachineEntry) => void;
  onClose: () => void;
}

const MODULATOR_OPTIONS = [
  { label: 'TI DLP9500UV Quartz (10.8 µm, 23.1 kHz)', dmd_pixel_um: 10.8, dmd_max_rate_khz: 23.1 },
  { label: 'TI DLP7000UV (13.68 µm, 32.5 kHz)', dmd_pixel_um: 13.68, dmd_max_rate_khz: 32.5 },
  { label: 'TI DLP4500 (7.56 µm, 4.2 kHz)', dmd_pixel_um: 7.56, dmd_max_rate_khz: 4.2 },
  { label: 'Physical 6-inch Quartz Reticle (4x Scanner)', dmd_pixel_um: 0.0, dmd_max_rate_khz: 0.0 },
];

const CONCISE_SUMMARIES: Record<string, string> = {
  edu_405_desktop: 'Compact aluminum desktop stepper for microfluidics, MEMS, and bio-sensor prototyping.',
  pro_365_iline: 'Granite benchtop i-line system for RF SAW filters, waveguides, and university cleanrooms.',
  flagship_b2_266: 'Sub-150 nm dry 266 nm catadioptric stepper with AI DILT for 130 nm CMOS, GaN & photonics.',
  industrial_krf_248: 'High-throughput 300 mm KrF reticle scanner benchmark for foundry production.',
};

function formatBomShort(usd: number): string {
  if (usd >= 1_000_000) return `$${(usd / 1_000_000).toFixed(1)}M`;
  if (usd >= 10_000) return `$${Math.round(usd / 1000)}K`;
  return `$${usd.toLocaleString()}`;
}

export const MachineModal: React.FC<MachineModalProps> = ({
  open,
  theme,
  machines,
  activeMachine,
  canDismiss,
  onSelect,
  onClose,
}) => {
  const [tab, setTab] = useState<'presets' | 'custom'>('presets');
  const [baseId, setBaseId] = useState<string>('flagship_b2_266');
  const [wavelength, setWavelength] = useState<number>(266);
  const [naImage, setNaImage] = useState<number>(0.65);
  const [mag, setMag] = useState<number>(50);
  const [modIdx, setModIdx] = useState<number>(0);
  const [enableOs3l, setEnableOs3l] = useState<boolean>(true);
  const [enableSmo, setEnableSmo] = useState<boolean>(true);
  const [bridgeMat, setBridgeMat] = useState<string>('Invar-36');
  const [autofocus, setAutofocus] = useState<string>('3-Axis (Z, Rx, Ry)');
  const [hasIsolators, setHasIsolators] = useState<boolean>(true);
  const [hasColdplates, setHasColdplates] = useState<boolean>(true);
  const [hasUlpaAmc, setHasUlpaAmc] = useState<boolean>(true);
  const [buildingCustom, setBuildingCustom] = useState<boolean>(false);
  const [customPreview, setCustomPreview] = useState<MachineEntry | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  if (!open) return null;

  const syncCustomDefaults = (pid: string) => {
    setBaseId(pid);
    const found = machines.find((m) => m.profile.preset_id === pid);
    if (!found) return;
    const p: MachineProfile = found.profile;
    setWavelength(p.wavelength_nm);
    setNaImage(p.na_image);
    setMag(p.demagnification);
    setEnableOs3l(p.enable_os3l);
    setEnableSmo(p.enable_dual_dmd_smo);
    setBridgeMat(p.bridge_material);
    setAutofocus(p.autofocus_mode);
    setHasIsolators(p.has_isolators);
    setHasColdplates(p.has_coldplates);
    setHasUlpaAmc(p.has_ulpa_amc);
    const mi = p.dmd_pixel_um === 0 ? 3 : p.dmd_pixel_um > 12 ? 1 : p.dmd_pixel_um < 9 ? 2 : 0;
    setModIdx(mi);
  };

  const handleApplyCustom = async (launchNow: boolean) => {
    setBuildingCustom(true);
    setErrorMsg(null);
    try {
      const mod = MODULATOR_OPTIONS[modIdx];
      const entry = await buildCustomMachine(baseId, {
        wavelength_nm: wavelength,
        na_image: naImage,
        demagnification: mag,
        modulator_type: mod.label,
        dmd_pixel_um: mod.dmd_pixel_um,
        dmd_max_rate_khz: mod.dmd_max_rate_khz,
        enable_os3l: enableOs3l,
        enable_dual_dmd_smo: enableSmo,
        bridge_material: bridgeMat,
        autofocus_mode: autofocus,
        has_isolators: hasIsolators,
        has_coldplates: hasColdplates,
        has_ulpa_amc: hasUlpaAmc,
      });
      setCustomPreview(entry);
      if (launchNow) onSelect(entry);
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : 'Failed to build custom machine');
    } finally {
      setBuildingCustom(false);
    }
  };

  const previewUrlFor = (m: MachineEntry) =>
    theme === 'light'
      ? m.preview_url.replace(/\.png$/, '_light.png')
      : m.preview_url;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/45 backdrop-blur-sm p-4 sm:p-6">
      <div className="relative w-full max-w-5xl max-h-[90vh] flex flex-col rounded-2xl surface-modal overflow-hidden">
        {/* Clean Minimal Header */}
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-hairline px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-sky-500/10 border border-sky-500/25 text-sky-600 dark:text-sky-400">
              <Cpu className="h-4 w-4" />
            </div>
            <div>
              <h2 className="text-base font-semibold tracking-tight text-main">
                Choose a Lithography System
              </h2>
              <p className="text-xs text-muted">
                Select a machine tier to inspect its 3D CAD assembly and run live wafer exposure
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <div className="inline-flex rounded-lg surface-subtle p-0.5">
              <button
                type="button"
                onClick={() => setTab('presets')}
                className={`px-3 py-1.5 rounded-md text-xs font-medium transition ${
                  tab === 'presets'
                    ? 'surface-card shadow-xs text-main'
                    : 'text-muted hover:text-main'
                }`}
              >
                Presets
              </button>
              <button
                type="button"
                onClick={() => setTab('custom')}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition ${
                  tab === 'custom'
                    ? 'surface-card shadow-xs text-main'
                    : 'text-muted hover:text-main'
                }`}
              >
                <Sliders className="h-3.5 w-3.5" />
                Custom
              </button>
            </div>
            {canDismiss && (
              <button
                type="button"
                onClick={onClose}
                className="rounded-lg p-1.5 text-muted hover:bg-slate-500/10 hover:text-main transition"
                aria-label="Close modal"
              >
                <X className="h-4 w-4" />
              </button>
            )}
          </div>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto custom-scrollbar p-6">
          {tab === 'presets' ? (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              {machines.map((m) => {
                const p = m.profile;
                const isSelected = activeMachine?.profile.preset_id === p.preset_id;
                const summary = CONCISE_SUMMARIES[p.preset_id] || m.tagline;

                return (
                  <div
                    key={p.preset_id}
                    onClick={() => onSelect(m)}
                    role="button"
                    tabIndex={0}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') onSelect(m);
                    }}
                    className={`group flex flex-col rounded-xl border text-left transition-all duration-150 cursor-pointer overflow-hidden surface-card ${
                      isSelected
                        ? 'border-sky-500 ring-2 ring-sky-500/20 shadow-md'
                        : m.recommended
                        ? 'border-sky-500/40 hover:border-sky-500 hover:shadow-md hover:-translate-y-0.5'
                        : 'border-hairline hover:border-sky-500/50 hover:shadow-md hover:-translate-y-0.5'
                    }`}
                  >
                    {/* Static Studio Preview */}
                    <div
                      className={`relative h-40 w-full border-b border-hairline overflow-hidden ${
                        theme === 'light' ? 'bg-[#f1f5f9]' : 'bg-[#090b10]'
                      }`}
                    >
                      <img
                        src={previewUrlFor(m)}
                        alt={p.display_name}
                        className="h-full w-full object-cover object-center transition-transform duration-300 group-hover:scale-105"
                      />
                      <div className="absolute top-2.5 right-2.5 rounded-md surface-card px-2 py-0.5 text-[11px] font-mono font-semibold text-main shadow-xs tabular-nums">
                        {formatBomShort(m.bom_total_usd)}
                      </div>
                      {m.recommended && (
                        <div className="absolute top-2.5 left-2.5 rounded-md bg-sky-600 px-2 py-0.5 text-[10px] font-semibold text-white shadow-xs">
                          Flagship B2
                        </div>
                      )}
                    </div>

                    {/* Minimal Focused Content */}
                    <div className="flex flex-1 flex-col p-4 gap-3">
                      <div>
                        <div className="flex items-center justify-between gap-1.5">
                          <h3 className="text-sm font-semibold text-main leading-snug">{p.display_name}</h3>
                          {isSelected && <Check className="h-4 w-4 text-sky-500 shrink-0" />}
                        </div>
                        <p className="text-[11px] text-muted mt-1 leading-relaxed">{summary}</p>
                      </div>

                      {/* 3 Key Specs */}
                      <div className="grid grid-cols-3 gap-1 rounded-lg surface-subtle py-2 px-1.5 text-center font-mono tabular-nums">
                        <div>
                          <div className="text-[9px] uppercase text-muted">Source</div>
                          <div className="text-[11px] font-semibold text-main">{p.wavelength_nm.toFixed(0)} nm</div>
                        </div>
                        <div>
                          <div className="text-[9px] uppercase text-muted">Optics</div>
                          <div className="text-[11px] font-semibold text-main">NA {p.na_image.toFixed(2)}</div>
                        </div>
                        <div>
                          <div className="text-[9px] uppercase text-muted">Min CD</div>
                          <div className="text-[11px] font-semibold text-sky-600 dark:text-sky-400">
                            {m.min_dense_cd_nm.toFixed(0)} nm
                          </div>
                        </div>
                      </div>

                      {/* 2 Clean Use-Case Tags */}
                      <div className="flex flex-wrap gap-1">
                        {m.use_cases.slice(0, 2).map((uc) => (
                          <span
                            key={uc}
                            className="rounded-md surface-subtle px-2 py-0.5 text-[10px] font-medium text-sub"
                          >
                            {uc}
                          </span>
                        ))}
                      </div>

                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          onSelect(m);
                        }}
                        className={`mt-auto w-full rounded-lg py-2 text-xs font-semibold transition ${
                          isSelected
                            ? 'bg-sky-600 text-white hover:bg-sky-500'
                            : 'surface-subtle text-main hover:bg-sky-600 hover:text-white'
                        }`}
                      >
                        {isSelected ? 'Selected' : 'Select Machine'}
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="space-y-5">
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                <div className="rounded-xl surface-subtle p-4 space-y-3">
                  <div className="text-xs font-semibold text-sky-600 uppercase tracking-wider">1. Optics &amp; Source</div>
                  <div>
                    <label className="block text-xs text-sub mb-1">Base Preset</label>
                    <select
                      value={baseId}
                      onChange={(e) => syncCustomDefaults(e.target.value)}
                      className="w-full rounded-lg surface-input px-3 py-1.5 text-xs"
                    >
                      {machines.map((m) => (
                        <option key={m.profile.preset_id} value={m.profile.preset_id}>
                          {m.profile.display_name}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <div className="flex justify-between text-xs mb-1">
                      <span className="text-sub">Wavelength</span>
                      <span className="font-mono text-main">{wavelength} nm</span>
                    </div>
                    <select
                      value={wavelength}
                      onChange={(e) => setWavelength(Number(e.target.value))}
                      className="w-full rounded-lg surface-input px-3 py-1.5 text-xs"
                    >
                      {[193, 248, 266, 325, 365, 405].map((wl) => (
                        <option key={wl} value={wl}>
                          {wl} nm
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <div className="flex justify-between text-xs mb-1">
                      <span className="text-sub">Image-Side NA</span>
                      <span className="font-mono text-main">{naImage.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={0.18}
                      max={0.90}
                      step={0.01}
                      value={naImage}
                      onChange={(e) => setNaImage(Number(e.target.value))}
                      className="w-full"
                    />
                  </div>
                  <div>
                    <div className="flex justify-between text-xs mb-1">
                      <span className="text-sub">Demagnification</span>
                      <span className="font-mono text-main">{mag.toFixed(0)}×</span>
                    </div>
                    <input
                      type="range"
                      min={4}
                      max={80}
                      step={2}
                      value={mag}
                      onChange={(e) => setMag(Number(e.target.value))}
                      className="w-full"
                    />
                  </div>
                </div>

                <div className="rounded-xl surface-subtle p-4 space-y-3">
                  <div className="text-xs font-semibold text-sky-600 uppercase tracking-wider">2. Modulator &amp; RET</div>
                  <div>
                    <label className="block text-xs text-sub mb-1">Pattern Modulator</label>
                    <select
                      value={modIdx}
                      onChange={(e) => setModIdx(Number(e.target.value))}
                      className="w-full rounded-lg surface-input px-3 py-1.5 text-xs"
                    >
                      {MODULATOR_OPTIONS.map((o, i) => (
                        <option key={o.label} value={i}>
                          {o.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  <label className="flex items-center justify-between text-xs text-main pt-1">
                    <span>OS³L Oblique Scan</span>
                    <input type="checkbox" checked={enableOs3l} onChange={(e) => setEnableOs3l(e.target.checked)} />
                  </label>
                  <label className="flex items-center justify-between text-xs text-main">
                    <span>Dual-DMD Pupil Shaper (SMO)</span>
                    <input type="checkbox" checked={enableSmo} onChange={(e) => setEnableSmo(e.target.checked)} />
                  </label>
                  <div>
                    <label className="block text-xs text-sub mb-1">Autofocus Loop</label>
                    <select
                      value={autofocus}
                      onChange={(e) => setAutofocus(e.target.value)}
                      className="w-full rounded-lg surface-input px-3 py-1.5 text-xs"
                    >
                      {['3-Axis (Z, Rx, Ry)', '1-Axis Z-Only', 'Fixed Z-Focus (Manual)'].map((opt) => (
                        <option key={opt} value={opt}>
                          {opt}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <div className="rounded-xl surface-subtle p-4 space-y-3">
                  <div className="text-xs font-semibold text-sky-600 uppercase tracking-wider">3. Mechanics &amp; Cleanroom</div>
                  <div>
                    <label className="block text-xs text-sub mb-1">Metrology Bridge</label>
                    <select
                      value={bridgeMat}
                      onChange={(e) => setBridgeMat(e.target.value)}
                      className="w-full rounded-lg surface-input px-3 py-1.5 text-xs"
                    >
                      {['Zerodur', 'Invar-36', 'Steel-304', 'Al-6061'].map((mat) => (
                        <option key={mat} value={mat}>
                          {mat}
                        </option>
                      ))}
                    </select>
                  </div>
                  <label className="flex items-center justify-between text-xs text-main pt-1">
                    <span>Pneumatic Isolators</span>
                    <input type="checkbox" checked={hasIsolators} onChange={(e) => setHasIsolators(e.target.checked)} />
                  </label>
                  <label className="flex items-center justify-between text-xs text-main">
                    <span>Water-Cooled Coldplates</span>
                    <input type="checkbox" checked={hasColdplates} onChange={(e) => setHasColdplates(e.target.checked)} />
                  </label>
                  <label className="flex items-center justify-between text-xs text-main">
                    <span>ULPA + AMC Filtration</span>
                    <input type="checkbox" checked={hasUlpaAmc} onChange={(e) => setHasUlpaAmc(e.target.checked)} />
                  </label>
                </div>
              </div>

              {errorMsg && (
                <div className="rounded-lg border border-red-500/30 bg-red-500/10 px-4 py-2 text-xs text-red-600">
                  {errorMsg}
                </div>
              )}

              {customPreview && (
                <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-sky-500/30 bg-sky-500/10 px-4 py-3 text-xs">
                  <div>
                    <div className="font-semibold text-main">{customPreview.profile.display_name}</div>
                    <div className="text-sub font-mono">
                      Est. BOM: ${customPreview.bom_total_usd.toLocaleString()} · Min CD: {customPreview.min_dense_cd_nm.toFixed(1)} nm · DoF: ±
                      {(0.5 * customPreview.theoretical_dof_nm).toFixed(0)} nm
                    </div>
                  </div>
                </div>
              )}

              <div className="flex items-center justify-end gap-3">
                <button
                  type="button"
                  disabled={buildingCustom}
                  onClick={() => handleApplyCustom(false)}
                  className="rounded-lg surface-subtle px-4 py-2 text-xs font-medium text-main hover:opacity-90 transition disabled:opacity-50"
                >
                  {buildingCustom ? 'Estimating...' : 'Estimate BOM & Specs'}
                </button>
                <button
                  type="button"
                  disabled={buildingCustom}
                  onClick={() => handleApplyCustom(true)}
                  className="rounded-lg bg-sky-600 px-5 py-2 text-xs font-semibold text-white hover:bg-sky-500 transition disabled:opacity-50"
                >
                  Launch Custom Studio
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
