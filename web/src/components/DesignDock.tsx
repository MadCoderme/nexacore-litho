import React, { useRef, useState } from 'react';
import { ChevronDown, ChevronUp, FileUp, Layers, Play, Sparkles, Wand2 } from 'lucide-react';
import type { BuiltinDesignItem, PrintabilityResponse, UploadInspectResult } from '../types/litho';
import { inspectUploadedDesign } from '../api/client';

interface DesignDockProps {
  designs: BuiltinDesignItem[];
  selectedDesignName: string;
  onSelectBuiltin: (name: string) => void;
  uploadFile: File | null;
  uploadMeta: UploadInspectResult | null;
  onUploadReady: (file: File, meta: UploadInspectResult) => void;
  onClearUpload: () => void;
  cellName: string;
  onCellNameChange: (val: string) => void;
  layerFilterStr: string;
  onLayerFilterChange: (val: string) => void;
  windowWidthUm: number;
  onWindowWidthChange: (val: number) => void;
  threshold: number;
  onThresholdChange: (val: number) => void;
  invertPolarity: boolean;
  onInvertPolarityChange: (val: boolean) => void;
  runDilt: boolean;
  onRunDiltChange: (val: boolean) => void;
  isSimulating: boolean;
  onRunPrint: () => void;
  audit: PrintabilityResponse | null;
  onOpenInspector: () => void;
}

export const DesignDock: React.FC<DesignDockProps> = ({
  designs,
  selectedDesignName,
  onSelectBuiltin,
  uploadFile,
  uploadMeta,
  onUploadReady,
  onClearUpload,
  cellName,
  onCellNameChange,
  layerFilterStr,
  onLayerFilterChange,
  windowWidthUm,
  onWindowWidthChange,
  threshold,
  onThresholdChange,
  invertPolarity,
  onInvertPolarityChange,
  runDilt,
  onRunDiltChange,
  isSimulating,
  onRunPrint,
  audit,
  onOpenInspector,
}) => {
  const [collapsed, setCollapsed] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [inspecting, setInspecting] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const handleFilePick = async (file: File | null) => {
    if (!file) return;
    setUploadError(null);
    setInspecting(true);
    try {
      const meta = await inspectUploadedDesign(file);
      onUploadReady(file, meta);
    } catch (e) {
      setUploadError(e instanceof Error ? e.message : 'Invalid design upload');
    } finally {
      setInspecting(false);
    }
  };

  const verdictStatus = audit?.summary.verdict_status;
  const verdictPillClass =
    verdictStatus === 'PASS'
      ? 'border-emerald-500/40 bg-emerald-500/12 text-emerald-700 dark:text-emerald-300'
      : verdictStatus === 'MARGINAL'
      ? 'border-amber-500/40 bg-amber-500/12 text-amber-700 dark:text-amber-300'
      : 'border-red-500/40 bg-red-500/12 text-red-700 dark:text-red-300';

  const activeEpe =
    audit?.summary.post_dilt_epe_nm !== null && audit?.summary.post_dilt_epe_nm !== undefined
      ? audit.summary.post_dilt_epe_nm
      : audit?.summary.raw_epe_nm;

  const layersForCell =
    uploadMeta?.kind === 'gds' && uploadMeta.layers_by_cell ? uploadMeta.layers_by_cell[cellName] ?? [] : [];

  return (
    <div className="w-[300px] sm:w-[315px] hud-glass rounded-xl overflow-hidden transition-all">
      {/* Dock Title */}
      <div className="flex items-center justify-between px-3.5 py-2.5 border-b border-hairline">
        <div className="flex items-center gap-2">
          <Layers className="h-4 w-4 text-sky-600" />
          <span className="text-xs font-semibold tracking-wide text-main uppercase">
            Chip Design
          </span>
        </div>
        <button
          type="button"
          onClick={() => setCollapsed((v) => !v)}
          className="rounded p-1 text-muted hover:bg-slate-500/10 hover:text-main transition"
          aria-label="Toggle design dock"
        >
          {collapsed ? <ChevronDown className="h-4 w-4" /> : <ChevronUp className="h-4 w-4" />}
        </button>
      </div>

      {!collapsed && (
        <div className="p-3.5 space-y-3">
          {/* Built-in Layout Selector */}
          <div>
            <div className="flex items-center justify-between text-[11px] text-muted mb-1">
              <span>Test Vehicle / Library</span>
              {uploadFile && (
                <button
                  type="button"
                  onClick={onClearUpload}
                  className="text-sky-600 hover:underline font-medium"
                >
                  Use Library
                </button>
              )}
            </div>
            <select
              value={uploadFile ? '__custom__' : selectedDesignName}
              onChange={(e) => {
                if (e.target.value !== '__custom__') {
                  onSelectBuiltin(e.target.value);
                }
              }}
              className="w-full rounded-lg surface-input px-2.5 py-2 text-xs focus:border-sky-500 focus:outline-none"
            >
              {uploadFile && (
                <option value="__custom__">Uploaded: {uploadFile.name}</option>
              )}
              {designs.map((d) => (
                <option key={d.name} value={d.name}>
                  {d.name}
                </option>
              ))}
            </select>
          </div>

          {/* Drag / Click Upload Dropzone */}
          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              const f = e.dataTransfer.files?.[0] ?? null;
              handleFilePick(f);
            }}
            onClick={() => fileInputRef.current?.click()}
            className="flex items-center justify-center gap-2 rounded-lg border border-dashed border-hairline surface-subtle px-3 py-2 text-[11px] text-sub hover:border-sky-500 cursor-pointer transition"
          >
            <FileUp className="h-3.5 w-3.5 text-sky-600 shrink-0" />
            <span className="truncate">
              {inspecting
                ? 'Inspecting layout...'
                : uploadFile
                ? `Loaded: ${uploadFile.name}`
                : 'Upload .GDS / .OAS / .SVG / .PNG'}
            </span>
            <input
              ref={fileInputRef}
              type="file"
              accept=".gds,.gdsii,.oas,.oasis,.svg,.png,.jpg,.jpeg,.bmp"
              className="hidden"
              onChange={(e) => handleFilePick(e.target.files?.[0] ?? null)}
            />
          </div>

          {uploadError && (
            <div className="rounded-md border border-red-500/30 bg-red-500/10 px-2.5 py-1.5 text-[11px] text-red-600">
              {uploadError}
            </div>
          )}

          {/* Upload-specific Inline Options */}
          {uploadFile && uploadMeta && (
            <div className="space-y-2 rounded-lg surface-subtle p-2.5 text-[11px]">
              {uploadMeta.kind === 'gds' && (
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className="block text-muted mb-0.5">Cell</label>
                    <select
                      value={cellName}
                      onChange={(e) => onCellNameChange(e.target.value)}
                      className="w-full rounded surface-input px-2 py-1 text-[11px]"
                    >
                      {(uploadMeta.cell_names ?? ['TOP']).map((cn) => (
                        <option key={cn} value={cn}>
                          {cn}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="block text-muted mb-0.5">Layer</label>
                    <select
                      value={layerFilterStr}
                      onChange={(e) => onLayerFilterChange(e.target.value)}
                      className="w-full rounded surface-input px-2 py-1 text-[11px]"
                    >
                      <option value="all">All Layers</option>
                      {layersForCell.map(([l, d]) => (
                        <option key={`${l}:${d}`} value={`${l}:${d}`}>
                          L{l}:D{d}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
              )}
              <div>
                <div className="flex justify-between text-muted">
                  <span>Window Width</span>
                  <span className="font-mono text-main">{windowWidthUm.toFixed(2)} µm</span>
                </div>
                <input
                  type="range"
                  min={0.5}
                  max={20.0}
                  step={0.25}
                  value={windowWidthUm}
                  onChange={(e) => onWindowWidthChange(Number(e.target.value))}
                  className="w-full"
                />
              </div>
              {uploadMeta.kind === 'raster' && (
                <div>
                  <div className="flex justify-between text-muted">
                    <span>Binary Threshold</span>
                    <span className="font-mono text-main">{threshold.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.1}
                    max={0.9}
                    step={0.05}
                    value={threshold}
                    onChange={(e) => onThresholdChange(Number(e.target.value))}
                    className="w-full"
                  />
                </div>
              )}
              <label className="flex items-center justify-between text-sub">
                <span>Invert Polarity</span>
                <input
                  type="checkbox"
                  checked={invertPolarity}
                  onChange={(e) => onInvertPolarityChange(e.target.checked)}
                />
              </label>
            </div>
          )}

          {/* AI DILT Switch + Primary Print Button */}
          <label className="flex items-center justify-between rounded-lg surface-subtle px-2.5 py-2 text-xs text-main cursor-pointer">
            <span className="inline-flex items-center gap-1.5">
              <Wand2 className="h-3.5 w-3.5 text-sky-600" />
              AI DILT Mask Repair
            </span>
            <input type="checkbox" checked={runDilt} onChange={(e) => onRunDiltChange(e.target.checked)} />
          </label>

          <button
            type="button"
            disabled={isSimulating}
            onClick={onRunPrint}
            className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-sky-600 px-3 py-2 text-xs font-semibold text-white hover:bg-sky-500 transition disabled:opacity-60 shadow-sm"
          >
            {isSimulating ? (
              <>
                <Sparkles className="h-3.5 w-3.5 animate-spin" />
                Simulating &amp; Printing...
              </>
            ) : (
              <>
                <Play className="h-3.5 w-3.5 fill-current" />
                Simulate &amp; Play 3D Print
              </>
            )}
          </button>

          {/* Compact Live Verdict Pill */}
          {audit && (
            <div className="pt-1 space-y-2">
              <div className={`rounded-lg border px-2.5 py-2 text-[11px] ${verdictPillClass}`}>
                <div className="font-semibold tracking-tight">{audit.summary.verdict}</div>
                <div className="mt-0.5 flex items-center justify-between font-mono text-[10px] opacity-90 tabular-nums">
                  <span>EPE: {activeEpe?.toFixed(2)} nm</span>
                  <span>
                    {audit.summary.dilt_topology_str !== 'Not Run'
                      ? audit.summary.dilt_topology_str
                      : audit.summary.raw_topology_status}
                  </span>
                </div>
              </div>
              <button
                type="button"
                onClick={onOpenInspector}
                className="w-full rounded-lg surface-subtle py-1.5 text-[11px] font-medium text-sub hover:text-main transition"
              >
                Open Engineering Inspector →
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
