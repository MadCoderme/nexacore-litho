import React from 'react';
import {
  Box,
  Camera,
  Eye,
  Film,
  Pause,
  Play,
  RotateCcw,
  Scissors,
  Video,
  Zap,
} from 'lucide-react';
import type { CameraPreset } from '../types/litho';

interface PlaybackBarProps {
  progress: number;
  isPlaying: boolean;
  speed: number;
  onTogglePlay: () => void;
  onReplay: () => void;
  onSeek: (t: number) => void;
  onSpeedChange: (spd: number) => void;
  cinematicCam: boolean;
  onToggleCinematicCam: () => void;
  cameraPreset: CameraPreset;
  onCameraPresetChange: (preset: CameraPreset) => void;
  cutaway: boolean;
  onToggleCutaway: () => void;
  xray: boolean;
  onToggleXray: () => void;
  explodePct: number;
  onToggleExplode: () => void;
  showRays: boolean;
  onToggleRays: () => void;
  exportingMp4: boolean;
  exportStatus: string | null;
  onExportMp4: () => void;
}

export function describeLithoStage(t: number): { num: number; label: string; detail: string } {
  if (t < 0.24) {
    return { num: 1, label: 'Wafer Load & Tour', detail: '360° bench tour as silicon wafer loads onto vacuum chuck' };
  }
  if (t < 0.38) {
    return { num: 2, label: 'DMD Pattern Load', detail: 'Chip pattern loaded onto micromirror modulator' };
  }
  if (t < 0.84) {
    return { num: 3, label: 'Oblique Laser Exposure', detail: 'Slowed-down OS³L beam scanning silicon die' };
  }
  if (t < 0.94) {
    return { num: 4, label: 'PEB & Wafer Unload', detail: 'Resist develop & printed wafer brought out for inspection' };
  }
  return { num: 5, label: 'Printed Wafer Showcase', detail: 'Camera inspection of patterned dies & EPE verdict' };
}

export const PlaybackBar: React.FC<PlaybackBarProps> = ({
  progress,
  isPlaying,
  speed,
  onTogglePlay,
  onReplay,
  onSeek,
  onSpeedChange,
  cinematicCam,
  onToggleCinematicCam,
  cameraPreset,
  onCameraPresetChange,
  cutaway,
  onToggleCutaway,
  xray,
  onToggleXray,
  explodePct,
  onToggleExplode,
  showRays,
  onToggleRays,
  exportingMp4,
  exportStatus,
  onExportMp4,
}) => {
  const stage = describeLithoStage(progress);

  const toggleBtnCls = (active: boolean) =>
    `inline-flex items-center gap-1 px-2 py-0.5 rounded-md border transition ${
      active
        ? 'border-sky-500/45 bg-sky-500/15 text-sky-600 dark:text-sky-300 font-medium'
        : 'border-hairline surface-subtle text-sub hover:text-main'
    }`;

  return (
    <div className="hud-glass rounded-2xl px-4 py-2.5 flex flex-col gap-2 w-full max-w-4xl mx-auto">
      {/* Row 1: Stage Progress & Scrubber */}
      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={onTogglePlay}
          className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-sky-600 text-white hover:bg-sky-500 transition shadow-sm"
          title={isPlaying ? 'Pause Printing Simulation' : 'Play Printing Simulation'}
        >
          {isPlaying ? <Pause className="h-4 w-4 fill-current" /> : <Play className="h-4 w-4 fill-current ml-0.5" />}
        </button>

        <button
          type="button"
          onClick={onReplay}
          className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg surface-subtle text-sub hover:text-main transition"
          title="Replay Printing Animation"
        >
          <RotateCcw className="h-3.5 w-3.5" />
        </button>

        <div className="flex-1 min-w-0">
          <div className="flex items-center justify-between text-[11px] mb-0.5">
            <span className="font-semibold text-sky-600 dark:text-sky-300 truncate">
              Stage {stage.num}/5 · {stage.label}
              <span className="hidden sm:inline text-muted font-normal"> — {stage.detail}</span>
            </span>
            <span className="font-mono text-sub tabular-nums ml-2">{Math.round(progress * 100)}%</span>
          </div>
          <input
            type="range"
            min={0}
            max={1}
            step={0.002}
            value={progress}
            onChange={(e) => onSeek(Number(e.target.value))}
            className="w-full h-1.5 cursor-pointer"
          />
        </div>

        {/* Speed Selector */}
        <div className="hidden sm:flex items-center gap-0.5 rounded-lg surface-subtle p-0.5">
          {[0.25, 0.5, 1, 2].map((s) => (
            <button
              key={s}
              type="button"
              onClick={() => onSpeedChange(s)}
              className={`px-2 py-0.5 rounded text-[10px] font-mono transition ${
                speed === s ? 'surface-card shadow-xs text-sky-600 dark:text-sky-300 font-semibold' : 'text-muted hover:text-main'
              }`}
            >
              {s}×
            </button>
          ))}
        </div>
      </div>

      {/* Row 2: Auto-Movie Camera, Camera Presets & Quick CAD Toggles */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-hairline pt-1.5 text-[11px]">
        <div className="flex flex-wrap items-center gap-1">
          <button
            type="button"
            onClick={onToggleCinematicCam}
            className={toggleBtnCls(cinematicCam)}
            title="Automatically orbit, zoom into DMD, follow the beam & track the wafer scan during playback"
          >
            <Film className="h-3 w-3" />
            Movie Cam {cinematicCam ? 'On' : 'Off'}
          </button>

          <span className="mx-1 h-3.5 w-px bg-slate-400/25" />

          <Camera className="h-3.5 w-3.5 text-muted mr-0.5" />
          {(
            [
              ['overview', 'Hero'],
              ['side', 'Side'],
              ['back', 'Back'],
              ['wafer', 'Wafer'],
              ['optics', 'Optics'],
              ['dmd', 'DMD'],
            ] as [CameraPreset, string][]
          ).map(([id, lbl]) => (
            <button
              key={id}
              type="button"
              onClick={() => onCameraPresetChange(id)}
              className={`px-2 py-0.5 rounded-md transition ${
                !cinematicCam && cameraPreset === id
                  ? 'bg-sky-500/15 text-sky-600 dark:text-sky-300 border border-sky-500/35 font-medium'
                  : 'text-muted hover:text-main'
              }`}
            >
              {lbl}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-1">
          <button type="button" onClick={onToggleCutaway} className={toggleBtnCls(cutaway)}>
            <Scissors className="h-3 w-3" />
            Cutaway
          </button>
          <button type="button" onClick={onToggleXray} className={toggleBtnCls(xray)}>
            <Eye className="h-3 w-3" />
            X-Ray
          </button>
          <button type="button" onClick={onToggleExplode} className={toggleBtnCls(explodePct > 0)}>
            <Box className="h-3 w-3" />
            {explodePct > 0 ? `Explode ${explodePct}%` : 'Explode'}
          </button>
          <button type="button" onClick={onToggleRays} className={toggleBtnCls(showRays)}>
            <Zap className="h-3 w-3" />
            Beams
          </button>
          <button
            type="button"
            onClick={onExportMp4}
            disabled={exportingMp4}
            title="Record full simulation cycle (0% → 100%) and download as MP4"
            className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-md border transition font-medium ${
              exportingMp4
                ? 'border-amber-500/45 bg-amber-500/15 text-amber-700 dark:text-amber-300 cursor-wait'
                : 'border-emerald-500/45 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 hover:bg-emerald-500/25'
            }`}
          >
            <Video className="h-3 w-3" />
            {exportingMp4 ? exportStatus || 'Exporting...' : 'Export MP4'}
          </button>
        </div>
      </div>
    </div>
  );
};
