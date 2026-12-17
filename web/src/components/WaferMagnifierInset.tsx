import React, { useEffect, useRef, useState } from 'react';
import { Maximize2, Minimize2, ScanLine } from 'lucide-react';
import type { MachineProfile, PrintabilityResponse } from '../types/litho';

interface WaferMagnifierInsetProps {
  progress: number;
  profile: MachineProfile;
  audit: PrintabilityResponse | null;
  runDilt: boolean;
}

function loadImg(b64: string | null | undefined): Promise<HTMLImageElement | null> {
  if (!b64) return Promise.resolve(null);
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => resolve(null);
    img.src = `data:image/png;base64,${b64}`;
  });
}

export const WaferMagnifierInset: React.FC<WaferMagnifierInsetProps> = ({
  progress,
  profile,
  audit,
  runDilt,
}) => {
  const [minimized, setMinimized] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const imgsRef = useRef<{
    target: HTMLImageElement | null;
    diltMask: HTMLImageElement | null;
    aerial: HTMLImageElement | null;
    finalSem: HTMLImageElement | null;
  }>({ target: null, diltMask: null, aerial: null, finalSem: null });

  useEffect(() => {
    let active = true;
    (async () => {
      if (!audit) {
        imgsRef.current = { target: null, diltMask: null, aerial: null, finalSem: null };
        return;
      }
      const semB64 = runDilt && audit.images.dilt_sem_png ? audit.images.dilt_sem_png : audit.images.raw_sem_png;
      const [target, diltMask, aerial, finalSem] = await Promise.all([
        loadImg(audit.images.target_mask_png),
        loadImg(audit.images.dilt_mask_png),
        loadImg(audit.images.raw_aerial_png),
        loadImg(semB64),
      ]);
      if (active) {
        imgsRef.current = { target, diltMask, aerial, finalSem };
      }
    })();
    return () => {
      active = false;
    };
  }, [audit, runDilt]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const size = 216;
    ctx.clearRect(0, 0, size, size);

    // Keep nanoscale SEM / resist canvas dark silicon inside the magnifier window
    const gradBg = ctx.createLinearGradient(0, 0, size, size);
    gradBg.addColorStop(0, '#0f172a');
    gradBg.addColorStop(1, '#111827');
    ctx.fillStyle = gradBg;
    ctx.fillRect(0, 0, size, size);

    const { target, diltMask, aerial, finalSem } = imgsRef.current;
    if (!target) {
      ctx.fillStyle = 'rgba(148,163,184,0.65)';
      ctx.font = '11px Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Select or upload a chip layout', size / 2, size / 2);
      return;
    }

    const rayHex =
      profile.wavelength_nm >= 390
        ? '#a78bfa'
        : profile.wavelength_nm >= 340
        ? '#818cf8'
        : profile.wavelength_nm >= 255
        ? '#38bdf8'
        : '#60a5fa';

    if (progress < 0.24) {
      ctx.strokeStyle = 'rgba(16, 185, 129, 0.75)';
      ctx.lineWidth = 1;
      const p1 = progress / 0.24;
      const cx = size * (0.2 + 0.6 * p1);
      ctx.beginPath();
      ctx.moveTo(cx - 14, size / 2);
      ctx.lineTo(cx + 14, size / 2);
      ctx.moveTo(cx, size / 2 - 14);
      ctx.lineTo(cx, size / 2 + 14);
      ctx.stroke();

      ctx.strokeStyle = 'rgba(16, 185, 129, 0.25)';
      ctx.strokeRect(18, 18, size - 36, size - 36);
    } else if (progress < 0.38) {
      const frac = Math.min(1, (progress - 0.24) / 0.11);
      const maskImg = runDilt && diltMask ? diltMask : target;
      ctx.globalAlpha = 0.25 + 0.75 * frac;
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(maskImg, 0, 0, size, size);
      ctx.globalAlpha = 1;

      ctx.strokeStyle = 'rgba(56, 189, 248, 0.16)';
      ctx.lineWidth = 0.5;
      for (let g = 0; g < size; g += 18) {
        ctx.beginPath();
        ctx.moveTo(g, 0);
        ctx.lineTo(g, size);
        ctx.moveTo(0, g);
        ctx.lineTo(size, g);
        ctx.stroke();
      }
    } else if (progress < 0.84) {
      const scanFrac = (progress - 0.38) / 0.46;
      const revealH = Math.max(2, scanFrac * size);

      ctx.globalAlpha = 0.12;
      ctx.drawImage(target, 0, 0, size, size);
      ctx.globalAlpha = 1;

      const exposedImg = aerial || finalSem || target;
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, size, revealH);
      ctx.clip();
      ctx.drawImage(exposedImg, 0, 0, size, size);
      ctx.fillStyle = `${rayHex}22`;
      ctx.fillRect(0, 0, size, revealH);
      ctx.restore();

      const passX = (0.5 + 0.42 * Math.sin(scanFrac * Math.PI * 6)) * size;
      const laserGrad = ctx.createLinearGradient(0, revealH - 12, 0, revealH + 10);
      laserGrad.addColorStop(0, 'rgba(0,0,0,0)');
      laserGrad.addColorStop(0.5, rayHex);
      laserGrad.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = laserGrad;
      ctx.fillRect(0, revealH - 10, size, 20);

      const spotGrad = ctx.createRadialGradient(passX, revealH, 1, passX, revealH, 20);
      spotGrad.addColorStop(0, '#ffffff');
      spotGrad.addColorStop(0.35, rayHex);
      spotGrad.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = spotGrad;
      ctx.beginPath();
      ctx.arc(passX, revealH, 20, 0, Math.PI * 2);
      ctx.fill();
    } else if (progress < 0.94) {
      const devFrac = (progress - 0.84) / 0.10;
      const aerialImg = aerial || target;
      const semImg = finalSem || target;
      ctx.globalAlpha = 1 - devFrac;
      ctx.drawImage(aerialImg, 0, 0, size, size);
      ctx.globalAlpha = devFrac;
      ctx.drawImage(semImg, 0, 0, size, size);
      ctx.globalAlpha = 1;

      const waveY = devFrac * size;
      ctx.strokeStyle = 'rgba(16, 185, 129, 0.65)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(0, waveY);
      ctx.lineTo(size, waveY);
      ctx.stroke();
    } else {
      const semImg = finalSem || target;
      ctx.drawImage(semImg, 0, 0, size, size);
    }

    const winUm = audit?.design.window_width_um ?? 1.024;
    const barUm = winUm >= 5 ? 2.0 : 0.25;
    const barPx = Math.max(24, (barUm / winUm) * size);
    ctx.fillStyle = 'rgba(0,0,0,0.65)';
    ctx.fillRect(8, size - 22, barPx + 42, 16);
    ctx.fillStyle = '#f8fafc';
    ctx.fillRect(12, size - 12, barPx, 2);
    ctx.font = '10px JetBrains Mono, monospace';
    ctx.textAlign = 'left';
    ctx.fillText(barUm >= 1 ? `${barUm.toFixed(0)} µm` : `${(barUm * 1000).toFixed(0)} nm`, 16 + barPx, size - 10);
  }, [progress, audit, runDilt, profile.wavelength_nm]);

  const phaseLabel =
    progress < 0.24
      ? 'Stage 1 · Bench & Align'
      : progress < 0.38
      ? runDilt && audit?.images.dilt_mask_png
        ? 'Stage 2 · AI DILT Mask'
        : 'Stage 2 · DMD Pattern'
      : progress < 0.84
      ? 'Stage 3 · Live Wafer Scan'
      : progress < 0.94
      ? 'Stage 4 · Resist Develop'
      : 'Stage 5 · Wafer SEM';

  return (
    <div className="hud-glass rounded-xl overflow-hidden w-[238px] select-none">
      <div className="flex items-center justify-between px-3 py-2 border-b border-hairline">
        <div className="flex items-center gap-1.5 min-w-0">
          <ScanLine className="h-3.5 w-3.5 text-sky-600 shrink-0" />
          <span className="text-[11px] font-medium text-main truncate">{phaseLabel}</span>
        </div>
        <button
          type="button"
          onClick={() => setMinimized((v) => !v)}
          className="rounded p-0.5 text-muted hover:bg-slate-500/10 hover:text-main transition"
          aria-label="Minimize die magnifier"
        >
          {minimized ? <Maximize2 className="h-3.5 w-3.5" /> : <Minimize2 className="h-3.5 w-3.5" />}
        </button>
      </div>

      {!minimized && (
        <div className="p-2.5 space-y-2">
          <div className="relative rounded-lg overflow-hidden border border-hairline bg-[#080b12]">
            <canvas ref={canvasRef} width={216} height={216} className="block w-full h-auto" />
          </div>
          {audit && (
            <div className="flex items-center justify-between text-[10px] font-mono text-sub tabular-nums">
              <span>{audit.design.window_width_um.toFixed(2)} µm die</span>
              <span
                className={
                  audit.summary.verdict_status === 'PASS'
                    ? 'text-emerald-600 dark:text-emerald-400 font-semibold'
                    : audit.summary.verdict_status === 'MARGINAL'
                    ? 'text-amber-600 dark:text-amber-400 font-semibold'
                    : 'text-red-600 dark:text-red-400 font-semibold'
                }
              >
                {audit.summary.verdict_status}
              </span>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
