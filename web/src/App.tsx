import { useCallback, useEffect, useRef, useState } from 'react';
import { Cpu, Moon, RefreshCw, SlidersHorizontal, Sun } from 'lucide-react';
import {
  compareDesignAllMachines,
  exportVideoAsMp4,
  fetchCadBundle,
  fetchDesigns,
  fetchMachines,
  simulatePrintability,
  simulateStopCrashTest,
} from './api/client';
import { DesignDock } from './components/DesignDock';
import { EngineeringDrawer } from './components/EngineeringDrawer';
import { LithoViewport3D } from './components/LithoViewport3D';
import { MachineModal } from './components/MachineModal';
import { PlaybackBar } from './components/PlaybackBar';
import { WaferMagnifierInset } from './components/WaferMagnifierInset';
import type {
  BuiltinDesignItem,
  CadMetadata,
  CameraPreset,
  CompareRow,
  MachineEntry,
  PrintabilityResponse,
  StopResponse,
  UploadInspectResult,
} from './types/litho';

export function App() {
  const [theme, setTheme] = useState<'light' | 'dark'>('light');
  const [machines, setMachines] = useState<MachineEntry[]>([]);
  const [activeMachine, setActiveMachine] = useState<MachineEntry | null>(null);
  const [modalOpen, setModalOpen] = useState<boolean>(true);
  const [hasChosenMachine, setHasChosenMachine] = useState<boolean>(false);

  // 3D CAD State
  const [glbBuffer, setGlbBuffer] = useState<ArrayBuffer | null>(null);
  const [cadMeta, setCadMeta] = useState<CadMetadata | null>(null);
  const [loadingCad, setLoadingCad] = useState<boolean>(false);
  const [includeHood, setIncludeHood] = useState<boolean>(true);
  const [cutaway, setCutaway] = useState<boolean>(false);
  const [xray, setXray] = useState<boolean>(false);
  const [explodePct, setExplodePct] = useState<number>(0);
  const [showRays, setShowRays] = useState<boolean>(true);
  const [hiddenSubsystems, setHiddenSubsystems] = useState<string[]>([]);
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>('overview');
  const [cinematicCam, setCinematicCam] = useState<boolean>(true);

  // Design & Printability State
  const [designs, setDesigns] = useState<BuiltinDesignItem[]>([]);
  const [selectedDesignName, setSelectedDesignName] = useState<string>('SKY130 / 130 nm 6T SRAM Bitcell');
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadMeta, setUploadMeta] = useState<UploadInspectResult | null>(null);
  const [cellName, setCellName] = useState<string>('TOP');
  const [layerFilterStr, setLayerFilterStr] = useState<string>('all');
  const [windowWidthUm, setWindowWidthUm] = useState<number>(1.024);
  const [threshold, setThreshold] = useState<number>(0.5);
  const [invertPolarity, setInvertPolarity] = useState<boolean>(false);

  const [sourceMode, setSourceMode] = useState<string>('Auto');
  const [defocusNm, setDefocusNm] = useState<number>(0);
  const [runDilt, setRunDilt] = useState<boolean>(true);
  const [diltIters, setDiltIters] = useState<number>(65);
  const [barcEnabled, setBarcEnabled] = useState<boolean>(true);
  const [substrate, setSubstrate] = useState<string>('Bare Silicon');

  const [audit, setAudit] = useState<PrintabilityResponse | null>(null);
  const [isSimulating, setIsSimulating] = useState<boolean>(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  // Playback Timeline State (0..1)
  const [progress, setProgress] = useState<number>(0.0);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [speed, setSpeed] = useState<number>(1.0);

  // Engineering Drawer, Comparison & STOP Crash-Test
  const [drawerOpen, setDrawerOpen] = useState<boolean>(false);
  const [compareRows, setCompareRows] = useState<CompareRow[] | null>(null);
  const [comparingAll, setComparingAll] = useState<boolean>(false);
  const [stopResult, setStopResult] = useState<StopResponse | null>(null);
  const [runningStop, setRunningStop] = useState<boolean>(false);

  // MP4 Video Export State
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const [exportingMp4, setExportingMp4] = useState<boolean>(false);
  const [exportStatus, setExportStatus] = useState<string | null>(null);

  useEffect(() => {
    document.documentElement.classList.toggle('theme-dark', theme === 'dark');
    document.documentElement.classList.toggle('dark', theme === 'dark');
  }, [theme]);

  useEffect(() => {
    (async () => {
      try {
        const [mList, dList] = await Promise.all([fetchMachines(), fetchDesigns()]);
        setMachines(mList);
        setDesigns(dList);
        const flagship = mList.find((m) => m.profile.preset_id === 'flagship_b2_266') || mList[0];
        if (flagship) setActiveMachine(flagship);
      } catch (e) {
        setErrorBanner(e instanceof Error ? e.message : 'Failed to connect to NexaCore backend API');
      }
    })();
  }, []);

  useEffect(() => {
    if (!activeMachine) return;
    let active = true;
    setLoadingCad(true);
    fetchCadBundle(activeMachine.profile, includeHood)
      .then(({ glbBuffer: buf, metadata }) => {
        if (!active) return;
        setGlbBuffer(buf);
        setCadMeta(metadata);
      })
      .catch((e) => {
        if (active) setErrorBanner(e instanceof Error ? e.message : 'Failed to load 3D CAD geometry');
      })
      .finally(() => {
        if (active) setLoadingCad(false);
      });
    return () => {
      active = false;
    };
  }, [activeMachine, includeHood]);

  useEffect(() => {
    if (!isPlaying) return;
    let raf = 0;
    let last = performance.now();
    const baseCycleSec = 22.0;

    const step = (now: number) => {
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      setProgress((prev) => {
        const next = prev + (dt * speed) / baseCycleSec;
        if (next >= 1.0) {
          setIsPlaying(false);
          return 1.0;
        }
        return next;
      });
      raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [isPlaying, speed]);

  const parseLayerFilter = useCallback((): [number, number] | null => {
    if (!layerFilterStr || layerFilterStr === 'all') return null;
    const parts = layerFilterStr.split(':').map((x) => Number(x));
    return parts.length === 2 && parts.every((n) => Number.isFinite(n)) ? [parts[0], parts[1]] : null;
  }, [layerFilterStr]);

  const triggerSimulation = useCallback(
    async (
      machineOverride?: MachineEntry,
      builtinNameOverride?: string,
      upFileOverride?: File | null,
      autoPlay: boolean = true
    ) => {
      const targetMachine = machineOverride || activeMachine;
      if (!targetMachine) return;

      const fileToUse = upFileOverride !== undefined ? upFileOverride : uploadFile;
      const nameToUse = builtinNameOverride ?? selectedDesignName;

      setIsSimulating(true);
      setErrorBanner(null);
      try {
        const res = await simulatePrintability({
          profile: targetMachine.profile,
          designName: nameToUse,
          uploadFile: fileToUse,
          cellName,
          layerFilter: parseLayerFilter(),
          windowWidthUm,
          threshold,
          invertPolarity,
          sourceMode,
          defocusNm,
          runDilt,
          diltIters,
          barcEnabled,
          substrateName: substrate,
        });
        setAudit(res);
        setCompareRows(null);
        if (autoPlay) {
          setProgress(0.0);
          setIsPlaying(true);
        }
      } catch (e) {
        setErrorBanner(e instanceof Error ? e.message : 'Lithography simulation failed');
      } finally {
        setIsSimulating(false);
      }
    },
    [
      activeMachine,
      uploadFile,
      selectedDesignName,
      cellName,
      parseLayerFilter,
      windowWidthUm,
      threshold,
      invertPolarity,
      sourceMode,
      defocusNm,
      runDilt,
      diltIters,
      barcEnabled,
      substrate,
    ]
  );

  const handleSelectMachine = (entry: MachineEntry) => {
    setActiveMachine(entry);
    setHasChosenMachine(true);
    setModalOpen(false);
    setStopResult(null);
    triggerSimulation(entry, selectedDesignName, uploadFile, true);
  };

  const handleSelectBuiltin = (name: string) => {
    setUploadFile(null);
    setUploadMeta(null);
    setSelectedDesignName(name);
    const meta = designs.find((d) => d.name === name);
    if (meta) setWindowWidthUm(meta.window_width_um);
    triggerSimulation(activeMachine ?? undefined, name, null, true);
  };

  const handleUploadReady = (file: File, meta: UploadInspectResult) => {
    setUploadFile(file);
    setUploadMeta(meta);
    if (meta.kind === 'gds') {
      const defCell = meta.default_cell || meta.cell_names?.[0] || 'TOP';
      setCellName(defCell);
      setLayerFilterStr('all');
      const bb = meta.bbox_um_by_cell?.[defCell];
      if (bb) {
        const span = Math.max(bb[2] - bb[0], bb[3] - bb[1], 1.024);
        setWindowWidthUm(Number(Math.min(10.0, Math.max(0.5, span)).toFixed(2)));
      }
    }
    triggerSimulation(activeMachine ?? undefined, file.name, file, true);
  };

  const handleCompareAll = async () => {
    setComparingAll(true);
    try {
      const res = await compareDesignAllMachines(selectedDesignName, uploadFile, {
        cellName,
        layerFilter: parseLayerFilter(),
        windowWidthUm,
        threshold,
        invertPolarity,
      });
      setCompareRows(res.rows);
    } catch (e) {
      setErrorBanner(e instanceof Error ? e.message : '4-machine benchmark failed');
    } finally {
      setComparingAll(false);
    }
  };

  const handleRunStop = async (opts: {
    scenarioName: string;
    bridgeMaterial?: string;
    coldplatesOn?: boolean;
    isolatorsOn?: boolean;
    remoteLaserOn?: boolean;
    autofocusMode?: string;
    floorClass?: string;
    soakTimeHr?: number;
    fiducialRecalOn?: boolean;
  }) => {
    if (!activeMachine) return;
    setRunningStop(true);
    setErrorBanner(null);
    try {
      const res = await simulateStopCrashTest({
        profile: activeMachine.profile,
        designName: selectedDesignName,
        auditId: audit?.audit_id ?? null,
        ...opts,
      });
      setStopResult(res);
    } catch (e) {
      setErrorBanner(e instanceof Error ? e.message : 'STOP crash-test failed');
    } finally {
      setRunningStop(false);
    }
  };

  const toggleSubsystem = (sub: string) => {
    setHiddenSubsystems((prev) =>
      prev.includes(sub) ? prev.filter((s) => s !== sub) : [...prev, sub]
    );
  };

  useEffect(() => {
    if (!exportingMp4) return;
    if (isPlaying) {
      setExportStatus(`Recording ${Math.round(progress * 100)}%`);
    } else if (progress >= 0.999 && recorderRef.current && recorderRef.current.state === 'recording') {
      recorderRef.current.stop();
    }
  }, [exportingMp4, isPlaying, progress]);

  const handleExportMp4 = () => {
    if (exportingMp4) return;
    const canvas = canvasRef.current;
    if (!canvas || typeof canvas.captureStream !== 'function' || typeof MediaRecorder === 'undefined') {
      setErrorBanner('Video recording is not supported in this browser.');
      return;
    }

    const candidates = [
      'video/mp4;codecs=avc1',
      'video/mp4',
      'video/webm;codecs=vp9',
      'video/webm;codecs=vp8',
      'video/webm',
    ];
    const mimeType = candidates.find((m) => MediaRecorder.isTypeSupported(m)) || '';

    try {
      const stream = canvas.captureStream(30);
      const chunks: Blob[] = [];
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 8_000_000 })
        : new MediaRecorder(stream, { videoBitsPerSecond: 8_000_000 });

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) chunks.push(ev.data);
      };

      recorder.onstop = async () => {
        recorderRef.current = null;
        stream.getTracks().forEach((t) => t.stop());
        try {
          const recType = recorder.mimeType || mimeType || 'video/webm';
          const rawBlob = new Blob(chunks, { type: recType });
          const presetId = activeMachine?.profile.preset_id || 'litho';
          const fileName = `nexacore_${presetId}_simulation.mp4`;

          let finalBlob = rawBlob;
          if (!recType.includes('mp4')) {
            setExportStatus('Encoding MP4...');
            finalBlob = await exportVideoAsMp4(rawBlob, fileName);
          }

          const url = URL.createObjectURL(finalBlob);
          const a = document.createElement('a');
          a.href = url;
          a.download = fileName;
          document.body.appendChild(a);
          a.click();
          a.remove();
          URL.revokeObjectURL(url);
        } catch (err) {
          setErrorBanner(err instanceof Error ? err.message : 'MP4 export failed');
        } finally {
          setExportingMp4(false);
          setExportStatus(null);
        }
      };

      recorderRef.current = recorder;
      setExportingMp4(true);
      setExportStatus('Recording 0%');
      setErrorBanner(null);
      setProgress(0.0);
      setIsPlaying(true);
      recorder.start(250);
    } catch (err) {
      setExportingMp4(false);
      setExportStatus(null);
      setErrorBanner(err instanceof Error ? err.message : 'Failed to start video recording');
    }
  };

  return (
    <div className="relative h-screen w-screen overflow-hidden select-none">
      {/* Full-Viewport 3D CAD Centerpiece */}
      <LithoViewport3D
        theme={theme}
        glbBuffer={glbBuffer}
        metadata={cadMeta}
        progress={progress}
        isPlaying={isPlaying}
        cinematicCam={cinematicCam}
        onUserOrbitStart={() => setCinematicCam(false)}
        cutaway={cutaway}
        xray={xray}
        explodePct={explodePct}
        showRays={showRays}
        hiddenSubsystems={hiddenSubsystems}
        cameraPreset={cameraPreset}
        audit={audit}
        runDilt={runDilt}
        onCanvasReady={(c) => {
          canvasRef.current = c;
        }}
      />

      {/* Top Minimal Floating Header Bar */}
      <header className="pointer-events-none fixed inset-x-0 top-0 z-20 flex items-center justify-between px-4 py-3">
        <div className="pointer-events-auto flex items-center gap-2.5">
          <div className="hud-glass rounded-xl px-3.5 py-2 flex items-center gap-2.5">
            <div className="h-2 w-2 rounded-full bg-sky-500 shadow-[0_0_8px_rgba(2,132,199,0.6)]" />
            <span className="text-xs sm:text-sm font-semibold tracking-tight text-main">
              NexaCore Litho Studio
            </span>
          </div>

          {activeMachine && (
            <button
              type="button"
              onClick={() => setModalOpen(true)}
              className="hud-glass rounded-xl px-3 py-2 flex items-center gap-2 text-xs hover:border-sky-500/50 transition group"
            >
              <Cpu className="h-3.5 w-3.5 text-sky-600" />
              <span className="font-medium text-main">{activeMachine.profile.display_name}</span>
              <span className="hidden sm:inline font-mono text-[11px] text-muted tabular-nums">
                {activeMachine.profile.wavelength_nm.toFixed(0)}nm · NA {activeMachine.profile.na_image.toFixed(2)} · $
                {activeMachine.bom_total_usd.toLocaleString()}
              </span>
              <span className="text-[11px] font-medium text-sky-600 group-hover:underline">Switch</span>
            </button>
          )}
        </div>

        <div className="pointer-events-auto flex items-center gap-2">
          {loadingCad && (
            <div className="hud-glass rounded-lg px-3 py-1.5 flex items-center gap-2 text-[11px] text-sky-600">
              <RefreshCw className="h-3 w-3 animate-spin" />
              Loading 3D...
            </div>
          )}
          <button
            type="button"
            onClick={() => setTheme((t) => (t === 'light' ? 'dark' : 'light'))}
            className="hud-glass rounded-xl p-2 text-sub hover:text-main transition"
            title={theme === 'light' ? 'Switch to Dark Theme' : 'Switch to Light Theme'}
            aria-label="Toggle theme"
          >
            {theme === 'light' ? <Moon className="h-4 w-4" /> : <Sun className="h-4 w-4" />}
          </button>
          <button
            type="button"
            onClick={() => setDrawerOpen((v) => !v)}
            className={`hud-glass rounded-xl px-3.5 py-2 inline-flex items-center gap-2 text-xs font-medium transition ${
              drawerOpen ? 'border-sky-500/50 text-sky-600 dark:text-sky-300' : 'text-main hover:border-sky-500/35'
            }`}
          >
            <SlidersHorizontal className="h-3.5 w-3.5 text-sky-600" />
            <span className="hidden sm:inline">Engineering Inspector</span>
          </button>
        </div>
      </header>

      {/* Error Toast */}
      {errorBanner && (
        <div className="fixed top-16 left-1/2 -translate-x-1/2 z-40 rounded-xl border border-red-500/40 bg-red-600 text-white px-4 py-2 text-xs shadow-lg flex items-center gap-3">
          <span>{errorBanner}</span>
          <button type="button" onClick={() => setErrorBanner(null)} className="underline">
            Dismiss
          </button>
        </div>
      )}

      {/* Left Floating Design & Mask Dock */}
      <div className="fixed top-16 left-4 z-20">
        <DesignDock
          designs={designs}
          selectedDesignName={selectedDesignName}
          onSelectBuiltin={handleSelectBuiltin}
          uploadFile={uploadFile}
          uploadMeta={uploadMeta}
          onUploadReady={handleUploadReady}
          onClearUpload={() => {
            setUploadFile(null);
            setUploadMeta(null);
          }}
          cellName={cellName}
          onCellNameChange={setCellName}
          layerFilterStr={layerFilterStr}
          onLayerFilterChange={setLayerFilterStr}
          windowWidthUm={windowWidthUm}
          onWindowWidthChange={setWindowWidthUm}
          threshold={threshold}
          onThresholdChange={setThreshold}
          invertPolarity={invertPolarity}
          onInvertPolarityChange={setInvertPolarity}
          runDilt={runDilt}
          onRunDiltChange={setRunDilt}
          isSimulating={isSimulating}
          onRunPrint={() => triggerSimulation()}
          audit={audit}
          onOpenInspector={() => setDrawerOpen(true)}
        />
      </div>

      {/* Bottom-Right Live Nanoscale Wafer Die Magnifier Inset */}
      {activeMachine && (
        <div className="fixed bottom-24 right-4 z-20 hidden sm:block">
          <WaferMagnifierInset
            progress={progress}
            profile={activeMachine.profile}
            audit={audit}
            runDilt={runDilt}
          />
        </div>
      )}

      {/* Bottom Floating Cinema Playback & View Control Bar */}
      <div className="fixed bottom-3 inset-x-4 z-20 pointer-events-none">
        <div className="pointer-events-auto">
          <PlaybackBar
            progress={progress}
            isPlaying={isPlaying}
            speed={speed}
            onTogglePlay={() => {
              if (progress >= 0.995) {
                setProgress(0);
                setIsPlaying(true);
              } else {
                setIsPlaying((v) => !v);
              }
            }}
            onReplay={() => {
              setProgress(0);
              setIsPlaying(true);
            }}
            onSeek={(t) => {
              setIsPlaying(false);
              setProgress(t);
            }}
            onSpeedChange={setSpeed}
            cinematicCam={cinematicCam}
            onToggleCinematicCam={() => setCinematicCam((v) => !v)}
            cameraPreset={cameraPreset}
            onCameraPresetChange={(preset) => {
              setCinematicCam(false);
              setCameraPreset(preset);
            }}
            cutaway={cutaway}
            onToggleCutaway={() => setCutaway((v) => !v)}
            xray={xray}
            onToggleXray={() => setXray((v) => !v)}
            explodePct={explodePct}
            onToggleExplode={() => setExplodePct((v) => (v > 0 ? 0 : 45))}
            showRays={showRays}
            onToggleRays={() => setShowRays((v) => !v)}
            exportingMp4={exportingMp4}
            exportStatus={exportStatus}
            onExportMp4={handleExportMp4}
          />
        </div>
      </div>

      {/* Slide-Over Technical Engineering Inspector */}
      <EngineeringDrawer
        open={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        machine={activeMachine}
        cadMeta={cadMeta}
        audit={audit}
        sourceMode={sourceMode}
        onSourceModeChange={setSourceMode}
        defocusNm={defocusNm}
        onDefocusChange={setDefocusNm}
        diltIters={diltIters}
        onDiltItersChange={setDiltIters}
        barcEnabled={barcEnabled}
        onBarcEnabledChange={setBarcEnabled}
        substrate={substrate}
        onSubstrateChange={setSubstrate}
        onReRunAudit={() => triggerSimulation(undefined, undefined, undefined, true)}
        isSimulating={isSimulating}
        compareRows={compareRows}
        comparingAll={comparingAll}
        onCompareAll={handleCompareAll}
        stopResult={stopResult}
        runningStop={runningStop}
        onRunStop={handleRunStop}
        explodePct={explodePct}
        onExplodeChange={setExplodePct}
        cutaway={cutaway}
        onCutawayChange={setCutaway}
        xray={xray}
        onXrayChange={setXray}
        includeHood={includeHood}
        onIncludeHoodChange={setIncludeHood}
        hiddenSubsystems={hiddenSubsystems}
        onToggleSubsystem={toggleSubsystem}
      />

      {/* First-Visit Machine Selector Modal */}
      <MachineModal
        open={modalOpen}
        theme={theme}
        machines={machines}
        activeMachine={activeMachine}
        canDismiss={hasChosenMachine}
        onSelect={handleSelectMachine}
        onClose={() => setModalOpen(false)}
      />
    </div>
  );
}

export default App;
