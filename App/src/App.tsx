import { useEffect, useMemo, useRef, useState } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import { invoke } from "@tauri-apps/api/core";
import type { AnalysisResult, AnalyzeResponse, ExportResponse } from "../../shared/api-contract";
import { GridAlignPreview } from "./GridAlignPreview";
import "./App.css";

const ENGINE_URL = "http://127.0.0.1:8765";

type WorkspacePaths = {
  workspaceRoot: string;
  graphicsAutotiles: string;
  graphicsTilesets: string;
  graphicsScreenshots: string;
  exportDir: string;
  tilesetsRxdata: string;
  tilesetsRxdataSuggested: string;
};

type LogLevel = "error" | "success" | "info";

type RuntimeLog = {
  level: LogLevel | string;
  message: string;
  ts_unix_ms: number;
};

/** Parent folder of a file path (for opening browse dialogs in the right directory). */
function parentDirectory(filePath: string): string | undefined {
  const t = filePath.trim();
  if (!t) {
    return undefined;
  }
  const i = Math.max(t.lastIndexOf("\\"), t.lastIndexOf("/"));
  if (i <= 0) {
    return undefined;
  }
  return t.slice(0, i);
}

async function postJson<T>(path: string, payload: unknown): Promise<T> {
  // Small helper so every API call uses the same error handling path.
  const response = await fetch(`${ENGINE_URL}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(errorText || `Request failed: ${response.status}`);
  }
  return (await response.json()) as T;
}

type ResultsPanelProps = {
  status: string;
  confidenceSummary: string;
  exportMessage: string;
  result: AnalysisResult | null;
  emptyMessage: string;
  /** When set, plays enter animation (workflow after analyze). */
  animate?: boolean;
};

function ResultsPanel({
  status,
  confidenceSummary,
  exportMessage,
  result,
  emptyMessage,
  animate = false,
}: ResultsPanelProps) {
  return (
    <section
      className={`panel panel-result${animate ? " workflow-inline-results" : ""}`}
      aria-label="Analysis and export results"
    >
      <div className="panel-result-header">
        <h2 className="panel-result-title">Results</h2>
        <p className="panel-result-sub">Map metrics, confidence, and preview path</p>
      </div>
      <p className="meta meta-status">{status}</p>
      <p className="meta meta-confidence">{confidenceSummary}</p>
      {exportMessage ? <p className="meta meta-export-note">{exportMessage}</p> : null}
      {result ? (
        <div className="result-stats">
          <div className="grid grid-result">
            <div className="result-stat">
              <span className="result-stat-label">Width</span>
              <span className="result-stat-value">{result.width}</span>
            </div>
            <div className="result-stat">
              <span className="result-stat-label">Height</span>
              <span className="result-stat-value">{result.height}</span>
            </div>
            <div className="result-stat">
              <span className="result-stat-label">Tile size (XP)</span>
              <span className="result-stat-value">{result.tile_size}</span>
            </div>
            <div className="result-stat">
              <span className="result-stat-label">Screenshot cell</span>
              <span className="result-stat-value">{result.source_tile_px}px</span>
            </div>
            <div className="result-stat result-stat-wide">
              <span className="result-stat-label">Grid offset</span>
              <span className="result-stat-value">
                ({result.grid_offset_x}, {result.grid_offset_y})
              </span>
            </div>
            <div className="result-stat">
              <span className="result-stat-label">Layer cells</span>
              <span className="result-stat-value">{result.layers[0]?.length ?? 0}</span>
            </div>
          </div>
          <p className="meta meta-preview-path">
            <span className="preview-label">Preview image</span>
            {result.render_preview_path}
          </p>
        </div>
      ) : (
        <p className="meta meta-empty-results">{emptyMessage}</p>
      )}
    </section>
  );
}

function App() {
  // Input and result state used by the main workflow.
  const [screenshotPath, setScreenshotPath] = useState("");
  const [tilesetPath, setTilesetPath] = useState("");
  const [autotilesDir, setAutotilesDir] = useState("");
  const [tilesetsRxdataPath, setTilesetsRxdataPath] = useState("");
  const [tilesetIdForAutotiles, setTilesetIdForAutotiles] = useState(1);
  const [outputDir, setOutputDir] = useState("");
  const [jobId, setJobId] = useState("");
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [status, setStatus] = useState("Idle");
  const [busy, setBusy] = useState(false);
  const [activeTask, setActiveTask] = useState<"analyze" | "export" | null>(null);
  const [progressPercent, setProgressPercent] = useState(0);
  const [progressLabel, setProgressLabel] = useState("");
  const progressIntervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const progressCompleteTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const [exportMessage, setExportMessage] = useState("");
  const [nativeLogs, setNativeLogs] = useState<RuntimeLog[]>([]);
  const [uiLogs, setUiLogs] = useState<RuntimeLog[]>([]);
  const [runtimeLogPath, setRuntimeLogPath] = useState("");
  const [graphicsScreenshotsDir, setGraphicsScreenshotsDir] = useState("");
  const [graphicsTilesetsDir, setGraphicsTilesetsDir] = useState("");
  const [graphicsAutotilesDir, setGraphicsAutotilesDir] = useState("");
  const [tilesetsRxdataSuggested, setTilesetsRxdataSuggested] = useState("");
  /** Set once from workspace; used when outputDir is empty so Export works after analyze. */
  const defaultExportDirRef = useRef("");
  const [mainTab, setMainTab] = useState<"workflow" | "results" | "debug">("workflow");
  const WORKFLOW_STEP_COUNT = 3;
  const [workflowStep, setWorkflowStep] = useState(1);
  const [useManualGrid, setUseManualGrid] = useState(true);
  const [useClip, setUseClip] = useState(false);
  const [terrainPriorsPath, setTerrainPriorsPath] = useState("");
  const [logExpanded, setLogExpanded] = useState(false);
  const [manualTilePx, setManualTilePx] = useState(32);
  const [manualOffsetX, setManualOffsetX] = useState(0);
  const [manualOffsetY, setManualOffsetY] = useState(0);
  /** Optional map crop in tiles (both filled or both empty). */
  const [mapTilesW, setMapTilesW] = useState("");
  const [mapTilesH, setMapTilesH] = useState("");

  const addUiLog = (level: LogLevel, message: string): void => {
    setUiLogs((prev) => [
      ...prev,
      { level, message, ts_unix_ms: Date.now() },
    ]);
  };

  const mergedLogs = useMemo(() => {
    // Keep both native logs and UI logs so errors never disappear.
    return [...nativeLogs, ...uiLogs].sort((a, b) => a.ts_unix_ms - b.ts_unix_ms);
  }, [nativeLogs, uiLogs]);

  const confidenceSummary = useMemo(() => {
    // Show quick confidence stats so users can spot risky maps fast.
    if (!result || result.confidence.length === 0) {
      return "No confidence data yet.";
    }
    const avg = result.confidence.reduce((sum, val) => sum + val, 0) / result.confidence.length;
    const lowCount = result.confidence.filter((value) => value < 0.75).length;
    return `Average confidence: ${(avg * 100).toFixed(1)}% | Low-confidence cells: ${lowCount}`;
  }, [result]);

  const canAnalyze = screenshotPath.length > 0 && tilesetPath.length > 0;
  const resolvedExportDir = outputDir.trim() || defaultExportDirRef.current;
  const canExport = jobId.length > 0 && resolvedExportDir.length > 0;
  const showProgressBar = busy || progressLabel.length > 0 || progressPercent > 0;
  const progressDisplayLabel =
    progressLabel.length > 0 ? progressLabel : busy ? "Working…" : "";

  const clearProgressAnimation = (): void => {
    if (progressIntervalRef.current !== null) {
      window.clearInterval(progressIntervalRef.current);
      progressIntervalRef.current = null;
    }
    if (progressCompleteTimerRef.current !== null) {
      window.clearTimeout(progressCompleteTimerRef.current);
      progressCompleteTimerRef.current = null;
    }
  };

  const startProgressAnimation = (label: string, asymptote = 90): void => {
    clearProgressAnimation();
    setProgressLabel(label);
    setProgressPercent(0);
    progressIntervalRef.current = window.setInterval(() => {
      setProgressPercent((p) => {
        if (p >= asymptote) {
          return asymptote;
        }
        const delta = Math.max(0.35, (asymptote - p) * 0.038);
        return Math.min(asymptote, p + delta);
      });
    }, 85);
  };

  const finishProgressSuccess = (): void => {
    clearProgressAnimation();
    setProgressPercent(100);
    setProgressLabel("Complete");
    progressCompleteTimerRef.current = window.setTimeout(() => {
      setProgressPercent(0);
      setProgressLabel("");
      progressCompleteTimerRef.current = null;
    }, 1400);
  };

  const finishProgressError = (): void => {
    clearProgressAnimation();
    setProgressPercent(0);
    setProgressLabel("");
  };

  useEffect(() => {
    return () => clearProgressAnimation();
  }, []);

  // Resolve Graphics/* and Exports next to the engine (Mirror Move XP root).
  useEffect(() => {
    void invoke<WorkspacePaths>("get_workspace_paths")
      .then((p) => {
        setGraphicsScreenshotsDir(p.graphicsScreenshots);
        setGraphicsTilesetsDir(p.graphicsTilesets);
        setGraphicsAutotilesDir(p.graphicsAutotiles);
        setAutotilesDir(p.graphicsAutotiles);
        setTilesetsRxdataSuggested(p.tilesetsRxdataSuggested);
        defaultExportDirRef.current = p.exportDir;
        setOutputDir((prev) => (prev.trim().length > 0 ? prev : p.exportDir));
        if (p.tilesetsRxdata.length > 0) {
          setTilesetsRxdataPath(p.tilesetsRxdata);
        }
        addUiLog("info", `Workspace: ${p.workspaceRoot}`);
      })
      .catch(() => {
        /* e.g. Vite-only dev without Tauri */
      });
  }, []);

  // Poll runtime logs from native side so users can debug failures.
  useEffect(() => {
    const readRuntimeData = async (): Promise<void> => {
      try {
        const logs = await invoke<RuntimeLog[]>("get_runtime_logs");
        const path = await invoke<string>("get_runtime_log_file_path");
        setNativeLogs(logs);
        setRuntimeLogPath(path);
      } catch (error) {
        setUiLogs((prev) => [
          ...prev,
          {
            level: "error",
            message: `Failed to read runtime logs: ${(error as Error).message}`,
            ts_unix_ms: Date.now(),
          },
        ]);
      }
    };
    void readRuntimeData();
    const handle = window.setInterval(() => {
      void readRuntimeData();
    }, 1500);
    return () => window.clearInterval(handle);
  }, []);

  const pickScreenshot = async (): Promise<void> => {
    // Open native file picker for screenshot images.
    const selected = await open({
      multiple: false,
      directory: false,
      defaultPath: (parentDirectory(screenshotPath) ?? graphicsScreenshotsDir) || undefined,
      filters: [{ name: "Images", extensions: ["png", "jpg", "jpeg", "bmp", "webp"] }],
    });
    if (typeof selected === "string") {
      setScreenshotPath(selected);
      addUiLog("info", `Screenshot selected: ${selected}`);
    } else {
      addUiLog("info", "Screenshot selection cancelled.");
    }
  };

  const pickAutotilesFolder = async (): Promise<void> => {
    const selected = await open({
      multiple: false,
      directory: true,
      defaultPath: (autotilesDir.trim() || graphicsAutotilesDir) || undefined,
    });
    if (typeof selected === "string") {
      setAutotilesDir(selected);
      addUiLog("info", `Autotiles folder: ${selected}`);
    } else {
      addUiLog("info", "Autotiles folder selection cancelled.");
    }
  };

  const pickTilesetsRxdata = async (): Promise<void> => {
    const selected = await open({
      multiple: false,
      directory: false,
      defaultPath: tilesetsRxdataPath.trim() || tilesetsRxdataSuggested || undefined,
      filters: [{ name: "RPG Maker Data", extensions: ["rxdata"] }],
    });
    if (typeof selected === "string") {
      setTilesetsRxdataPath(selected);
      addUiLog("info", `Tilesets.rxdata: ${selected}`);
    } else {
      addUiLog("info", "Tilesets.rxdata selection cancelled.");
    }
  };

  const pickTileset = async (): Promise<void> => {
    // Open native file picker for the tileset image.
    const selected = await open({
      multiple: false,
      directory: false,
      defaultPath: (parentDirectory(tilesetPath) ?? graphicsTilesetsDir) || undefined,
      filters: [{ name: "Images", extensions: ["png", "jpg", "jpeg", "bmp", "webp"] }],
    });
    if (typeof selected === "string") {
      setTilesetPath(selected);
      addUiLog("info", `Tileset selected: ${selected}`);
    } else {
      addUiLog("info", "Tileset selection cancelled.");
    }
  };

  const pickOutputFolder = async (): Promise<void> => {
    // Open native folder picker for export destination.
    const selected = await open({
      multiple: false,
      directory: true,
      defaultPath: outputDir.trim() || defaultExportDirRef.current || undefined,
    });
    if (typeof selected === "string") {
      setOutputDir(selected);
      addUiLog("info", `Export folder selected: ${selected}`);
    } else {
      addUiLog("info", "Export folder selection cancelled.");
    }
  };

  const checkEngineHealth = async (): Promise<void> => {
    // Early check so users get clear error if backend is unreachable.
    const response = await fetch(`${ENGINE_URL}/health`);
    if (!response.ok) {
      throw new Error(`Engine health check failed: ${response.status}`);
    }
  };

  const runAnalysis = async (): Promise<void> => {
    if (!canAnalyze) return;
    setBusy(true);
    setActiveTask("analyze");
    setExportMessage("");
    setStatus("Analyzing screenshot and tileset...");
    startProgressAnimation("Analyzing map…", 88);
    addUiLog("info", "Starting analysis request...");
    try {
      await checkEngineHealth();
      // Kick off map analysis in the local Python engine.
      const analyzePayload: Record<string, unknown> = {
        screenshot_path: screenshotPath,
        tileset_path: tilesetPath,
        project_name: "Mirror Move XP",
        top_k: 5,
      };
      const autotilesResolved = autotilesDir.trim() || graphicsAutotilesDir;
      if (autotilesResolved.length > 0) {
        analyzePayload.autotiles_dir = autotilesResolved;
      }
      if (tilesetsRxdataPath.trim().length > 0) {
        analyzePayload.tilesets_rxdata_path = tilesetsRxdataPath.trim();
        analyzePayload.tileset_id_for_autotiles = tilesetIdForAutotiles;
      }
      if (useManualGrid) {
        const tp = Math.max(8, Math.min(256, Math.round(manualTilePx)));
        analyzePayload.screenshot_tile_px = tp;
        analyzePayload.grid_offset_x = Math.max(0, Math.min(255, Math.round(manualOffsetX)));
        analyzePayload.grid_offset_y = Math.max(0, Math.min(255, Math.round(manualOffsetY)));
      }
      const mw = mapTilesW.trim();
      const mh = mapTilesH.trim();
      if (mw || mh) {
        if (!mw || !mh) {
          throw new Error("Map size (tiles): enter both width and height, or leave both blank.");
        }
        const w = Number.parseInt(mw, 10);
        const h = Number.parseInt(mh, 10);
        if (
          !Number.isFinite(w) ||
          !Number.isFinite(h) ||
          w < 1 ||
          w > 512 ||
          h < 1 ||
          h > 512
        ) {
          throw new Error("Map size (tiles): use integers from 1 to 512 for width and height.");
        }
        analyzePayload.map_width_tiles = w;
        analyzePayload.map_height_tiles = h;
      }
      if (useClip) {
        analyzePayload.use_clip = true;
      }
      const tp = terrainPriorsPath.trim();
      if (tp.length > 0) {
        analyzePayload.terrain_priors_path = tp;
      }
      const response = await postJson<AnalyzeResponse>("/analyze", analyzePayload);
      setJobId(response.job_id);
      setResult(response.result);
      setOutputDir((prev) => (prev.trim().length > 0 ? prev : defaultExportDirRef.current));
      setStatus(`Done. Map size: ${response.result.width} x ${response.result.height}`);
      addUiLog("success", `Analysis complete. Job id: ${response.job_id}`);
      finishProgressSuccess();
      setWorkflowStep(3);
    } catch (error) {
      setStatus(`Analysis failed: ${(error as Error).message}`);
      setResult(null);
      setJobId("");
      addUiLog("error", `Analysis failed: ${(error as Error).message}`);
      finishProgressError();
    } finally {
      setBusy(false);
      setActiveTask(null);
    }
  };

  const runExport = async (): Promise<void> => {
    if (!canExport) return;
    setBusy(true);
    setActiveTask("export");
    setStatus("Exporting XP map output...");
    startProgressAnimation("Exporting map…", 85);
    addUiLog("info", "Starting export request...");
    try {
      await checkEngineHealth();
      // Export job result to RPG Maker XP map output.
      const response = await postJson<ExportResponse>("/export", {
        job_id: jobId,
        output_dir: resolvedExportDir,
        map_id: 1,
        ruby_executable: "ruby",
      });
      setExportMessage(`Exported with ${response.serializer} serializer: ${response.output_path}`);
      setStatus("Export complete.");
      addUiLog("success", `Export complete: ${response.output_path}`);
      finishProgressSuccess();
    } catch (error) {
      setExportMessage(`Export failed: ${(error as Error).message}`);
      setStatus("Export failed.");
      addUiLog("error", `Export failed: ${(error as Error).message}`);
      finishProgressError();
    } finally {
      setBusy(false);
      setActiveTask(null);
    }
  };

  const clearLogs = async (): Promise<void> => {
    // Clear both native runtime logs and in-UI logs for this app only.
    try {
      await invoke("clear_runtime_logs");
      setNativeLogs([]);
      setUiLogs([
        {
          level: "info",
          message: "Logs cleared by user.",
          ts_unix_ms: Date.now(),
        },
      ]);
      setStatus("Console logs cleared.");
    } catch (error) {
      addUiLog("error", `Failed to clear logs: ${(error as Error).message}`);
    }
  };

  return (
    <main className="layout">
      <header className="app-header">
        <h1>Mirror Move XP</h1>
        <p className="app-header-lead">
          Build a 3-layer RPG Maker XP map from a screenshot and tileset image. Uses project folders{" "}
          <code>Graphics/</code> and <code>Exports/</code> next to the engine.
        </p>
      </header>

      <nav className="tab-bar" aria-label="Main sections">
        <button
          type="button"
          role="tab"
          aria-selected={mainTab === "workflow"}
          className={`tab${mainTab === "workflow" ? " tab-active" : ""}`}
          onClick={() => setMainTab("workflow")}
        >
          Workflow
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={mainTab === "results"}
          className={`tab${mainTab === "results" ? " tab-active" : ""}`}
          onClick={() => setMainTab("results")}
        >
          Results
          {result ? <span className="tab-badge" aria-hidden /> : null}
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={mainTab === "debug"}
          className={`tab${mainTab === "debug" ? " tab-active" : ""}`}
          onClick={() => setMainTab("debug")}
        >
          Debug
        </button>
      </nav>

      {showProgressBar ? (
        <section
          className="progress-strip panel"
          aria-busy={busy}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(progressPercent)}
          aria-valuetext={`${progressDisplayLabel} ${Math.round(progressPercent)}%`}
          role="progressbar"
        >
          <div className="progress-track">
            <div
              className={`progress-fill${progressPercent < 100 && progressLabel !== "Complete" ? " progress-fill-active" : ""}`}
              style={{ width: `${Math.min(100, progressPercent)}%` }}
            />
          </div>
          <div className="progress-caption">
            <span>{progressDisplayLabel}</span>
            <button
              type="button"
              className="progress-log-toggle"
              aria-expanded={logExpanded}
              aria-label={logExpanded ? "Hide logs" : "Show logs"}
              onClick={() => setLogExpanded((v) => !v)}
            >
              <span className="progress-log-toggle-label">Logs</span>
              <svg
                className={`progress-log-chevron${logExpanded ? " expanded" : ""}`}
                width="12" height="12" viewBox="0 0 12 12" fill="none"
                aria-hidden="true"
              >
                <path d="M2 4l4 4 4-4" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"/>
              </svg>
            </button>
            <span className="progress-pct">{Math.round(progressPercent)}%</span>
          </div>

          {logExpanded ? (
            <div className="progress-log-drawer">
              {mergedLogs.length === 0 ? (
                <p className="progress-log-empty">No logs yet.</p>
              ) : (
                [...mergedLogs].reverse().map((line, idx) => (
                  <p key={`${line.ts_unix_ms}-${idx}`} className={`console-line ${line.level}`}>
                    [{new Date(line.ts_unix_ms).toLocaleTimeString()}] {line.message}
                  </p>
                ))
              )}
            </div>
          ) : null}
        </section>
      ) : null}

      {mainTab === "workflow" ? (
        <div className="workflow-shell">
          <section className="panel workflow-panel">
            <div className="workflow-step-heading">
              <h2 className="panel-title workflow-step-title">
                {workflowStep === 1 ? "Step 1 — Screenshot & grid" : null}
                {workflowStep === 2 ? "Step 2 — Tileset & analyze" : null}
                {workflowStep === 3 ? "Step 3 — Export" : null}
              </h2>
              <p className="workflow-step-caption">
                {workflowStep === 1
                  ? "Pick the reference map image and align the red grid so cells match the game tiles."
                  : null}
                {workflowStep === 2
                  ? "Point at your tileset and autotile data, then run analysis to build the map layers."
                  : null}
                {workflowStep === 3 ? "Save the generated RPG Maker XP map to your export folder." : null}
              </p>
            </div>

            {workflowStep === 1 ? (
              <div className="workflow-step-body">
                <label>
                  Screenshot path
                  <div className="picker-row">
                    <input
                      value={screenshotPath}
                      onChange={(event) => setScreenshotPath(event.target.value)}
                      placeholder={graphicsScreenshotsDir || "…\\Graphics\\Screenshots\\map.png"}
                    />
                    <button type="button" onClick={pickScreenshot} disabled={busy}>
                      Browse…
                    </button>
                  </div>
                </label>

                <div className="grid-calibration">
                  <label className="checkbox-label">
                    <input
                      type="checkbox"
                      checked={useManualGrid}
                      onChange={(event) => setUseManualGrid(event.target.checked)}
                      disabled={busy}
                    />
                    <span>
                      Manual grid — set tile size and offsets so the red lines match the screenshot (zoom /
                      resolution). Uncheck to let the engine auto-detect the grid during analysis.
                    </span>
                  </label>
                  {screenshotPath.trim().length > 0 ? (
                    <div className="grid-calibration-body grid-preview-always">
                      {!useManualGrid ? (
                        <p className="meta grid-align-hint workflow-grid-preview-note">
                          Preview uses a 32px grid at (0,0) for reference only. Turn on manual grid to match your
                          screenshot and control analysis.
                        </p>
                      ) : null}
                      <GridAlignPreview
                        filePath={screenshotPath}
                        tilePx={useManualGrid ? manualTilePx : 32}
                        offsetX={useManualGrid ? manualOffsetX : 0}
                        offsetY={useManualGrid ? manualOffsetY : 0}
                        onAlignClick={
                          useManualGrid
                            ? (ox, oy) => {
                                setManualOffsetX(ox);
                                setManualOffsetY(oy);
                              }
                            : undefined
                        }
                      />
                    </div>
                  ) : null}
                  {useManualGrid ? (
                    <div className="grid-calibration-body">
                      <div className="grid-align-controls">
                        <label>
                          Tile size (px)
                          <div className="grid-align-slider-row">
                            <input
                              type="range"
                              min={8}
                              max={64}
                              value={Math.min(64, Math.max(8, manualTilePx))}
                              onChange={(event) => {
                                const v = Number(event.target.value) || 16;
                                setManualTilePx(v);
                                setManualOffsetX((ox) => Math.min(ox, v - 1));
                                setManualOffsetY((oy) => Math.min(oy, v - 1));
                              }}
                              disabled={busy}
                            />
                            <input
                              type="number"
                              min={8}
                              max={64}
                              className="grid-align-number"
                              value={manualTilePx}
                              onChange={(event) => {
                                const v = Math.min(64, Math.max(8, Number(event.target.value) || 16));
                                setManualTilePx(v);
                                setManualOffsetX((ox) => Math.min(ox, v - 1));
                                setManualOffsetY((oy) => Math.min(oy, v - 1));
                              }}
                              disabled={busy}
                            />
                          </div>
                        </label>
                        <label>
                          Offset X (px)
                          <div className="grid-align-slider-row">
                            <input
                              type="range"
                              min={0}
                              max={Math.max(0, manualTilePx - 1)}
                              value={Math.min(manualOffsetX, manualTilePx - 1)}
                              onChange={(event) => setManualOffsetX(Number(event.target.value) || 0)}
                              disabled={busy}
                            />
                            <input
                              type="number"
                              min={0}
                              max={manualTilePx - 1}
                              className="grid-align-number"
                              value={manualOffsetX}
                              onChange={(event) =>
                                setManualOffsetX(
                                  Math.min(manualTilePx - 1, Math.max(0, Number(event.target.value) || 0)),
                                )
                              }
                              disabled={busy}
                            />
                          </div>
                        </label>
                        <label>
                          Offset Y (px)
                          <div className="grid-align-slider-row">
                            <input
                              type="range"
                              min={0}
                              max={Math.max(0, manualTilePx - 1)}
                              value={Math.min(manualOffsetY, manualTilePx - 1)}
                              onChange={(event) => setManualOffsetY(Number(event.target.value) || 0)}
                              disabled={busy}
                            />
                            <input
                              type="number"
                              min={0}
                              max={manualTilePx - 1}
                              className="grid-align-number"
                              value={manualOffsetY}
                              onChange={(event) =>
                                setManualOffsetY(
                                  Math.min(manualTilePx - 1, Math.max(0, Number(event.target.value) || 0)),
                                )
                              }
                              disabled={busy}
                            />
                          </div>
                        </label>
                        <label>
                          Map size in tiles (optional — crop to W×H from top-left of the grid)
                          <div className="grid-align-map-size-row">
                            <input
                              type="number"
                              min={1}
                              max={512}
                              placeholder="width"
                              className="grid-align-number"
                              value={mapTilesW}
                              onChange={(event) => setMapTilesW(event.target.value)}
                              disabled={busy}
                            />
                            <span className="grid-align-map-x">×</span>
                            <input
                              type="number"
                              min={1}
                              max={512}
                              placeholder="height"
                              className="grid-align-number"
                              value={mapTilesH}
                              onChange={(event) => setMapTilesH(event.target.value)}
                              disabled={busy}
                            />
                          </div>
                        </label>
                      </div>
                      <button
                        type="button"
                        className="button-secondary"
                        disabled={!result || busy}
                        onClick={() => {
                          if (!result) {
                            return;
                          }
                          const tp = Math.min(64, Math.max(8, result.source_tile_px));
                          setManualTilePx(tp);
                          setManualOffsetX(Math.min(tp - 1, Math.max(0, result.grid_offset_x)));
                          setManualOffsetY(Math.min(tp - 1, Math.max(0, result.grid_offset_y)));
                        }}
                      >
                        Copy grid from last analysis
                      </button>
                    </div>
                  ) : screenshotPath.trim().length === 0 ? (
                    <p className="meta workflow-auto-grid-note">Choose a screenshot above to preview the grid.</p>
                  ) : null}
                </div>
              </div>
            ) : null}

            {workflowStep === 2 ? (
              <div className="workflow-step-body">
                <label>
                  Tileset path
                  <div className="picker-row">
                    <input
                      value={tilesetPath}
                      onChange={(event) => setTilesetPath(event.target.value)}
                      placeholder={graphicsTilesetsDir || "…\\Graphics\\Tilesets\\Outside.png"}
                    />
                    <button type="button" onClick={pickTileset} disabled={busy}>
                      Browse…
                    </button>
                  </div>
                </label>
                <label>
                  Autotiles folder — the app reads every image in this folder (not a single file)
                  <div className="picker-row">
                    <input
                      value={autotilesDir}
                      onChange={(event) => setAutotilesDir(event.target.value)}
                      placeholder={graphicsAutotilesDir || "…\\Graphics\\Autotiles"}
                    />
                    <button type="button" onClick={pickAutotilesFolder} disabled={busy}>
                      Browse…
                    </button>
                  </div>
                </label>
                <label>
                  Tilesets.rxdata (optional — autotile filename order)
                  <div className="picker-row picker-row-tileset">
                    <input
                      value={tilesetsRxdataPath}
                      onChange={(event) => setTilesetsRxdataPath(event.target.value)}
                      placeholder={tilesetsRxdataSuggested || "…\\Data\\Tilesets.rxdata"}
                    />
                    <button type="button" onClick={pickTilesetsRxdata} disabled={busy}>
                      Browse…
                    </button>
                    <input
                      type="number"
                      min={1}
                      max={999}
                      title="Tileset id in Tilesets.rxdata (Outside is usually 1)"
                      value={tilesetIdForAutotiles}
                      onChange={(event) => setTilesetIdForAutotiles(Number(event.target.value) || 1)}
                      className="tileset-id-input"
                    />
                  </div>
                </label>

                <label className="checkbox-row clip-toggle" title="Use CLIP semantic embeddings for better tile type accuracy. Slower on first run (downloads ~400 MB model); subsequent runs use cached embeddings.">
                  <input
                    type="checkbox"
                    checked={useClip}
                    onChange={(e) => setUseClip(e.target.checked)}
                  />
                  <span>
                    Use CLIP semantic matching
                    <small> — more accurate, slower first run (~400 MB model download)</small>
                  </span>
                </label>

                <label title="Optional JSON from: python -m mirror_move_xp_engine.build_terrain_priors — biases transitions to match curated maps (e.g. Burmecia). Leave blank to auto-load ~/.mirror_move_xp/priors/terrain_<hash>.json if you built priors against the same Outside.png.">
                  Terrain priors JSON (optional)
                  <input
                    value={terrainPriorsPath}
                    onChange={(e) => setTerrainPriorsPath(e.target.value)}
                    placeholder="Path to terrain_….json (or leave empty for auto-cache)"
                  />
                </label>

                <button
                  className="workflow-primary-action"
                  type="button"
                  disabled={!canAnalyze || busy}
                  onClick={runAnalysis}
                >
                  {busy && activeTask === "analyze" ? "Analyzing…" : busy ? "Busy…" : "Analyze Map"}
                </button>
              </div>
            ) : null}

            {workflowStep === 3 ? (
              <div className="workflow-step-body">
                <label>
                  Output folder (default <code>Exports/</code>)
                  <div className="picker-row">
                    <input
                      value={outputDir}
                      onChange={(event) => setOutputDir(event.target.value)}
                      placeholder="…\\Exports"
                    />
                    <button type="button" onClick={pickOutputFolder} disabled={busy}>
                      Browse...
                    </button>
                  </div>
                </label>
                <button
                  className="workflow-primary-action"
                  type="button"
                  disabled={!canExport || busy}
                  onClick={runExport}
                >
                  {busy && activeTask === "export" ? "Exporting…" : busy ? "Busy…" : "Export Map File"}
                </button>
                <p className="meta">{exportMessage}</p>
              </div>
            ) : null}

            <footer className="workflow-step-footer" aria-label="Workflow steps">
              <button
                type="button"
                className="button-secondary workflow-nav-btn"
                disabled={workflowStep <= 1 || busy}
                onClick={() => setWorkflowStep((s) => Math.max(1, s - 1))}
              >
                Previous step
              </button>
              <span className="workflow-step-indicator">
                Step {workflowStep} of {WORKFLOW_STEP_COUNT}
              </span>
              <button
                type="button"
                className="button-secondary workflow-nav-btn"
                disabled={workflowStep >= WORKFLOW_STEP_COUNT || busy}
                onClick={() => setWorkflowStep((s) => Math.min(WORKFLOW_STEP_COUNT, s + 1))}
              >
                Next step
              </button>
            </footer>
          </section>
          {result ? (
            <ResultsPanel
              key={jobId}
              animate
              status={status}
              confidenceSummary={confidenceSummary}
              exportMessage={exportMessage}
              result={result}
              emptyMessage=""
            />
          ) : null}
        </div>
      ) : null}

      {mainTab === "results" ? (
        <ResultsPanel
          status={status}
          confidenceSummary={confidenceSummary}
          exportMessage={exportMessage}
          result={result}
          emptyMessage="Run Analyze Map (workflow step 2) to see metrics here."
        />
      ) : null}

      {mainTab === "debug" ? (
        <section className="panel panel-debug" aria-label="Debug console">
          <h2 className="panel-title">Debug console</h2>
          <p className="meta meta-debug-lead">Runtime messages and troubleshooting</p>
          <div className="console-toolbar">
            <p className="meta meta-log-path">Log file: {runtimeLogPath || "Loading..."}</p>
            <div className="console-toolbar-actions">
              <button
                type="button"
                className="button-inline"
                title="Copy all log entries to clipboard"
                onClick={() => {
                  const text = mergedLogs
                    .map((l) => `[${new Date(l.ts_unix_ms).toLocaleTimeString()}] ${l.message}`)
                    .join("\n");
                  void navigator.clipboard.writeText(text);
                }}
              >
                <svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true" style={{verticalAlign: "middle", marginRight: 5}}>
                  <rect x="5" y="4" width="9" height="11" rx="1.5" stroke="currentColor" strokeWidth="1.5"/>
                  <path d="M11 4V3a1 1 0 0 0-1-1H3a1 1 0 0 0-1 1v9a1 1 0 0 0 1 1h2" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round"/>
                </svg>
                Copy log
              </button>
              <button
                type="button"
                className="button-inline"
                onClick={() => {
                  void clearLogs();
                }}
              >
                Clear logs
              </button>
            </div>
          </div>
          <div className="console-list">
            {mergedLogs.length === 0 ? (
              <p className="meta">No logs yet.</p>
            ) : (
              mergedLogs.map((line, idx) => (
                <p key={`${line.ts_unix_ms}-${idx}`} className={`console-line ${line.level}`}>
                  [{new Date(line.ts_unix_ms).toLocaleTimeString()}] {line.message}
                </p>
              ))
            )}
          </div>
        </section>
      ) : null}
    </main>
  );
}

export default App;
