export interface AnalyzeRequest {
  screenshot_path: string;
  tileset_path: string;
  project_name?: string;
  top_k?: number;
  /** Folder containing Graphics/Autotiles PNGs (e.g. project Graphics/Autotiles). */
  autotiles_dir?: string;
  /** Path to Data/Tilesets.rxdata — used to read @autotile_names order for this tileset. */
  tilesets_rxdata_path?: string;
  /** Tileset index in Tilesets.rxdata (usually 1 for "Outside"). */
  tileset_id_for_autotiles?: number;
  /** Optional explicit autotile basenames; overrides rxdata when provided. */
  autotile_basenames?: string[];
  /** Pixels per map tile in the screenshot (disables auto grid detection when set). */
  screenshot_tile_px?: number;
  /** Grid phase in pixels; used with screenshot_tile_px (0 .. tile_px-1 typical). */
  grid_offset_x?: number;
  grid_offset_y?: number;
  /** Crop extracted grid to this width/height in tiles (both required if either set). */
  map_width_tiles?: number;
  map_height_tiles?: number;
  /** Optional JSON path: XP tile id -> tag strings (roof, tree, …). If omitted, engine tries `<tileset>.tags.json`. */
  tileset_metadata_path?: string;
  /** Enable CLIP semantic similarity scoring (requires torch + transformers; slower first run). */
  use_clip?: boolean;
  /** Optional JSON from build_terrain_priors.py; if omitted, auto-loads cache for this tileset PNG when present. */
  terrain_priors_path?: string;
}

export interface AnalysisResult {
  width: number;
  height: number;
  tile_size: number;
  layers: number[][];
  confidence: number[];
  render_preview_path: string;
  /** Inferred (or overridden) screenshot cell size in pixels before matching at 32px. */
  source_tile_px: number;
  grid_offset_x: number;
  grid_offset_y: number;
}

export interface AnalyzeResponse {
  job_id: string;
  result: AnalysisResult;
}

export interface JobStatus {
  job_id: string;
  status: "running" | "completed" | "failed";
  progress: number;
  stage: string;
  message?: string;
}

export interface ExportRequest {
  job_id: string;
  output_dir: string;
  map_id: number;
  ruby_executable?: string;
}

export interface ExportResponse {
  output_path: string;
  serializer: "python_rxdata" | "ruby" | "json_fallback";
}

