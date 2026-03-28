from __future__ import annotations

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    screenshot_path: str = Field(min_length=1)
    tileset_path: str = Field(min_length=1)
    project_name: str = Field(default="Mirror Move XP")
    top_k: int = Field(default=5, ge=1, le=20)
    # Folder of Graphics/Autotiles PNGs. With `tilesets_rxdata_path`, order follows @autotile_names;
    # otherwise basenames are taken from .png files in the folder (sorted), up to 7 slots.
    autotiles_dir: str = Field(default="")
    tilesets_rxdata_path: str = Field(default="")
    tileset_id_for_autotiles: int = Field(default=1, ge=1, le=999)
    # If set, used instead of names from `tilesets_rxdata_path` (basenames without .png).
    autotile_basenames: list[str] | None = Field(default=None, max_length=16)
    # If set, skip auto grid detection and use this square cell size in screenshot pixels.
    screenshot_tile_px: int | None = Field(default=None, ge=8, le=256)
    # Used with screenshot_tile_px: phase of the grid (0 .. tile_px-1). Ignored when tile_px unset.
    grid_offset_x: int = Field(default=0, ge=0, le=255)
    grid_offset_y: int = Field(default=0, ge=0, le=255)
    # If set (with manual grid), crop extracted cells to this map size in tiles (row-major).
    map_width_tiles: int | None = Field(default=None, ge=1, le=512)
    map_height_tiles: int | None = Field(default=None, ge=1, le=512)
    # Optional JSON of XP tile id -> tags (see tileset_metadata.py). If empty, tries <tileset>.tags.json.
    tileset_metadata_path: str = Field(default="")
    # Enable CLIP semantic similarity scoring (requires torch + transformers).
    use_clip: bool = Field(default=False)
    # Optional JSON from build_terrain_priors.py; if empty, engine loads ~/.mirror_move_xp/priors/terrain_<tileset_md5>.json when present.
    terrain_priors_path: str = Field(default="")


class ExportRequest(BaseModel):
    job_id: str = Field(min_length=1)
    output_dir: str = Field(min_length=1)
    map_id: int = Field(default=1, ge=1, le=999)
    ruby_executable: str = Field(default="ruby")


class JobStatus(BaseModel):
    job_id: str
    status: str
    progress: float = Field(ge=0.0, le=1.0)
    stage: str
    message: str = ""


class AnalysisResult(BaseModel):
    width: int
    height: int
    tile_size: int = 32
    layers: list[list[int]]
    confidence: list[float]
    render_preview_path: str
    # Detected pixels-per-tile in the screenshot (before resizing cells to 32px for matching).
    source_tile_px: int = 32
    grid_offset_x: int = 0
    grid_offset_y: int = 0


class AnalyzeResponse(BaseModel):
    job_id: str
    result: AnalysisResult


class ExportResponse(BaseModel):
    output_path: str
    serializer: str

