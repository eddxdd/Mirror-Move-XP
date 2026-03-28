from __future__ import annotations

import logging
import tempfile
import traceback
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException

logger = logging.getLogger(__name__)
from fastapi.middleware.cors import CORSMiddleware

from .analyzer import analyze_map
from .exporter import serialize_rxdata_with_ruby, write_map_json
from .models import (
    AnalysisResult,
    AnalyzeRequest,
    AnalyzeResponse,
    ExportRequest,
    ExportResponse,
    JobStatus,
)
from .rxdata_writer import write_map_rxdata_python

app = FastAPI(title="Mirror Move XP Engine", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory stores for v1.
# Good enough for a local single-user desktop flow.
_job_status: dict[str, JobStatus] = {}
_job_results: dict[str, AnalysisResult] = {}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(payload: AnalyzeRequest) -> AnalyzeResponse:
    # We keep a job id even though work is currently synchronous.
    # This keeps the API shape ready for background workers later.
    job_id = str(uuid.uuid4())
    _job_status[job_id] = JobStatus(job_id=job_id, status="running", progress=0.1, stage="preprocess")

    out_dir = Path(tempfile.gettempdir()) / "mirror_move_xp" / job_id
    try:
        result = analyze_map(
            screenshot_path=payload.screenshot_path,
            tileset_path=payload.tileset_path,
            output_dir=str(out_dir),
            top_k=payload.top_k,
            autotiles_dir=payload.autotiles_dir,
            tilesets_rxdata_path=payload.tilesets_rxdata_path,
            tileset_id_for_autotiles=payload.tileset_id_for_autotiles,
            autotile_basenames=payload.autotile_basenames,
            screenshot_tile_px=payload.screenshot_tile_px,
            grid_offset_x=payload.grid_offset_x,
            grid_offset_y=payload.grid_offset_y,
            map_width_tiles=payload.map_width_tiles,
            map_height_tiles=payload.map_height_tiles,
            tileset_metadata_path=payload.tileset_metadata_path,
            use_clip=payload.use_clip,
            terrain_priors_path=payload.terrain_priors_path,
        )
        parsed = AnalysisResult(
            width=result.width,
            height=result.height,
            layers=result.layers,
            confidence=result.confidence,
            render_preview_path=result.preview_path,
            source_tile_px=result.source_tile_px,
            grid_offset_x=result.grid_offset_x,
            grid_offset_y=result.grid_offset_y,
        )
        _job_results[job_id] = parsed
        _job_status[job_id] = JobStatus(job_id=job_id, status="completed", progress=1.0, stage="done")
        return AnalyzeResponse(job_id=job_id, result=parsed)
    except Exception as exc:  # noqa: BLE001
        tb = traceback.format_exc()
        logger.error("analyze_map failed:\n%s", tb)
        # Include the full traceback in the HTTP detail so the UI can show it.
        detail = f"{exc}\n\n--- traceback ---\n{tb}"
        _job_status[job_id] = JobStatus(
            job_id=job_id,
            status="failed",
            progress=1.0,
            stage="error",
            message=detail,
        )
        raise HTTPException(status_code=400, detail=detail) from exc


@app.get("/jobs/{job_id}", response_model=JobStatus)
def get_job_status(job_id: str) -> JobStatus:
    status = _job_status.get(job_id)
    if not status:
        raise HTTPException(status_code=404, detail="Job not found.")
    return status


@app.post("/export", response_model=ExportResponse)
def export(payload: ExportRequest) -> ExportResponse:
    result = _job_results.get(payload.job_id)
    if not result:
        raise HTTPException(status_code=404, detail="Result not found for job.")

    out_dir = Path(payload.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = write_map_json(
        output_dir=str(out_dir),
        map_id=payload.map_id,
        width=result.width,
        height=result.height,
        layers=result.layers,
        confidence=result.confidence,
    )
    rxdata_path = str(out_dir / f"Map{payload.map_id:03d}.rxdata")
    serializer_script = str(Path(__file__).parent / "ruby" / "serialize_map.rb")
    try:
        # Preferred path for desktop users: pure Python rxdata export (no Ruby dependency).
        output_path = write_map_rxdata_python(
            output_path=rxdata_path,
            width=result.width,
            height=result.height,
            tileset_id=1,
            layers=result.layers,
        )
        serializer = "python_rxdata"
    except Exception:  # noqa: BLE001
        # Fallback to Ruby serializer if Python path fails.
        # Preferred path: emit XP-style Marshal data through Ruby serializer.
        try:
            serialize_rxdata_with_ruby(
                ruby_executable=payload.ruby_executable,
                serializer_script=serializer_script,
                json_path=json_path,
                output_path=rxdata_path,
            )
            serializer = "ruby"
            output_path = rxdata_path
        except Exception:  # noqa: BLE001
            # Safe fallback: still return useful output as JSON model.
            serializer = "json_fallback"
            output_path = json_path

    return ExportResponse(output_path=output_path, serializer=serializer)

