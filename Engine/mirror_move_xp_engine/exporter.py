from __future__ import annotations

import json
import subprocess
from pathlib import Path


def write_map_json(
    output_dir: str,
    map_id: int,
    width: int,
    height: int,
    layers: list[list[int]],
    confidence: list[float],
) -> str:
    # Neutral internal format. Easy to inspect and debug.
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"Map{map_id:03d}.json"
    payload = {
        "map_id": map_id,
        "width": width,
        "height": height,
        "tileset_id": 1,
        "layer_data": layers,
        "confidence": confidence,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return str(json_path)


def serialize_rxdata_with_ruby(
    ruby_executable: str,
    serializer_script: str,
    json_path: str,
    output_path: str,
) -> None:
    # Call external Ruby serializer to produce XP-compatible output.
    cmd = [ruby_executable, serializer_script, json_path, output_path]
    subprocess.run(cmd, check=True, capture_output=True, text=True)

