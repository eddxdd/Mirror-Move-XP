#!/usr/bin/env python3
"""Build terrain transition priors from RPG Maker XP Data/*.rxdata maps.

Example (Pokémon Essentials / Burmecia project)::

    python -m mirror_move_xp_engine.build_terrain_priors \\
        --data-dir "D:/Games/Burmecia/Data" \\
        --tilesets "D:/Games/Burmecia/Data/Tilesets.rxdata" \\
        --graphic Outside \\
        --output "C:/Users/me/.mirror_move_xp/priors/burmecia_outside.json"

Then either:
  * Pass ``terrain_priors_path`` to the analyze API, or
  * Copy the JSON next to your analysis tileset cache (see terrain_priors.priors_cache_path).

Cross-map edges (optional): JSON file listing which maps connect::

    {
      "edges": [
        {"map_a": 5, "map_b": 12, "edge": "map_a_south_to_map_b_north"}
      ]
    }

Each edge adds vertical transition counts between map_a's bottom row and map_b's top row
(same width).  Helps when routes continue across map boundaries.
"""

from __future__ import annotations

import argparse
import logging
import sys

from .terrain_priors import build_priors_from_data_dir, priors_cache_path, save_priors


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data-dir",
        required=True,
        help="Folder containing Map*.rxdata (e.g. .../Data)",
    )
    ap.add_argument(
        "--tilesets",
        required=True,
        help="Path to Tilesets.rxdata",
    )
    ap.add_argument(
        "--graphic",
        default="Outside",
        help="Tileset graphic name to match (substring of @tileset_name), default Outside",
    )
    ap.add_argument(
        "--edges-json",
        default="",
        help="Optional map_edges.json for cross-map border continuations",
    )
    ap.add_argument(
        "--output",
        default="",
        help="Output JSON path. If omitted, prints path from --tileset-image hash cache.",
    )
    ap.add_argument(
        "--tileset-image",
        default="",
        help="If set with empty --output, write to priors_cache_path(this PNG)",
    )
    args = ap.parse_args()

    edges = args.edges_json.strip() or None
    try:
        model = build_priors_from_data_dir(
            args.data_dir,
            args.tilesets,
            graphic_name=args.graphic,
            edges_json=edges,
        )
    except Exception as exc:
        logging.error("%s", exc)
        return 1

    logging.info(
        "Collected from %d maps: %s …",
        len(model.source_maps),
        model.source_maps[:12],
    )
    out = args.output.strip()
    if not out and args.tileset_image.strip():
        out = str(priors_cache_path(args.tileset_image.strip()))
    if not out:
        logging.error("Specify --output path or --tileset-image for default cache location.")
        return 1
    save_priors(model, out)
    logging.info("Done. Use this file as terrain_priors_path or copy to tileset hash cache.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
