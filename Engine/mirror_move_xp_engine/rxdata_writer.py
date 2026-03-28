from __future__ import annotations

import struct
from pathlib import Path

from rubymarshal.classes import RubyObject, UserDef
from rubymarshal.writer import write as write_ruby_marshal


class TableUserDef(UserDef):
    """Ruby Table userdata payload used by RPG Maker XP maps."""

    def __init__(self, xsize: int, ysize: int, zsize: int, values: list[int]) -> None:
        super().__init__(ruby_class_name="Table")
        self.xsize = xsize
        self.ysize = ysize
        self.zsize = zsize
        self.values = values

    def _dump(self) -> bytes:
        # RGSS Table dump format:
        # [dim, xsize, ysize, zsize, element_count] + int16 values
        dim = 3
        count = len(self.values)
        header = struct.pack("<5L", dim, self.xsize, self.ysize, self.zsize, count)
        body = struct.pack("<" + ("h" * count), *self.values)
        return header + body


def _build_audio_file() -> RubyObject:
    return RubyObject(
        ruby_class_name="RPG::AudioFile",
        attributes={"@name": "", "@volume": 100, "@pitch": 100},
    )


def _flatten_layers_to_table_values(
    width: int,
    height: int,
    layers: list[list[int]],
) -> list[int]:
    # Convert layer arrays into RGSS Table order: x + y*width + z*width*height
    layer_count = 3
    size_per_layer = width * height
    values = [0] * (size_per_layer * layer_count)
    for z in range(layer_count):
        layer = layers[z] if z < len(layers) else [0] * size_per_layer
        for y in range(height):
            for x in range(width):
                src_idx = y * width + x
                dst_idx = x + (y * width) + (z * size_per_layer)
                values[dst_idx] = int(layer[src_idx]) if src_idx < len(layer) else 0
    return values


def write_map_rxdata_python(
    output_path: str,
    width: int,
    height: int,
    tileset_id: int,
    layers: list[list[int]],
) -> str:
    values = _flatten_layers_to_table_values(width=width, height=height, layers=layers)
    table = TableUserDef(xsize=width, ysize=height, zsize=3, values=values)

    map_obj = RubyObject(
        ruby_class_name="RPG::Map",
        attributes={
            "@tileset_id": int(tileset_id),
            "@width": int(width),
            "@height": int(height),
            "@autoplay_bgm": False,
            "@bgm": _build_audio_file(),
            "@autoplay_bgs": False,
            "@bgs": _build_audio_file(),
            "@encounter_list": [],
            "@encounter_step": 30,
            "@data": table,
            "@events": {},
        },
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as handle:
        write_ruby_marshal(handle, map_obj)
    return str(out_path)

