#!/usr/bin/env ruby
# frozen_string_literal: true

require "json"

json_path = ARGV[0]
output_path = ARGV[1]

abort("Usage: serialize_map.rb <map_json> <output_rxdata>") unless json_path && output_path

payload = JSON.parse(File.read(json_path))

# v1 compatibility serializer:
# RPG Maker XP uses Ruby Marshal structures.
# We output a Marshal dump containing the essential map payload fields.
# Some projects may need a stricter RPG::Map object serializer plugin.
map_data = {
  "map_id" => payload["map_id"],
  "width" => payload["width"],
  "height" => payload["height"],
  "tileset_id" => payload["tileset_id"] || 1,
  "layer_data" => payload["layer_data"],
  "confidence" => payload["confidence"]
}

File.binwrite(output_path, Marshal.dump(map_data))
puts("Wrote #{output_path}")

