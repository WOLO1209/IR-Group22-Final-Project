#!/usr/bin/env bash
# Examiner demonstration only. Build the evaluated package before running.
set -e
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
world=$(mktemp --suffix=.sdf /tmp/group22-s1-XXXXXXXX)
trap 'rm -f -- "$world"' EXIT
python3 - "$root/group22_ws/src/warehouse_sim" "$world" <<'PY'
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

package = Path(sys.argv[1])
world = ET.parse(package / "worlds/warehouse_a.sdf")
fixture = ET.parse(package / "models/fire/model.sdf").getroot().find("model")
fixture.set("name", "nav_eval_thermal_1")
pose = ET.Element("pose")
pose.text = "-5.60 -1.50 0 0 0 0"
fixture.insert(0, pose)
fixture.find("link/visual/plugin/temperature").text = "473.15"
world.getroot().find("world").append(fixture)
world.write(sys.argv[2], encoding="utf-8", xml_declaration=True)
PY
"$root/scripts/mixed_hazard_session.sh" "$@" "world:=$world" \
  x:=-4.0 y:=0.0 yaw:=0.0 random_hazards:=false hazard_discovery:=false box_discovery:=false
