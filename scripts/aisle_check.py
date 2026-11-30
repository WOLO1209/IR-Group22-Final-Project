"""Check that a clear-run log drove the length of the rack_1/rack_2 aisle."""
import json
import math
import sys

DX, DY = 4.0, 0.0                  # map position minus world position
X0, X1, Y0, Y1 = 1.8, 3.2, -3.0, 3.0   # aisle: rack faces in x, rack ends in y (world)
BOX, R = (2.5, 0.0), 0.22

rows = [json.loads(line) for line in open(sys.argv[1])]
world = lambda p: (p[0] - DX, p[1] - DY)
inside = lambda p: X0 <= p[0] <= X1 and Y0 <= p[1] <= Y1


def dense(points):
    out = []
    for a, b in zip(points, points[1:]):
        n = max(1, int(math.dist(a, b) / 0.1))
        out += [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n)]
    return out + points[-1:]


def spans(points):
    ys = [p[1] for p in points if inside(p)]
    return bool(ys) and min(ys) <= Y0 + 0.5 and max(ys) >= Y1 - 0.5


poses = [world(r["xy"]) for r in rows if r["event"] == "pose"]
plans = [r for r in rows if r["event"] == "plan"]
result = [r for r in rows if r["event"] == "result"]
mid = [p for p in poses if inside(p) and Y0 + 0.3 < p[1] < Y1 - 0.3]
clear = min((min(p[0] - X0, X1 - p[0]) for p in mid), default=float("nan"))
closest = min((math.dist(p, BOX) for p in poses), default=float("nan"))
checks = {
    "Nav2 result SUCCEEDED": bool(result) and result[-1].get("outcome") == "SUCCEEDED",
    "first plan runs the length of the aisle": bool(plans) and spans(dense([world(q) for q in plans[0]["xy"]])),
    "driven path runs the length of the aisle": spans(poses),
    f"clearance to rack faces above {R} m": clear > R,
}
for name, ok in checks.items():
    print(("PASS  " if ok else "FAIL  ") + name)
print(f"closest approach to box site {closest:.2f} m, aisle clearance {clear:.2f} m, {len(poses)} poses")
sys.exit(0 if all(checks.values()) else 1)
