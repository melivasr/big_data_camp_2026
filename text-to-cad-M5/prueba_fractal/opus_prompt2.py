import cadquery as cq

side = 0.75
thickness = 0.05
big_hole = 0.25
small_hole = 0.0833

result = cq.Workplane("XY").box(side, side, thickness)

result = result.faces(">Z").workplane().rect(big_hole, big_hole).cutThruAll()

pts = [
    (-0.25, -0.25),
    (0, -0.25),
    (0.25, -0.25),
    (-0.25, 0),
    (0.25, 0),
    (-0.25, 0.25),
    (0, 0.25),
    (0.25, 0.25),
]
result = (
    result.faces(">Z")
    .workplane()
    .pushPoints(pts)
    .rect(small_hole, small_hole)
    .cutThruAll()
)
