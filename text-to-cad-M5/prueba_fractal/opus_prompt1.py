import cadquery as cq

side = 0.75
thickness = 0.05
cell = side / 3.0
sub_hole = cell / 3.0

result = cq.Workplane("XY").box(side, side, thickness)

# Central large hole
result = result.faces(">Z").workplane().rect(cell, cell).cutThruAll()

# Eight smaller holes in the remaining cells
pts = [
    (i * cell, j * cell)
    for i in (-1, 0, 1)
    for j in (-1, 0, 1)
    if not (i == 0 and j == 0)
]
result = (
    result.faces(">Z").workplane().pushPoints(pts).rect(sub_hole, sub_hole).cutThruAll()
)
