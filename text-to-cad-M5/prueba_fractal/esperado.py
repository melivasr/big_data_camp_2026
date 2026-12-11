import cadquery as cq

# Alfombra de Sierpinski de nivel 2 escrita a mano, tal como la describe el pedido
result = cq.Workplane("XY").rect(0.75, 0.75).extrude(0.05)
result = result.faces(">Z").workplane().rect(0.25, 0.25).cutThruAll()
centros = [
    (x, y) for x in (-0.25, 0, 0.25) for y in (-0.25, 0, 0.25) if (x, y) != (0, 0)
]
result = (
    result.faces(">Z").workplane().pushPoints(centros).rect(0.0833, 0.0833).cutThruAll()
)
