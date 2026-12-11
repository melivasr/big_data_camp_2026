import cadquery as cq

# Part 1: new
part_1 = (
    cq.Workplane("XY")
    .moveTo(0, 0)
    .lineTo(0.75, 0)
    .lineTo(0.75, 0.75)
    .lineTo(0, 0.75)
    .close()
    .extrude(0.05)
)
part_1 = part_1.rotate((0, 0, 0), (1, 0, 0), 90).translate((0, 0.05, 0))

# Part 2: new
part_2 = (
    cq.Workplane("XY")
    .moveTo(0.0833, 0.0833)
    .lineTo(0.1666, 0.0833)
    .lineTo(0.1666, 0.1666)
    .lineTo(0.0833, 0.1666)
    .close()
    .extrude(0.05)
)
part_2 = part_2.rotate((0, 0, 0), (1, 0, 0), 90).translate((0.05, 0.05, 0))

# Part 3: new
part_3 = (
    cq.Workplane("XY")
    .moveTo(0.0833, 0.0833)
    .lineTo(0.1666, 0.0833)
    .lineTo(0.1666, 0.1666)
    .lineTo(0.0833, 0.1666)
    .close()
    .extrude(0.05)
)
part_3 = part_3.rotate((0, 0, 0), (1, 0, 0), 90).translate((0.05, 0.05, 0))

# Part 4: new
part_4 = (
    cq.Workplane("XY")
    .moveTo(0.0833, 0.0833)
    .lineTo(0.1666, 0.0833)
    .lineTo(0.1666, 0.1666)
    .lineTo(0.0833, 0.1666)
    .close()
    .extrude(0.05)
)
part_4 = part_4.rotate((0, 0, 0), (1, 0, 0), 90).translate((0.05, 0.05, 0))

# Part 5: new
part_5 = (
    cq.Workplane("XY")
    .moveTo(0.0833, 0.0833)
    .lineTo(0.1666, 0.0833)
    .lineTo(0.1666, 0.1666)
    .lineTo(0.0833, 0.1666)
    .close()
    .extrude(0.05)
)
part_5 = part_5.rotate((0, 0, 0), (1, 0, 0), 90).translate((0.05, 0.05, 0))

# Part 6: new
part_6 = (
    cq.Workplane("XY")
    .moveTo(0.0833, 0.0833)
    .lineTo(0.1666, 0.0833)
    .lineTo(0.1666, 0.1666)
    .lineTo(0.0833, 0.1666)
    .close()
    .extrude(0.05)
)
part_6 = part_6.rotate((0, 0, 0), (1, 0, 0), 90).translate((0.05, 0.05, 0))

# --- Agregado para poder renderizar: la salida se cortó en la parte 7 (límite de 1024 tokens).
result = part_1.union(part_2).union(part_3).union(part_4).union(part_5).union(part_6)
