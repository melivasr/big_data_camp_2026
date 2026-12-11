"""
Renders de Blender (Cycles) de las piezas que eligió paper_figures.py.

  blender -b --factory-startup -P paper_render.py -- [--samples 64] [--size 900] [--gpu]

Lee results/paper/selected_pieces.json y escribe en results/paper/renders/, por pieza:

  <uid>_gt.png       referencia (gris)
  <uid>_lora.png     salida del modelo ajustado (azul)
  <uid>_overlay.png  referencia sólida dentro de la salida del modelo ajustado, translúcida
  <uid>_base.png     salida del modelo original (naranja), si ejecuta
  <uid>_overlay_base.png  referencia sólida dentro de la salida del modelo original, translúcida
  <uid>_overlay_aligned.png  igual que overlay, con la predicción alineada por align_iou.py (si la hay)

Todas las mallas de una pieza comparten centro y escala (la caja que las encierra a todas), igual que en
la figura 7 de matplotlib, así un error de tamaño o de posición se ve. Cámara ortográfica con la misma
vista (elevación 28°, azimut -55°), fondo transparente y sombra sobre un plano que solo la recoge.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]  # text-to-cad/
OUT = ROOT / "results" / "paper"

# Okabe-Ito, iguales a paper_figures.py (sRGB)
COLORS = {"gt": "#9A9A9A", "lora": "#0072B2", "base": "#D55E00"}
ELEV, AZIM = 28.0, -55.0


def srgb_to_linear(hex_color: str) -> tuple[float, float, float, float]:
    def ch(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255 for i in (0, 2, 4))
    return (ch(r), ch(g), ch(b), 1.0)


def material(name: str, color: str, alpha: float = 1.0) -> bpy.types.Material:
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = srgb_to_linear(color)
    bsdf.inputs["Roughness"].default_value = 0.42
    bsdf.inputs["Alpha"].default_value = alpha
    return m


def reset_scene(args) -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = args.samples
    sc.cycles.use_denoising = True
    if args.gpu:
        sc.cycles.device = "GPU"
    sc.render.resolution_x = sc.render.resolution_y = args.size
    sc.render.film_transparent = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.view_settings.view_transform = "Standard"  # colores iguales a los de matplotlib
    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (1, 1, 1, 1)
    bg.inputs["Strength"].default_value = 0.3
    sc.world = world
    return sc


def import_stl(path: Path) -> bpy.types.Object:
    before = set(bpy.data.objects)
    bpy.ops.wm.stl_import(filepath=str(path))
    obj = next(o for o in bpy.data.objects if o not in before)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    try:  # sombreado suave en las curvas y aristas vivas en los ángulos de la pieza
        bpy.ops.object.shade_auto_smooth(angle=math.radians(35))
    except (AttributeError, RuntimeError):
        bpy.ops.object.shade_flat()
    obj.select_set(False)
    return obj


def frame(objs: list[bpy.types.Object]) -> tuple[Vector, float, float]:
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return (lo + hi) / 2, max(hi - lo), lo.z


def place(objs, center: Vector, size: float) -> None:
    for o in objs:
        o.location = -center / size
        o.scale = (1 / size,) * 3


def stage(sc, floor_z: float) -> None:
    bpy.ops.mesh.primitive_plane_add(size=20, location=(0, 0, floor_z))
    floor = bpy.context.active_object
    floor.is_shadow_catcher = True

    def area(name, loc, energy, size):
        light = bpy.data.lights.new(name, "AREA")
        light.energy, light.size = energy, size
        o = bpy.data.objects.new(name, light)
        o.location = loc
        d = -Vector(loc).normalized()
        o.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(o)

    area("key", (-2.5, -3.0, 4.0), 160, 3.0)
    area("fill", (3.5, -1.5, 2.0), 50, 4.0)
    area("rim", (1.0, 4.0, 3.0), 90, 2.5)

    cam = bpy.data.cameras.new("cam")
    cam.type = "ORTHO"
    cam.ortho_scale = 1.75
    o = bpy.data.objects.new("cam", cam)
    el, az = math.radians(ELEV), math.radians(AZIM)
    o.location = (
        Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
        * 6
    )
    o.rotation_euler = (-o.location).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(o)
    sc.camera = o


def render(sc, path: Path) -> None:
    sc.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    print(f"  {path.name}")


def render_piece(p: dict, args) -> None:
    rdir = OUT / "renders"
    rdir.mkdir(parents=True, exist_ok=True)
    jobs = [("gt", ["gt"]), ("lora", ["lora"]), ("overlay", ["gt", "shell"])]
    if p.get("base"):  # figura 7: el modelo original, con la misma superposición
        jobs += [("base", ["base"]), ("overlay_base", ["gt", "shell_base"])]
    if p.get("lora_aligned"):  # la predicción con la orientación de la IoU alineada
        jobs += [("overlay_aligned", ["gt", "shell_aligned"])]
    for name, layers in jobs:
        sc = reset_scene(args)
        objs = {
            k: import_stl(ROOT / p[k])
            for k in ("gt", "lora", "base", "lora_aligned")
            if p.get(k)
        }
        center, size, floor = frame(list(objs.values()))
        place(objs.values(), center, size)
        mats = {
            "gt": material("gt", COLORS["gt"]),
            "lora": material("lora", COLORS["lora"]),
            "shell": material("shell", COLORS["lora"], alpha=0.3),
            "base": material("base", COLORS["base"]),
            "shell_base": material("shell_base", COLORS["base"], alpha=0.3),
            "shell_aligned": material("shell_aligned", COLORS["lora"], alpha=0.3),
        }
        shown = set()
        for layer in layers:
            k = {
                "shell": "lora",
                "shell_base": "base",
                "shell_aligned": "lora_aligned",
            }.get(layer, layer)
            objs[k].data.materials.clear()
            objs[k].data.materials.append(mats[layer])
            shown.add(k)
        for k, o in objs.items():
            o.hide_render = k not in shown
        stage(sc, (floor - center.z) / size)
        render(sc, rdir / f"{p['uid']}_{name}.png")


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--size", type=int, default=900)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--only", nargs="*", help="uids a renderizar (por defecto, todas)")
    args = ap.parse_args(argv)
    sel = json.loads((OUT / "selected_pieces.json").read_text(encoding="utf-8"))
    for p in sel["pieces"]:
        if args.only and p["uid"] not in args.only:
            continue
        print(f"pieza {p['uid']}")
        render_piece(p, args)


if __name__ == "__main__":
    main()
