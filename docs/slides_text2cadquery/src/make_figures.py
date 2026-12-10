"""Genera las figuras de los slides del estudio Text-to-CadQuery con Qwen3-0.6B.

Todas las figuras usan datos SIMULADOS o piezas de maqueta: muestran el formato de
las gráficas, no resultados. El único dato real es el punto del paper
(Qwen2.5-0.5B con todo el dataset) en la curva de escala.

Uso: python make_figures.py  (escribe en ../figuras/)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SEED = 42
OUT = Path(__file__).resolve().parent.parent / "figuras"

GRIS = "#8c8c8c"
AZUL = "#4C72B0"
NARANJA = "#DD8452"
VERDE = "#55A868"
ROJO = "#C44E52"
AMBAR = "#E1A73B"
MORADO = "#8172B3"
BRAZOS = ["Original\n0-shot", "Original\n2-shot", "LoRA\nN=2000", "Publicado\n0.5B"]
COLORES = [GRIS, AZUL, NARANJA, MORADO]
ETIQUETAS = ["0-shot", "2-shot", "LoRA", "Publicado"]
AVISO = "datos simulados: ejemplo de formato, no son resultados"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "savefig.bbox": "tight",
    }
)


# ---------------------------------------------------------------- piezas (voxeles)
N_VOX = 28
_c = (np.arange(N_VOX) + 0.5) / N_VOX
X, Y, Z = np.meshgrid(_c, _c, _c, indexing="ij")


def cilindro(cx, cy, r, z0, z1):
    return ((X - cx) ** 2 + (Y - cy) ** 2 <= r**2) & (Z >= z0) & (Z <= z1)


def caja(x0, x1, y0, y1, z0, z1):
    return (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1) & (Z >= z0) & (Z <= z1)


def iou(a, b):
    return (a & b).sum() / (a | b).sum()


def piezas():
    """Cada fila: nombre, referencia y la salida de cada brazo (None = no ejecuta)."""
    hueco_ref = cilindro(0.5, 0.5, 0.42, 0, 0.45) & ~cilindro(0.5, 0.5, 0.2, 0, 1)
    placa_ref = caja(0.05, 0.95, 0.25, 0.75, 0, 0.18)
    for hx in (0.28, 0.72):
        placa_ref &= ~cilindro(hx, 0.5, 0.1, 0, 1)
    l_ref = caja(0.1, 0.9, 0.25, 0.75, 0, 0.18) | caja(0.1, 0.28, 0.25, 0.75, 0, 0.8)
    eje_ref = (
        cilindro(0.5, 0.5, 0.4, 0, 0.3)
        | cilindro(0.5, 0.5, 0.25, 0.3, 0.65)
        | cilindro(0.5, 0.5, 0.12, 0.65, 0.95)
    )
    return [
        (
            "Cilindro hueco\n(1 pieza, 2 extrusiones)",
            hueco_ref,
            ["AttributeError:\n'Workplane' has no\nattribute 'cylinderHole'"],
            cilindro(0.5, 0.5, 0.42, 0, 0.45),
            hueco_ref,
            hueco_ref,
        ),
        (
            "Placa con 2 agujeros\n(1 pieza, 3 extrusiones)",
            placa_ref,
            caja(0.2, 0.8, 0.2, 0.8, 0, 0.6),
            caja(0.05, 0.95, 0.25, 0.75, 0, 0.18),
            placa_ref,
            placa_ref,
        ),
        (
            "Soporte en L\n(2 piezas, union)",
            l_ref,
            ["SyntaxError:\nunexpected EOF"],
            caja(0.1, 0.9, 0.25, 0.75, 0, 0.18),
            l_ref,
            l_ref,
        ),
        (
            "Eje escalonado\n(3 piezas, union)",
            eje_ref,
            ["Timeout (> 30 s)"],
            cilindro(0.5, 0.5, 0.4, 0, 0.3) | cilindro(0.5, 0.5, 0.4, 0.3, 0.65),
            cilindro(0.5, 0.5, 0.4, 0, 0.3)
            | cilindro(0.5, 0.5, 0.25, 0.3, 0.65)
            | cilindro(0.7, 0.5, 0.12, 0.65, 0.95),
            cilindro(0.5, 0.5, 0.4, 0, 0.3)
            | cilindro(0.5, 0.5, 0.25, 0.3, 0.65)
            | cilindro(0.5, 0.5, 0.15, 0.65, 0.95),
        ),
    ]


def render_voxeles(vox, color):
    """Dibuja una pieza en una figura aparte y la devuelve como imagen RGBA."""
    fig = plt.figure(figsize=(3, 3), dpi=110)
    ax = fig.add_subplot(projection="3d")
    ax.voxels(vox, facecolors=color, edgecolors=color, linewidth=0.2, shade=True)
    ax.set(xlim=(0, N_VOX), ylim=(0, N_VOX), zlim=(0, N_VOX))
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=24, azim=-58)
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())
    plt.close(fig)
    return img


def celda(ax, color_borde):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(color_borde)
        s.set_linewidth(2.4)


def hoja_pareada():
    filas = piezas()
    titulos = [
        "Referencia",
        "Original (0-shot)",
        "Original (2-shot)",
        "LoRA (N = 2000)",
        "Publicado 0.5B",
    ]
    col_color = ["#5a5a5a", GRIS, AZUL, NARANJA, MORADO]
    fig, axs = plt.subplots(len(filas), 5, figsize=(11.6, 9.0))
    for i, (nombre, ref, *salidas) in enumerate(filas):
        for j, vox in enumerate([ref, *salidas]):
            ax = axs[i, j]
            if i == 0:
                ax.set_title(titulos[j], fontsize=11, color=col_color[j])
            if isinstance(vox, list):
                ax.text(
                    0.5,
                    0.62,
                    "✗",
                    ha="center",
                    va="center",
                    fontsize=36,
                    color=ROJO,
                    transform=ax.transAxes,
                )
                ax.text(
                    0.5,
                    0.25,
                    vox[0],
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    family="monospace",
                    transform=ax.transAxes,
                )
                ax.set_xlabel("no ejecuta", color=ROJO, fontsize=9, fontweight="bold")
                celda(ax, ROJO)
                continue
            ax.imshow(render_voxeles(vox, col_color[j] if j else "#9aa5b1"))
            if j == 0:
                ax.set_ylabel(
                    nombre,
                    fontsize=9,
                    fontweight="bold",
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=8,
                )
                celda(ax, "#cccccc")
                continue
            v = iou(vox, ref)
            color = VERDE if v >= 0.9 else AMBAR if v >= 0.6 else ROJO
            ax.set_xlabel(f"IoU = {v:.2f}", color=color, fontsize=10, fontweight="bold")
            celda(ax, color)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.text(
        0.5,
        0.008,
        "Maqueta ilustrativa: piezas en voxeles construidas a mano; el IoU se calcula de verdad entre ellas.\n"
        "Borde: verde IoU ≥ 0.9, ámbar 0.6–0.9, rojo < 0.6 o no ejecuta.",
        ha="center",
        fontsize=8,
        style="italic",
        color="#555555",
    )
    fig.savefig(OUT / "hoja_pareada.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- auditoría del entrenamiento
def auditoria_entrenamiento(rng):
    pasos = np.arange(0, 501)
    tr = (
        1.45 * np.exp(-pasos / 55)
        + 0.17
        + rng.normal(0, 0.025, pasos.size) * np.exp(-pasos / 400)
    )
    ev = np.arange(0, 501, 25)
    va = 1.40 * np.exp(-ev / 55) + 0.235 + 0.00000025 * np.maximum(ev - 300, 0) ** 2
    lr_max, warm = 2e-4, 25
    lr = np.where(
        pasos < warm,
        lr_max * pasos / warm,
        lr_max * 0.5 * (1 + np.cos(np.pi * (pasos - warm) / (500 - warm))),
    )
    gn = 2.2 * np.exp(-pasos / 80) + 0.45 + np.abs(rng.normal(0, 0.12, pasos.size))
    gn[[140, 310]] += [1.8, 1.2]
    ck = np.arange(50, 501, 50)
    val_ok = 0.88 - 0.55 * np.exp(-ck / 90) + rng.normal(0, 0.015, ck.size)
    val_iou = 0.52 - 0.40 * np.exp(-ck / 110) + rng.normal(0, 0.01, ck.size)

    fig, axs = plt.subplots(2, 2, figsize=(9.6, 5.6))
    a = axs[0, 0]
    a.plot(pasos, tr, color=NARANJA, lw=1, label="entrenamiento")
    a.plot(ev, va, "o-", color=AZUL, ms=3, lw=1.4, label="validación")
    best = ev[np.argmin(va)]
    a.axvline(best, color=VERDE, ls="--", lw=1)
    a.annotate(
        "mejor checkpoint",
        (best, va.min()),
        xytext=(best + 25, 0.9),
        arrowprops={"arrowstyle": "->", "color": VERDE},
        color=VERDE,
        fontsize=8,
    )
    a.set(
        title="(a) Pérdida (solo tokens de la respuesta)",
        xlabel="paso",
        ylabel="entropía cruzada",
    )
    a.legend(frameon=False)
    a = axs[0, 1]
    a.plot(pasos, lr * 1e4, color="#555555")
    a.set(
        title="(b) Tasa de aprendizaje", xlabel="paso", ylabel=r"lr ($\times 10^{-4}$)"
    )
    a.text(30, 0.3, "warmup 5 % + coseno", fontsize=8)
    a = axs[1, 0]
    a.plot(pasos, gn, color="#7f6fb0", lw=0.9)
    a.axhline(1.0, color=ROJO, ls=":", lw=1)
    a.text(330, 1.08, "clip = 1.0", color=ROJO, fontsize=8)
    a.set(title="(c) Norma del gradiente", xlabel="paso", ylabel=r"$\|\nabla\|_2$")
    a = axs[1, 1]
    a.plot(ck, val_ok * 100, "s-", color=VERDE, ms=4, label="ejecuta (%)")
    a.plot(ck, val_iou * 100, "^-", color=NARANJA, ms=4, label="IoU medio (x100)")
    a.set(
        title="(d) Métricas de tarea por checkpoint (50 ítems val)",
        xlabel="paso",
        ylim=(0, 100),
    )
    a.legend(frameon=False, loc="lower right")
    fig.suptitle(AVISO, fontsize=8, style="italic", color="#777777", y=0.995)
    fig.tight_layout()
    fig.savefig(OUT / "auditoria_entrenamiento.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- auditoría de la evaluación
def simular_items(rng, n=240):
    ext = rng.choice([1, 2, 3], size=n, p=[0.45, 0.35, 0.20])
    dif = (ext - 1) / 2
    p_ok = [0.40 - 0.15 * dif, 0.62 - 0.15 * dif, 0.90 - 0.15 * dif, 0.96 - 0.08 * dif]
    validos = np.array([rng.random(n) < p for p in p_ok])
    iou_med = [0.35 - 0.1 * dif, 0.48 - 0.12 * dif, 0.75 - 0.2 * dif, 0.86 - 0.15 * dif]
    ious = (
        np.array([np.clip(rng.beta(2 + 6 * m, 2 + 6 * (1 - m)), 0, 1) for m in iou_med])
        * validos
    )
    return ext, validos, ious


def bootstrap_ic(x, rng, b=2000):
    idx = rng.integers(0, x.size, (b, x.size))
    m = x[idx].mean(axis=1)
    return np.percentile(m, [2.5, 97.5])


def auditoria_evaluacion(rng):
    ext, validos, ious = simular_items(rng)
    dims = validos & (ious > 0.6)
    vol = validos & (ious > 0.5)
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.6))

    a = axs[0, 0]
    metricas = [("Ejecuta", validos), ("Dim ±5 %", dims), ("Vol ±10 %", vol)]
    w = 0.2
    for k, (col, lab) in enumerate(zip(COLORES, ETIQUETAS, strict=True)):
        vals = [m[k].mean() * 100 for _, m in metricas]
        ics = [bootstrap_ic(m[k].astype(float), rng) * 100 for _, m in metricas]
        err = np.array(
            [[v - ic[0], ic[1] - v] for v, ic in zip(vals, ics, strict=True)]
        ).T
        a.bar(
            np.arange(3) + (k - 1.5) * w,
            vals,
            w,
            color=col,
            yerr=err,
            capsize=2,
            label=lab,
        )
    a.set_xticks(range(3), [m for m, _ in metricas])
    a.set(
        title="(a) Tasas por brazo (IC 95 % bootstrap)",
        ylabel="% de ítems",
        ylim=(0, 105),
    )
    a.legend(frameon=False, ncol=2, fontsize=7, loc="upper right")

    a = axs[0, 1]
    b0, b2 = validos[0], validos[2]
    tabla = np.array(
        [[np.sum(b0 & b2), np.sum(b0 & ~b2)], [np.sum(~b0 & b2), np.sum(~b0 & ~b2)]]
    )
    a.imshow(tabla, cmap="Oranges")
    for (r, c), v in np.ndenumerate(tabla):
        a.text(c, r, str(v), ha="center", va="center", fontsize=14, fontweight="bold")
    a.set_xticks([0, 1], ["LoRA ejecuta", "LoRA falla"])
    a.set_yticks([0, 1], ["Orig. ejecuta", "Orig. falla"])
    nb, nc = tabla[0, 1], tabla[1, 0]
    chi = (abs(nb - nc) - 1) ** 2 / (nb + nc)
    a.set_title(
        f"(b) McNemar: pares discordantes\nb = {nb}, c = {nc}, $\\chi^2$ = {chi:.0f}"
    )
    a.spines[:].set_visible(False)

    a = axs[0, 2]
    a.scatter(
        ious[1],
        ious[2],
        s=9,
        alpha=0.6,
        c=[{1: VERDE, 2: AMBAR, 3: ROJO}[e] for e in ext],
    )
    a.plot([0, 1], [0, 1], "k--", lw=0.8)
    a.text(0.05, 0.9, "LoRA mejor", fontsize=8)
    a.text(0.65, 0.05, "2-shot mejor", fontsize=8)
    a.set(
        title="(c) IoU pareado por ítem",
        xlabel="IoU original 2-shot",
        ylabel="IoU LoRA",
        xlim=(-0.02, 1),
        ylim=(-0.02, 1),
    )
    for e, col in [(1, VERDE), (2, AMBAR), (3, ROJO)]:
        a.scatter([], [], c=col, s=12, label=f"{e}{'+' if e == 3 else ''} extr.")
    a.legend(frameon=False, fontsize=7, loc="center right")

    a = axs[1, 0]
    for k, col in enumerate(COLORES):
        s = np.sort(ious[k])
        a.step(
            s,
            np.arange(1, s.size + 1) / s.size,
            color=col,
            lw=1.6,
            label=BRAZOS[k].replace("\n", " "),
        )
    a.set(
        title="(d) ECDF del IoU (inválidos = 0)",
        xlabel="IoU",
        ylabel="fracción de ítems ≤ x",
    )
    a.legend(frameon=False, fontsize=8)

    a = axs[1, 1]
    for k, col in enumerate(COLORES):
        vals = [ious[k][ext == e].mean() for e in (1, 2, 3)]
        a.bar(np.arange(3) + (k - 1.5) * w, vals, w, color=col)
    a.set_xticks(range(3), ["1 extrusión", "2 extrusiones", "3 o más"])
    a.set(title="(e) IoU medio por complejidad", ylabel="IoU medio", ylim=(0, 1))

    a = axs[1, 2]
    cats = [
        "SyntaxError",
        "API inventada",
        "Falla del kernel",
        "Timeout",
        "Ejecuta, dims mal",
        "Correcto",
    ]
    cols = ["#8B1E3F", ROJO, "#E07B7B", "#B0B0B0", AMBAR, VERDE]
    datos = np.array(
        [
            [18, 30, 9, 5, 26, 12],
            [8, 16, 10, 4, 38, 24],
            [2, 2, 4, 1, 36, 55],
            [1, 1, 3, 1, 30, 64],
        ],
        dtype=float,
    )
    izq = np.zeros(4)
    for c, (cat, col) in enumerate(zip(cats, cols, strict=True)):
        a.barh(range(4), datos[:, c], left=izq, color=col, label=cat)
        izq += datos[:, c]
    a.set_yticks(range(4), ETIQUETAS)
    a.invert_yaxis()
    a.set(title="(f) Taxonomía de errores", xlabel="% de ítems")
    a.legend(
        frameon=False,
        fontsize=7,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
    )

    fig.suptitle(AVISO, fontsize=8, style="italic", color="#777777", y=0.995)
    fig.tight_layout()
    fig.savefig(OUT / "auditoria_evaluacion.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- datos y escala
def datos_y_escala(rng):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    a = axs[0]
    lon = np.minimum(168 + rng.lognormal(np.log(163), 0.95, 20000), 2343)
    a.hist(lon, bins=70, color=AZUL, alpha=0.85)
    a.axvline(1024, color=ROJO, ls="--")
    a.text(
        1060,
        a.get_ylim()[1] * 0.8,
        f"MAX_LEN = 1024\n{(lon < 1024).mean() * 100:.0f} % cabe",
        color=ROJO,
        fontsize=8,
    )
    a.set(
        title="(g) Longitud en tokens (prompt + código)",
        xlabel="tokens",
        ylabel="ejemplos",
    )

    a = axs[1]
    ns = np.array([250, 500, 1000, 2000, 5000, 10000])
    m = 0.56 - 0.42 * np.exp(-ns / 2500)
    lo, hi = m - 0.04 - 0.02 * (ns < 1000), m + 0.04 + 0.02 * (ns < 1000)
    a.fill_between(ns, lo, hi, color=NARANJA, alpha=0.25)
    a.plot(ns, m, "o-", color=NARANJA, label="LoRA (simulado)")
    a.axhline(0.25, color=AZUL, ls=":", label="original 2-shot (simulado)")
    a.scatter(
        [153000],
        [0.589],
        marker="*",
        s=140,
        color="k",
        zorder=5,
        label="paper: Qwen2.5-0.5B, todo el dataset (real)",
    )
    a.set_xscale("log")
    a.set(
        title="(h) Curva de datos: N contra IoU (test sin duplicados)",
        xlabel="ejemplos de entrenamiento N",
        ylabel="IoU medio",
        ylim=(0, 0.7),
    )
    a.legend(frameon=False, fontsize=7, loc="lower right")
    fig.suptitle(
        AVISO + " (salvo la estrella)",
        fontsize=8,
        style="italic",
        color="#777777",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(OUT / "datos_y_escala.pdf")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    hoja_pareada()
    auditoria_entrenamiento(rng)
    auditoria_evaluacion(rng)
    datos_y_escala(rng)
    print("figuras en", OUT)


if __name__ == "__main__":
    main()
