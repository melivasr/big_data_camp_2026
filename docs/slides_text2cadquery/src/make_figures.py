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
BRAZOS = ["Original\n0-shot", "Original\n2-shot", "LoRA\nN≈300", "Publicado\n0.5B"]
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
        "LoRA (N ≈ 300)",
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
    # N = 300 conversaciones, lote efectivo 8, 1 época: unos 38 pasos (CPU de 3 núcleos)
    n_pasos = 38
    pasos = np.arange(0, n_pasos + 1)
    tr = 1.45 * np.exp(-pasos / 8) + 0.30 + rng.normal(0, 0.04, pasos.size)
    ev = np.arange(0, n_pasos + 1, 5)
    va = 1.40 * np.exp(-ev / 8) + 0.38 + 0.0004 * np.maximum(ev - 25, 0) ** 2
    lr_max, warm = 2e-4, 2
    lr = np.where(
        pasos < warm,
        lr_max * pasos / warm,
        lr_max * 0.5 * (1 + np.cos(np.pi * (pasos - warm) / (n_pasos - warm))),
    )
    gn = 2.2 * np.exp(-pasos / 6) + 0.5 + np.abs(rng.normal(0, 0.15, pasos.size))
    gn[[12, 27]] += [1.5, 1.0]
    ck = np.array([10, 20, 30, 38])
    val_ok = 0.80 - 0.45 * np.exp(-ck / 10) + rng.normal(0, 0.02, ck.size)
    val_iou = 0.42 - 0.30 * np.exp(-ck / 12) + rng.normal(0, 0.01, ck.size)

    fig, axs = plt.subplots(2, 2, figsize=(9.6, 5.6))
    a = axs[0, 0]
    a.plot(pasos, tr, color=NARANJA, lw=1, label="entrenamiento")
    a.plot(ev, va, "o-", color=AZUL, ms=3, lw=1.4, label="validación")
    best = ev[np.argmin(va)]
    a.axvline(best, color=VERDE, ls="--", lw=1)
    a.annotate(
        "mejor checkpoint",
        (best, va.min()),
        xytext=(best + 2, 1.1),
        arrowprops={"arrowstyle": "->", "color": VERDE},
        color=VERDE,
        fontsize=8,
    )
    a.set(
        title="(a) Pérdida (solo tokens de la respuesta)",
        xlabel="paso (8 conversaciones)",
        ylabel="entropía cruzada",
    )
    a.legend(frameon=False)
    a = axs[0, 1]
    a.plot(pasos, lr * 1e4, color="#555555")
    a.set(
        title="(b) Tasa de aprendizaje", xlabel="paso", ylabel=r"lr ($\times 10^{-4}$)"
    )
    a.text(3, 0.3, "warmup 5 % + coseno", fontsize=8)
    a = axs[1, 0]
    a.plot(pasos, gn, color="#7f6fb0", lw=0.9)
    a.axhline(1.0, color=ROJO, ls=":", lw=1)
    a.text(30, 1.08, "clip = 1.0", color=ROJO, fontsize=8)
    a.set(title="(c) Norma del gradiente", xlabel="paso", ylabel=r"$\|\nabla\|_2$")
    a = axs[1, 1]
    a.plot(ck, val_ok * 100, "s-", color=VERDE, ms=4, label="ejecuta (%)")
    a.plot(ck, val_iou * 100, "^-", color=NARANJA, ms=4, label="IoU medio (x100)")
    a.set(
        title="(d) Métricas de tarea por checkpoint (20 ítems val)",
        xlabel="paso",
        ylim=(0, 100),
    )
    a.legend(frameon=False, loc="lower right")
    fig.suptitle(AVISO, fontsize=8, style="italic", color="#777777", y=0.995)
    fig.tight_layout()
    fig.savefig(OUT / "auditoria_entrenamiento.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- auditoría de la evaluación
def simular_items(rng, n=50):
    ext = rng.choice([1, 2, 3], size=n, p=[0.45, 0.35, 0.20])
    dif = (ext - 1) / 2
    p_ok = [0.40 - 0.15 * dif, 0.62 - 0.15 * dif, 0.78 - 0.2 * dif, 0.96 - 0.08 * dif]
    validos = np.array([rng.random(n) < p for p in p_ok])
    iou_med = [0.35 - 0.1 * dif, 0.48 - 0.12 * dif, 0.62 - 0.2 * dif, 0.86 - 0.15 * dif]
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
            [5, 7, 6, 2, 38, 42],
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
# ---------------------------------------------------------------- presupuesto con el estimador
# Fórmula y constantes de abundantfrontier/finetuningconversations (src/config/hardware.json):
# tiempo = épocas * tokens * parámetros * 4 FLOP / (núcleos * 0.01 TFLOPS)
FLOP_LORA = 4
TFLOPS_NUCLEO = 0.01e12
TFLOPS_A100 = 90e12
PARAMS = 0.6e9
ROJO_MIN, VERDE_MIN = (
    500,
    2000,
)  # umbrales del estimador para < 3B, LoRA, tarea de dominio


def conversaciones_que_caben(horas, tokens, epocas, flops):
    return horas * 3600 * flops / (epocas * tokens * PARAMS * FLOP_LORA)


def presupuesto_cpu():
    tok = np.linspace(150, 900, 200)
    fig, a = plt.subplots(figsize=(7.6, 3.6))
    a.axhspan(1, ROJO_MIN, color=ROJO, alpha=0.08)
    a.axhspan(ROJO_MIN, VERDE_MIN, color=AMBAR, alpha=0.10)
    a.axhspan(VERDE_MIN, 1e5, color=VERDE, alpha=0.08)
    a.text(925, 160, "pocos (< 500)", color=ROJO, fontsize=8, va="center")
    a.text(925, 1000, "trabajable", color="#9a6b00", fontsize=8, va="center")
    a.text(925, 4000, "suficiente (≥ 2000)", color=VERDE, fontsize=8, va="center")
    for epocas, estilo in [(1, "-"), (2, "--")]:
        n = conversaciones_que_caben(3, tok, epocas, 3 * TFLOPS_NUCLEO)
        a.plot(
            tok,
            n,
            estilo,
            color=NARANJA,
            lw=2,
            label=f"CPU 3 núcleos, 3 h, {epocas} época{'s' if epocas > 1 else ''}",
        )
    a.axvline(250, color=GRIS, ls=":", lw=1)
    a.text(255, 25, "250: supuesto\ndel estimador", fontsize=7, color=GRIS)
    a.axvline(428, color=AZUL, ls=":", lw=1)
    a.text(433, 25, "428: media del\ndataset (Qwen)", fontsize=7, color=AZUL)
    for x, y, txt in [
        (
            300,
            conversaciones_que_caben(3, 300, 1, 3 * TFLOPS_NUCLEO),
            "piezas simples\n(≤ 512 tok), 1 época",
        ),
        (
            428,
            conversaciones_que_caben(3, 428, 2, 3 * TFLOPS_NUCLEO),
            "todo el dataset,\n2 épocas",
        ),
    ]:
        a.plot(x, y, "o", color="k", ms=5)
        a.annotate(
            f"{txt}\n≈ {y:.0f}",
            (x, y),
            xytext=(x + 60, y * 2.6),
            fontsize=7,
            arrowprops={"arrowstyle": "-", "color": "k", "lw": 0.6},
        )
    a.set_yscale("log")
    a.set(
        xlim=(150, 1180),
        ylim=(20, 2e4),
        xlabel="tokens por conversación (prompt + código)",
        ylabel="conversaciones que caben",
    )
    a.set_title(
        "Conversaciones que caben en el contenedor CPU de la escuela (fórmula del estimador)"
    )
    a.legend(frameon=False, fontsize=8, loc="upper right")
    n_a100 = conversaciones_que_caben(3, 428, 2, TFLOPS_A100)
    a.text(
        155,
        1.3e4,
        f"A100: ≈ {n_a100 / 1e6:.1f} M en 3 h (todo el dataset cabe)",
        fontsize=7.5,
        color=MORADO,
    )
    fig.tight_layout()
    fig.savefig(OUT / "presupuesto_cpu.pdf")
    plt.close(fig)


def datos_y_escala(rng):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    a = axs[0]
    lon = np.minimum(168 + rng.lognormal(np.log(163), 0.95, 20000), 2343)
    a.hist(lon, bins=70, color=AZUL, alpha=0.85)
    a.axvline(512, color=ROJO, ls="--")
    a.text(
        540,
        a.get_ylim()[1] * 0.8,
        f"MAX_LEN = 512 (CPU)\n{(lon <= 512).mean() * 100:.0f} % cabe",
        color=ROJO,
        fontsize=8,
    )
    a.set(
        title="(g) Longitud en tokens (prompt + código)",
        xlabel="tokens (tokenizador de Qwen)",
        ylabel="ejemplos",
    )

    a = axs[1]
    a.axvspan(100, 450, color=NARANJA, alpha=0.08)
    a.text(115, 0.64, "cabe en CPU\n(3 núcleos, 3 h)", fontsize=7, color=NARANJA)
    ns = np.array([100, 200, 300, 450, 1000, 2000, 5000])
    m = 0.56 - 0.42 * np.exp(-ns / 2500)
    lo, hi = m - 0.05 - 0.03 * (ns < 500), m + 0.05 + 0.03 * (ns < 500)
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
        xlabel="conversaciones de entrenamiento N",
        ylabel="IoU medio",
        ylim=(0, 0.72),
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
    presupuesto_cpu()
    auditoria_entrenamiento(rng)
    auditoria_evaluacion(rng)
    datos_y_escala(rng)
    print("figuras en", OUT)


if __name__ == "__main__":
    main()
