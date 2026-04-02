"""
╔══════════════════════════════════════════════════════════╗
║        SIMULADOR CIRCUITO RLC - RESPUESTA EN FRECUENCIA  ║
╚══════════════════════════════════════════════════════════╝
Autor: Guadalupe Yuyin Martínez Hernández

Requiere:
    pip install numpy matplotlib scipy

Ejecutar:
    python simulador_rlc.py
"""

import numpy as np
import matplotlib
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import Slider, Button, RadioButtons
from scipy import signal


# ─────────────────────────────────────────────
# Parámetros iniciales
# ─────────────────────────────────────────────

R0 = 10.0       # Ohms
L0 = 0.1        # Henrios
C0 = 100e-6     # Faradios

# Vectores fijos (calculados una sola vez para mayor velocidad)
F_VEC = np.logspace(1, 6, 800)
W_VEC = 2 * np.pi * F_VEC
T_VEC = np.linspace(0, 0.05, 1000)


# ─────────────────────────────────────────────
# Clase circuito RLC
# ─────────────────────────────────────────────

class RLCCircuit:
    """Modela un circuito RLC serie y calcula su impedancia."""

    def __init__(self, R, L, C):
        self.R = R
        self.L = L
        self.C = C

    def impedancia(self):
        Z_R = self.R
        Z_L = 1j * W_VEC * self.L
        Z_C = 1 / (1j * W_VEC * self.C)
        Z   = Z_R + Z_L + Z_C
        return Z, Z_L, Z_C


# ─────────────────────────────────────────────
# Cálculos físicos
# ─────────────────────────────────────────────

def calcular_parametros(R, L, C):
    omega0 = 1 / np.sqrt(L * C)
    f0     = omega0 / (2 * np.pi)
    alpha  = R / (2 * L)
    Q      = omega0 * L / R
    BW     = R / L
    zeta   = alpha / omega0

    if zeta < 0.999:
        tipo = "Subamortiguado 🔵"
    elif zeta <= 1.001:
        tipo = "Crítico 🟡"
    else:
        tipo = "Sobreamortiguado 🔴"

    return omega0, f0, alpha, Q, BW, zeta, tipo


# ─────────────────────────────────────────────
# Respuesta en frecuencia
# ─────────────────────────────────────────────

MODOS = {
    "corriente":  lambda Z, ZL, ZC: (1 / np.abs(Z),       "Corriente |I| (A/V)"),
    "impedancia": lambda Z, ZL, ZC: (np.abs(Z),            "Impedancia |Z| (Ω)"),
    "voltaje_C":  lambda Z, ZL, ZC: (np.abs(ZC / Z),      "Voltaje en C |Vc/Vin|"),
    "voltaje_L":  lambda Z, ZL, ZC: (np.abs(ZL / Z),      "Voltaje en L |Vl/Vin|"),
}

MODOS_MAP = {
    "Corriente |I|":  "corriente",
    "Impedancia |Z|": "impedancia",
    "Tensión en C":   "voltaje_C",
    "Tensión en L":   "voltaje_L",
}

def respuesta_frecuencia(R, L, C, modo):
    Z, ZL, ZC = RLCCircuit(R, L, C).impedancia()
    mag, ylabel = MODOS[modo](Z, ZL, ZC)
    return F_VEC, mag, ylabel


# ─────────────────────────────────────────────
# Fase
# ─────────────────────────────────────────────

def fase_frecuencia(R, L, C):
    Z = R + 1j * W_VEC * L + 1 / (1j * W_VEC * C)
    return F_VEC, np.angle(Z, deg=True)


# ─────────────────────────────────────────────
# Respuesta temporal
# ─────────────────────────────────────────────

def respuesta_temporal(R, L, C):
    num = [1 / (L * C)]
    den = [1, R / L, 1 / (L * C)]
    # ✅ CORRECCIÓN: signal.lti → signal.TransferFunction (lti está deprecado)
    sys = signal.TransferFunction(num, den)
    _, y = signal.step(sys, T=T_VEC)
    return T_VEC * 1000, y   # tiempo en ms


# ─────────────────────────────────────────────
# Configuración gráfica
# ─────────────────────────────────────────────

fig = plt.figure(figsize=(15, 9), facecolor="#0d1117")
fig.canvas.manager.set_window_title("Simulador RLC")

COLOR_BG     = "#0d1117"
COLOR_PANEL  = "#161b22"
COLOR_BORDER = "#30363d"
COLOR_TEXT   = "#e6edf3"
COLOR_ACCENT = "#58a6ff"
COLOR_GREEN  = "#3fb950"
COLOR_PURPLE = "#a371f7"
COLOR_ORANGE = "#f0883e"

plt.rcParams.update({
    "text.color":      COLOR_TEXT,
    "axes.labelcolor": COLOR_TEXT,
    "xtick.color":     COLOR_TEXT,
    "ytick.color":     COLOR_TEXT,
    "axes.facecolor":  COLOR_PANEL,
    "axes.edgecolor":  COLOR_BORDER,
    "grid.color":      COLOR_BORDER,
    "figure.facecolor":COLOR_BG,
    "font.family":     "monospace",
})

# ✅ CORRECCIÓN: top=0.84 deja espacio suficiente para el título sin superponerse
gs = gridspec.GridSpec(
    3, 3, figure=fig,
    left=0.07, right=0.97,
    top=0.84,  bottom=0.30,
    hspace=0.55, wspace=0.35
)

ax_mag  = fig.add_subplot(gs[0:2, 0:2])
ax_fase = fig.add_subplot(gs[2,   0:2])
ax_temp = fig.add_subplot(gs[:,   2])

# Título principal separado de las gráficas
fig.text(0.5, 0.97, "⚡  SIMULADOR RLC — Respuesta en Frecuencia",
         ha="center", va="top", fontsize=14,
         color=COLOR_ACCENT, fontweight="bold")

# Subtítulo autor
fig.text(0.5, 0.925, "Guadalupe Yuyin Martínez Hernández",
         ha="center", va="top", fontsize=8, color="#8b949e")


# ─────────────────────────────────────────────
# Datos iniciales
# ─────────────────────────────────────────────

modo_actual = "corriente"

f,      mag,  ylabel = respuesta_frecuencia(R0, L0, C0, modo_actual)
f_fase, fase         = fase_frecuencia(R0, L0, C0)
t_ms,   y_step       = respuesta_temporal(R0, L0, C0)
omega0, f0, alpha, Q, BW, zeta, tipo = calcular_parametros(R0, L0, C0)


# ─────────────────────────────────────────────
# Gráfica Magnitud
# ─────────────────────────────────────────────

line_mag, = ax_mag.loglog(f, mag, color=COLOR_ACCENT, lw=2)
vline_res = ax_mag.axvline(f0, color=COLOR_ORANGE, linestyle="--", lw=1.2, alpha=0.85)

# ✅ MEJORA: etiqueta f₀ visible en la gráfica
text_f0 = ax_mag.text(
    0.02, 0.95, f"f₀ = {f0:.1f} Hz",
    transform=ax_mag.transAxes,
    color=COLOR_ORANGE, fontsize=9, va="top",
    bbox=dict(boxstyle="round,pad=0.3", facecolor=COLOR_PANEL,
              edgecolor=COLOR_ORANGE, alpha=0.85)
)

ax_mag.set_title("Magnitud", color=COLOR_TEXT, pad=6, fontsize=9)
ax_mag.set_xlabel("Frecuencia (Hz)")
ax_mag.set_ylabel(ylabel)
ax_mag.set_xlim(10, 1e6)
ax_mag.grid(True, which="both", alpha=0.3)


# ─────────────────────────────────────────────
# Gráfica Fase
# ─────────────────────────────────────────────

line_fase, = ax_fase.semilogx(f_fase, fase, color=COLOR_PURPLE, lw=2)
ax_fase.axhline(0,   color=COLOR_BORDER, lw=0.8)
ax_fase.axhline(45,  color=COLOR_BORDER, lw=0.5, ls=":")
ax_fase.axhline(-45, color=COLOR_BORDER, lw=0.5, ls=":")

vline_res2 = ax_fase.axvline(f0, color=COLOR_ORANGE, linestyle="--", lw=1.2, alpha=0.85)

ax_fase.set_title("Fase", color=COLOR_TEXT, pad=4, fontsize=9)
ax_fase.set_xlabel("Frecuencia (Hz)")
ax_fase.set_ylabel("Fase (°)")
ax_fase.set_xlim(10, 1e6)
ax_fase.set_ylim(-100, 100)
ax_fase.grid(True, which="both", alpha=0.3)


# ─────────────────────────────────────────────
# Gráfica Temporal
# ─────────────────────────────────────────────

line_temp, = ax_temp.plot(t_ms, y_step, color=COLOR_GREEN, lw=2)
ax_temp.axhline(1.0, color=COLOR_BORDER, lw=0.8, ls="--")

ax_temp.set_title("Respuesta al Escalón\n(Voltaje en C)", color=COLOR_TEXT, pad=6, fontsize=9)
ax_temp.set_xlabel("Tiempo (ms)")
ax_temp.set_ylabel("Vc / Vin")
ax_temp.set_xlim(0, T_VEC[-1] * 1000)
ax_temp.grid(True, alpha=0.3)


# ─────────────────────────────────────────────
# Panel de parámetros
# ─────────────────────────────────────────────

# ✅ MEJORA: panel de info que faltaba en la versión de Guadalupe
ax_info = fig.add_axes([0.73, 0.06, 0.24, 0.20])
ax_info.set_facecolor(COLOR_PANEL)
for sp in ax_info.spines.values():
    sp.set_edgecolor(COLOR_BORDER)
ax_info.set_xticks([]); ax_info.set_yticks([])
ax_info.set_title("Parámetros", color=COLOR_ACCENT, fontsize=9, pad=4)

txt_info = ax_info.text(
    0.05, 0.95, "", transform=ax_info.transAxes,
    color=COLOR_TEXT, fontsize=8.5, va="top", fontfamily="monospace"
)

def actualizar_info(R, L, C):
    omega0, f0, alpha, Q, BW, zeta, tipo = calcular_parametros(R, L, C)
    txt_info.set_text(
        f"  ω₀  = {omega0:.1f} rad/s\n"
        f"  f₀  = {f0:.2f} Hz\n"
        f"  Q   = {Q:.3f}\n"
        f"  ζ   = {zeta:.4f}\n"
        f"  BW  = {BW/(2*np.pi):.2f} Hz\n"
        f"  α   = {alpha:.2f} Np/s\n\n"
        f"  {tipo}"
    )

actualizar_info(R0, L0, C0)


# ─────────────────────────────────────────────
# Sliders
# ─────────────────────────────────────────────

skw = dict(color=COLOR_ACCENT, track_color=COLOR_BORDER,
           handle_style={"facecolor": COLOR_ACCENT, "edgecolor": COLOR_TEXT, "size": 10})

ax_R = fig.add_axes([0.07, 0.19, 0.55, 0.025]); ax_R.set_facecolor(COLOR_PANEL)
ax_L = fig.add_axes([0.07, 0.14, 0.55, 0.025]); ax_L.set_facecolor(COLOR_PANEL)
ax_C = fig.add_axes([0.07, 0.09, 0.55, 0.025]); ax_C.set_facecolor(COLOR_PANEL)

sl_R = Slider(ax_R, "R (Ω)",  0.1, 200.0, valinit=R0,     valstep=0.5, **skw)
sl_L = Slider(ax_L, "L (mH)", 1.0, 500.0, valinit=L0*1e3, valstep=1.0, **skw)
sl_C = Slider(ax_C, "C (µF)", 1.0,1000.0, valinit=C0*1e6, valstep=1.0, **skw)

for sl in [sl_R, sl_L, sl_C]:
    sl.label.set_color(COLOR_TEXT)
    sl.valtext.set_color(COLOR_ORANGE)


# ─────────────────────────────────────────────
# Radio buttons
# ─────────────────────────────────────────────

ax_radio = fig.add_axes([0.73, 0.27, 0.24, 0.13])
ax_radio.set_facecolor(COLOR_PANEL)
for sp in ax_radio.spines.values():
    sp.set_edgecolor(COLOR_BORDER)

radio = RadioButtons(
    ax_radio,
    ("Corriente |I|", "Impedancia |Z|", "Tensión en C", "Tensión en L"),
    active=0
)
for lbl in radio.labels:
    lbl.set_color(COLOR_TEXT)
    lbl.set_fontsize(8.5)

ax_radio.set_title("Mostrar", color=COLOR_ACCENT, fontsize=9, pad=4)


# ─────────────────────────────────────────────
# Botón Reset
# ─────────────────────────────────────────────

ax_btn = fig.add_axes([0.73, 0.23, 0.10, 0.03])
btn = Button(ax_btn, "Reset", color=COLOR_BORDER, hovercolor=COLOR_ACCENT)
btn.label.set_color(COLOR_TEXT)
btn.label.set_fontsize(9)


# ─────────────────────────────────────────────
# Actualización con debounce (evita trabas)
# ─────────────────────────────────────────────

_timer = [None]

def _do_update():
    R = sl_R.val
    L = sl_L.val * 1e-3
    C = sl_C.val * 1e-6
    modo = MODOS_MAP[radio.value_selected]

    f, mag, ylabel = respuesta_frecuencia(R, L, C, modo)
    f_fase, fase   = fase_frecuencia(R, L, C)
    t_ms, y_step   = respuesta_temporal(R, L, C)
    omega0, f0, *_ = calcular_parametros(R, L, C)

    ymin, ymax = mag.min(), mag.max()

    line_mag.set_ydata(mag)
    ax_mag.set_ylabel(ylabel)
    ax_mag.set_ylim(ymin * 0.5, ymax * 2)
    vline_res.set_xdata([f0])
    vline_res2.set_xdata([f0])
    text_f0.set_text(f"f₀ = {f0:.1f} Hz")

    line_fase.set_ydata(fase)

    line_temp.set_xdata(t_ms)
    line_temp.set_ydata(y_step)
    ax_temp.set_xlim(0, t_ms[-1])
    ax_temp.set_ylim(min(y_step.min() - 0.05, -0.1),
                     max(y_step.max() + 0.05, 1.2))

    actualizar_info(R, L, C)
    fig.canvas.draw_idle()

def update(_=None):
    if _timer[0] is not None:
        try: _timer[0].stop()
        except Exception: pass
    t = fig.canvas.new_timer(interval=90)
    t.single_shot = True
    t.add_callback(_do_update)
    t.start()
    _timer[0] = t

def reset(_):
    sl_R.reset(); sl_L.reset(); sl_C.reset()

sl_R.on_changed(update)
sl_L.on_changed(update)
sl_C.on_changed(update)
radio.on_clicked(update)
btn.on_clicked(reset)


# ─────────────────────────────────────────────
# Leyenda inferior
# ─────────────────────────────────────────────

fig.text(0.07, 0.03,
    "🔵 Azul: magnitud   🟠 Naranja: resonancia f₀   "
    "🟣 Morado: fase   🟢 Verde: respuesta temporal",
    color="#8b949e", fontsize=7.5, fontfamily="monospace"
)

plt.show()