#!/usr/bin/env python3
"""Draw the Marrakesh workflow and logical circuits for the manuscript."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Rectangle


WIDTH = 6.45
INK = "#15263D"
TEXT = "#264158"
WIRE = "#253F56"
BORDER = "#9CAFC1"
RULE = "#C7D3DE"
LIGHT = "#F1F5F8"
TEAL = "#086C70"
TEAL_LIGHT = "#E6F4F2"
VIOLET = "#563F80"
VIOLET_LIGHT = "#F0ECF8"
WHITE = "#FFFFFF"
ROLE_LABELS = (r"$R_0$", r"$S_1$", r"$M_2$", r"$O_3$")
GROUND_STATES = tuple(label + r"  $\vert 0\rangle$" for label in ROLE_LABELS)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "marrakesh-manuscript-figures",
})


def canvas(height):
    figure = plt.figure(figsize=(WIDTH, height), facecolor=WHITE)
    axes = figure.add_axes((0, 0, 1, 1))
    axes.set(xlim=(0, WIDTH), ylim=(0, height))
    axes.set_axis_off()
    return figure, axes


def label(axes, x, y, text, *, size=9.25, color=INK, weight="normal", align="left"):
    return axes.text(x, y, text, fontsize=size, color=color, weight=weight,
                     ha=align, va="center", zorder=6)


def panel(axes, letter, title, y):
    label(axes, 0.12, y, letter, size=11.4, weight="bold")
    label(axes, 0.36, y, title, size=10.75, weight="bold")


def rule(axes, y, start=0.13, end=6.32):
    axes.plot([start, end], [y, y], color=RULE, lw=0.75, zorder=0)


def arrow(axes, start, end, *, color=TEXT, scale=9.5):
    axes.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=scale,
                                   color=color, linewidth=0.95, shrinkA=0, shrinkB=0,
                                   zorder=2))


def card(axes, x, y, width, height, title, lines, *, fill, edge, accent,
         title_size=10, body_size=8.65, title_offset=0.15, first_line=0.35, spacing=0.15):
    axes.add_patch(FancyBboxPatch((x, y), width, height,
                                  boxstyle="round,pad=0,rounding_size=0.075",
                                  facecolor=fill, edgecolor=edge, linewidth=0.85, zorder=2))
    label(axes, x + 0.12, y + height - title_offset, title,
          size=title_size, color=accent, weight="bold")
    for index, text in enumerate(lines):
        label(axes, x + 0.12, y + height - first_line - index * spacing,
              text, size=body_size, color=INK)


def workflow_figure():
    figure, axes = canvas(4.78)
    panel(axes, "a", "Experiment sequence", 4.60)

    sequence = (
        ("Pilot witness", "Bypass and witness"),
        ("Late-phase pairs", r"$I$ vs. $Z$ after hold"),
        ("Matched control", "Early and late phases"),
        ("Confirmation", "Fresh shots"),
    )
    x_positions = (0.12, 1.71, 3.30, 4.89)
    top_width = 1.44
    for index, (x, (title, detail)) in enumerate(zip(x_positions, sequence)):
        final = index == len(sequence) - 1
        card(axes, x, 3.94, top_width, 0.49, title, (detail,),
             fill=TEAL_LIGHT if final else LIGHT, edge=TEAL if final else BORDER,
             accent=TEAL if final else INK, title_size=9.2, body_size=8.1,
             title_offset=0.145, first_line=0.335)
    for left, right in zip(x_positions, x_positions[1:]):
        arrow(axes, (left + top_width + 0.018, 4.185), (right - 0.014, 4.185), scale=7.2)

    panel(axes, "b", "Confirmation design and decision", 3.70)
    left_x, right_x, column_width = 0.12, 3.32, 3.01
    witness_colors = dict(fill=TEAL_LIGHT, edge=TEAL, accent=TEAL)
    phase_colors = dict(fill=VIOLET_LIGHT, edge=VIOLET, accent=VIOLET)

    card(axes, left_x, 2.77, column_width, 0.70, "Freeze the count rule", (
        r"Local bypass bound $F_{\Phi^+}\leq\min(1,\, 1/2+2m)$",
        r"Set $T(k)$ for a modeled 5% false-rejection limit",
    ), **witness_colors)
    card(axes, right_x, 2.77, column_width, 0.70, "Specify the phase analysis", (
        r"Early original, driven $I$, driven $Z$ on $M$",
        r"Late $I$ or $Z$ and three simultaneous bounds",
    ), **phase_colors)

    card(axes, left_x, 1.76, column_width, 0.82, "Acquire witness and bypass data", (
        r"Decoded bypass ones $K$ from 1,500 shots",
        r"Witness passes $W$ from 3,000 shots",
        "Six readout controls at 512 shots each",
    ), **witness_colors)
    card(axes, right_x, 1.76, column_width, 0.82, "Acquire matched phase data", (
        "Six early–late combinations",
        r"2,048 $XX/YY$ shots per condition",
    ), **phase_colors)

    card(axes, left_x, 0.77, column_width, 0.80, "Witness criteria", (
        r"Witness pass count $W\geq T(K)$",
        r"At most 31 errors in each readout control",
    ), **witness_colors)
    card(axes, right_x, 0.77, column_width, 0.80, "Phase criteria", (
        r"Original contrast lower bound $\geq40$ pp",
        r"Driven-$I$ contrast lower bound $\geq40$ pp",
        r"Absolute residual upper bound $\leq5$ pp",
    ), **phase_colors, body_size=8.35)

    col_centers = (left_x + column_width / 2, right_x + column_width / 2)
    for x in col_centers:
        arrow(axes, (x, 2.72), (x, 2.61))
        arrow(axes, (x, 1.71), (x, 1.60))
        axes.plot([x, x], [0.74, 0.635], color=TEXT, lw=0.95, zorder=1)
    mid = WIDTH / 2
    axes.plot(list(col_centers), [0.635, 0.635], color=TEXT, lw=0.95, zorder=1)
    arrow(axes, (mid, 0.635), (mid, 0.51))
    axes.add_patch(FancyBboxPatch((0.37, 0.11), 5.71, 0.37,
                                  boxstyle="round,pad=0,rounding_size=0.075",
                                  facecolor=INK, edgecolor=INK, zorder=2))
    label(axes, mid, 0.295, "All five prespecified criteria met on the Marrakesh layout",
          size=9.5, color=WHITE, weight="bold", align="center")
    return figure


def wires(axes, rows, names, *, start=0.87, end=6.30, name_x=0.13):
    for y, name in zip(rows, names):
        label(axes, name_x, y, name, size=10)
        axes.plot([start, end], [y, y], color=WIRE, lw=0.95, zorder=1)


def gate(axes, x, y, name, *, width=0.34, height=0.235, fill=WHITE, edge=WIRE,
         size=10):
    axes.add_patch(Rectangle((x - width / 2, y - height / 2), width, height,
                             facecolor=fill, edgecolor=edge, linewidth=0.95, zorder=4))
    label(axes, x, y, name, size=size, align="center", color=INK)


def exchange(axes, x, upper, lower, name, *, width=0.78):
    margin = 0.11
    axes.add_patch(Rectangle((x - width / 2, lower - margin),
                             width, upper - lower + 2 * margin,
                             facecolor=TEAL_LIGHT, edgecolor=TEAL, linewidth=1.0, zorder=4))
    label(axes, x, (upper + lower) / 2, name, size=10, align="center", color=INK)


def cnot(axes, x, control, target):
    axes.plot([x, x], [target, control], color=WIRE, lw=1.1, zorder=3)
    axes.add_patch(Circle((x, control), 0.037, facecolor=WIRE, edgecolor=WIRE, zorder=4))
    axes.add_patch(Circle((x, target), 0.075, facecolor=WHITE,
                          edgecolor=WIRE, linewidth=1.1, zorder=4))
    axes.plot([x - 0.075, x + 0.075], [target, target], color=WIRE, lw=1.0, zorder=5)
    axes.plot([x, x], [target - 0.075, target + 0.075], color=WIRE, lw=1.0, zorder=5)


def hold(axes, left, right, top, bottom):
    low, high = bottom - 0.12, top + 0.12
    axes.add_patch(Rectangle((left, low), right - left, high - low, facecolor=LIGHT,
                             edgecolor="none", zorder=0))
    for x in (left, right):
        axes.plot([x, x], [low, high], color=BORDER, lw=0.85, linestyle=(0, (2, 2)), zorder=2)


def measure(axes, x, y, *, height=0.235, edge=WIRE):
    width = 0.34
    axes.add_patch(Rectangle((x - width / 2, y - height / 2), width, height,
                             facecolor=WHITE, edgecolor=edge, linewidth=0.95, zorder=4))
    axes.add_patch(Arc((x, y - 0.035), 0.192, 0.136, theta1=9, theta2=171,
                        color=edge, linewidth=0.83, zorder=5))
    axes.plot([x - 0.015, x + 0.068], [y - 0.049, y + 0.063],
              color=edge, lw=0.84, zorder=5)


def pauli_readout(axes, reference, output, *, basis_x, mask_x, measurement_x):
    for wire, mask in ((reference, r"$X^{b_R}$"), (output, r"$X^{b_O}$")):
        gate(axes, basis_x, wire, r"$B_P$", width=0.40)
        gate(axes, mask_x, wire, mask, width=0.46)
        measure(axes, measurement_x, wire)


def witness_circuit_figure():
    figure, axes = canvas(5.48)
    panel(axes, "a", "Fresh-output witness", 5.31)
    r, s, m, o = (4.66, 4.36, 4.06, 3.76)
    hold(axes, 2.92, 3.67, r, o)
    wires(axes, (r, s, m, o), GROUND_STATES)
    gate(axes, 1.13, r, r"$H$", width=0.27)
    cnot(axes, 1.58, r, s)
    exchange(axes, 2.26, s, m, r"$U_{SM}(+\theta)$", width=0.86)
    exchange(axes, 4.21, m, o, r"$U_{OM}(-\theta)$", width=0.89)
    pauli_readout(axes, r, o, basis_x=4.95, mask_x=5.50, measurement_x=6.03)
    for center, name in ((2.26, "Write"), (3.295, r"1 µs hold"),
                         (4.21, "Retrieve"), (5.49, "Masked Pauli readout")):
        label(axes, center, 4.94, name, size=8.65, color=TEXT, align="center")
    label(axes, 0.13, 3.45,
          r"$\theta=2\arcsin\sqrt{0.65}$      $B_X=H$      $B_Y=HS^\dagger$      $B_Z=I$",
          size=9.4, color=TEXT)
    rule(axes, 3.24)

    panel(axes, "b", "Idle-bypass calibration", 3.04)
    r, s, m, o = (2.56, 2.28, 2.00, 1.72)
    hold(axes, 2.92, 3.67, r, o)
    wires(axes, (r, s, m, o), GROUND_STATES)
    gate(axes, 1.58, s, r"$X^{s}$", width=0.38)
    gate(axes, 5.50, o, r"$X^{b_O}$", width=0.46)
    measure(axes, 6.03, o)
    label(axes, 3.295, 2.81, r"1 µs hold", size=8.65, color=TEXT, align="center")
    label(axes, 0.13, 1.44, r"Draw $s\in\{0,1\}$ uniformly and count decoded ones on $O_3$.",
          size=9.2, color=TEXT)
    rule(axes, 1.24)

    panel(axes, "c", "Prepared-state readout controls", 1.03)
    label(axes, 0.13, 0.775, "Output bit", size=9.0, weight="bold", color=TEXT)
    label(axes, 3.33, 0.775, "Reference–output parity", size=9.0, weight="bold", color=TEXT)
    axes.plot([3.15, 3.15], [0.14, 0.85], color=RULE, lw=0.75, zorder=0)

    wires(axes, (0.51,), (GROUND_STATES[3],), start=0.85, end=2.93)
    gate(axes, 1.58, 0.51, r"$X^{s_O}$", width=0.45)
    measure(axes, 2.46, 0.51)
    label(axes, 0.13, 0.115, r"Prepare $\vert0\rangle$ or $\vert1\rangle$.", size=8.9, color=TEXT)

    wires(axes, (0.55, 0.29), (GROUND_STATES[0], GROUND_STATES[3]),
          start=4.12, end=6.28, name_x=3.33)
    gate(axes, 4.80, 0.55, r"$X^{s_R}$", width=0.45, height=0.20)
    gate(axes, 4.80, 0.29, r"$X^{s_O}$", width=0.45, height=0.20)
    measure(axes, 5.72, 0.55, height=0.20)
    measure(axes, 5.72, 0.29, height=0.20)
    label(axes, 3.33, 0.10, r"Prepare all four $\vert s_Rs_O\rangle$ basis states.",
          size=8.75, color=TEXT)
    return figure


def pulse_gap(axes, y):
    left, right = 3.13, 4.10
    axes.add_patch(Rectangle((left, y - 0.115), right - left, 0.23,
                             facecolor=LIGHT, edgecolor=BORDER,
                             linewidth=0.80, linestyle=(0, (2, 2)), zorder=3))
    label(axes, (left + right) / 2, y, "32 ns gap", size=9.25, color=TEXT, align="center")


def phase_circuit_figure():
    figure, axes = canvas(4.95)
    panel(axes, "a", "Memory interventions in the write–hold–retrieve circuit", 4.77)
    r, s, m, o = (4.16, 3.88, 3.60, 3.32)
    hold(axes, 2.93, 3.67, r, o)
    wires(axes, (r, s, m, o), GROUND_STATES)
    gate(axes, 1.08, r, r"$H$", width=0.26)
    cnot(axes, 1.45, r, s)
    exchange(axes, 2.06, s, m, r"$U_{SM}(+\theta)$", width=0.80)
    gate(axes, 2.69, m, r"$E$", fill=VIOLET_LIGHT, edge=VIOLET, width=0.32)
    gate(axes, 3.91, m, r"$L$", fill=VIOLET_LIGHT, edge=VIOLET, width=0.32)
    exchange(axes, 4.57, m, o, r"$U_{OM}(-\theta)$", width=0.82)
    pauli_readout(axes, r, o, basis_x=5.21, mask_x=5.68, measurement_x=6.13)
    for center, name in ((2.69, "Early"), (3.30, r"1 µs hold"), (3.91, "Late"),
                         (5.63, "Masked Pauli readout")):
        label(axes, center, 4.45, name, size=8.65, align="center", color=TEXT)
    rule(axes, 3.03)

    panel(axes, "b", r"Early settings $E$ on $M_2$", 2.84)
    original, driven_i, driven_z = 2.47, 2.07, 1.67
    wires(axes, (original, driven_i, driven_z),
          ("Original", r"Driven $I$", r"Driven $Z$"), start=1.22, end=6.31)
    for row in (driven_i, driven_z):
        gate(axes, 1.80, row, r"$X$", fill=TEAL_LIGHT, edge=TEAL)
        pulse_gap(axes, row)
        gate(axes, 4.45, row, r"$X$", fill=TEAL_LIGHT, edge=TEAL)
    gate(axes, 2.56, driven_z, r"$R_Z(-\pi/2)$", width=0.89, fill=VIOLET_LIGHT, edge=VIOLET)
    gate(axes, 5.25, driven_z, r"$R_Z(+\pi/2)$", width=0.89, fill=VIOLET_LIGHT, edge=VIOLET)
    rule(axes, 1.41)

    panel(axes, "c", r"Late settings $L$ on $M_2$", 1.22)
    wires(axes, (0.88, 0.55), (r"Identity $I$", r"Phase $Z$"), start=1.22, end=6.31)
    gate(axes, 3.60, 0.55, r"$R_Z(\pi)$", width=0.76, fill=VIOLET_LIGHT, edge=VIOLET)
    label(axes, 0.13, 0.18, "The matched run crosses all three early settings with both late settings.",
          size=9.0, color=TEXT)
    return figure


def save(figure, output, stem, png_dpi):
    figure.savefig(output / f"{stem}.pdf",
                   metadata={"Title": stem, "CreationDate": None, "ModDate": None})
    figure.savefig(output / f"{stem}.svg", metadata={"Title": stem, "Date": None})
    figure.savefig(output / f"{stem}.png", dpi=png_dpi,
                   metadata={"Software": "Matplotlib"})
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "build" / "figures",
                        help="Directory for the PDF, SVG, and PNG figures.")
    parser.add_argument("--png-dpi", type=int, default=600, help="PNG resolution (default: 600 dpi).")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    figures = (
        (workflow_figure, "Fig1_Study_Workflow"),
        (witness_circuit_figure, "Fig2_Witness_and_Calibration_Circuits"),
        (phase_circuit_figure, "Fig4_Memory_Phase_Control_Circuits"),
    )
    for draw, stem in figures:
        save(draw(), args.output, stem, args.png_dpi)
        print(f"{stem}: PDF, SVG, {args.png_dpi}-dpi PNG")


if __name__ == "__main__":
    main()
