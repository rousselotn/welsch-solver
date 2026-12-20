"""
Draw the illustration of the README: docs/gnc-light.svg and docs/gnc-dark.svg.

    python docs/make_figure.py

A 1-D toy problem with 3 exact equations (satisfied at s = 0) and 2 concealed
ones (satisfied near s = 5.25).  Both panels plot the Welsch objective without
its sigma^2 factor,

    J_sigma(s) = sum_i 1 - exp(-(c_i - s)^2 / (2 sigma^2)),

which tends to the number of violated equations as sigma goes to 0.  On the
left the scale is fixed at its final value and gradient descent from s = 3.5
ends in the basin of the concealed equations.  On the right the scale decreases
from 4 to 0.7 and the estimate follows the minimum down to s = 0.
"""

from pathlib import Path

import numpy as np

C = np.array([0.0, 0.0, 0.0, 5.0, 5.5])      # 3 exact equations, 2 concealed
S0 = 3.5                                     # starting estimate
SIGMA_START, SIGMA_END = 4.0, 0.7
SIGMA_MID = 2.0                              # intermediate scale kept on the figure

X_MIN, X_MAX, Y_MAX = -2.0, 8.0, 6.6
WIDTH, HEIGHT = 980, 372
PLOT_TOP, PLOT_BOTTOM = 44, 318
PANELS = {"fixed": (62, 422), "gnc": (540, 900)}   # x range of each plot, in pixels
TICK = 5

LOOP_SECONDS, LOOPS = 11, 3
T_START, T_DESCENT, T_ANNEAL = 0.07, 0.25, 0.80    # fractions of the loop

THEMES = {
    "light": dict(ink="#111111", grid="#9a9a9a", surface="#ffffff"),
    "dark": dict(ink="#e2e2e2", grid="#6e7681", surface="#0d1117"),
}
FONT = "'Latin Modern Roman', 'CMU Serif', 'Computer Modern Serif', 'Times New Roman', Times, 'Liberation Serif', serif"
SIGMA = '<tspan font-style="italic">&#963;</tspan>'
DASHES = {SIGMA_START: "1 4", SIGMA_MID: "7 4"}     # sigma = 4 dotted, sigma = 2 dashed, final scale solid


def objective(s, sigma):
    r = C[None, :] - np.atleast_1d(s)[:, None]
    return np.sum(1.0 - np.exp(-r ** 2 / (2 * sigma ** 2)), axis=1)


def gradient(s, sigma):
    r = C - s
    return float(np.sum(-r / sigma ** 2 * np.exp(-r ** 2 / (2 * sigma ** 2))))


def descend(s, sigma, steps=20000):
    """Gradient descent to the local minimum of J_sigma reached from s."""
    step = 0.2 * sigma ** 2
    for _ in range(steps):
        s -= step * gradient(s, sigma)
    return s


def ease(u):
    return u * u * (3 - 2 * u)


class Panel:
    def __init__(self, x0, x1):
        self.x0, self.x1 = x0, x1

    def x(self, s):
        return self.x0 + (np.asarray(s) - X_MIN) / (X_MAX - X_MIN) * (self.x1 - self.x0)

    def y(self, v):
        return PLOT_BOTTOM - np.asarray(v) / Y_MAX * (PLOT_BOTTOM - PLOT_TOP)

    def curve(self, sigma, n=180):
        s = np.linspace(X_MIN, X_MAX, n)
        xs, ys = self.x(s), self.y(objective(s, sigma))
        return "M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs, ys))

    def point(self, s, sigma):
        return float(self.x(s)), float(self.y(objective(s, sigma)[0]))


def fmt(values):
    return ";".join(f"{v:.1f}" for v in values)


def animate(attribute, values, key_times):
    return (f'<animate attributeName="{attribute}" dur="{LOOP_SECONDS}s" repeatCount="{LOOPS}" fill="freeze" '
            f'keyTimes="{";".join(f"{t:.4f}" for t in key_times)}" values="{values}"/>')


def fade_in(at):
    """Hidden until `at` (a fraction of the loop), then shown until the loop ends."""
    return animate("opacity", "0;0;1;1", [0, at, min(at + 0.04, 1.0), 1])


def text(x, y, content, theme, anchor="middle", extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" fill="{theme["ink"]}"{extra}>{content}</text>'


def cross(x, y, theme, r=3.2):
    return (f'<path d="M{x - r:.1f},{y - r:.1f} L{x + r:.1f},{y + r:.1f} M{x - r:.1f},{y + r:.1f} L{x + r:.1f},{y - r:.1f}" '
            f'stroke="{theme["ink"]}" stroke-width="1.2"/>')


def plus(x, y, theme, r=3.5):
    return (f'<path d="M{x - r:.1f},{y:.1f} L{x + r:.1f},{y:.1f} M{x:.1f},{y - r:.1f} L{x:.1f},{y + r:.1f}" '
            f'stroke="{theme["ink"]}" stroke-width="1"/>')


def frame(panel, theme, title):
    """Boxed axes with ticks on the four sides, the grid and the equations."""
    ink = theme["ink"]
    mid = (panel.x0 + panel.x1) / 2
    out = [text(mid, PLOT_TOP - 16, title, theme, extra=' font-size="17"')]
    lines = []
    for v in range(1, 7):
        y = round(float(panel.y(v))) + 0.5
        out.append(f'<line x1="{panel.x0}" x2="{panel.x1}" y1="{y}" y2="{y}" stroke="{theme["grid"]}" '
                   f'stroke-width="0.7" stroke-dasharray="1 5"/>')
        lines.append(f'M{panel.x0},{y} h{TICK} M{panel.x1},{y} h{-TICK}')
    for v in range(0, 7):
        out.append(text(panel.x0 - 8, float(panel.y(v)) + 4.5, str(v), theme, anchor="end"))
    for v in range(-2, 9, 2):
        x = round(float(panel.x(v))) + 0.5
        label = f"&#8722;{-v}" if v < 0 else str(v)
        out.append(text(x, PLOT_BOTTOM + 18, label, theme))
        if X_MIN < v < X_MAX:
            lines.append(f'M{x},{PLOT_BOTTOM} v{-TICK} M{x},{PLOT_TOP} v{TICK}')
    out.append(f'<path d="{" ".join(lines)}" stroke="{ink}" shape-rendering="crispEdges"/>')
    out.append(f'<rect x="{panel.x0 + 0.5}" y="{PLOT_TOP + 0.5}" width="{panel.x1 - panel.x0}" '
               f'height="{PLOT_BOTTOM - PLOT_TOP}" fill="none" stroke="{ink}" shape-rendering="crispEdges"/>')
    out.append(text(mid, PLOT_BOTTOM + 41, 'estimate <tspan font-style="italic">s</tspan>', theme))

    # the equations, as crosses above the axis: one cross each, stacked where they coincide
    stacked = {}
    for c in C:
        stacked[c] = stacked.get(c, 0) + 1
        out.append(cross(float(panel.x(c)), PLOT_BOTTOM - 8 * stacked[c], theme))
    out.append(text(float(panel.x(0)) + 10, PLOT_BOTTOM - 11, "3 exact", theme, anchor="start"))
    out.append(text(float(panel.x(5.25)), PLOT_BOTTOM - 19, "2 concealed", theme))
    return out


def start_marker(x, y, theme, label_dx, label_dy, anchor):
    return [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{theme["surface"]}" stroke="{theme["ink"]}" stroke-width="1.2"/>',
            text(x + label_dx, y + label_dy, "start", theme, anchor=anchor)]


def note(panel, s, y_tip, content, theme, at, anchor):
    """A remark at the top of the panel, with an arrow down to (s, y_tip), shown from `at` on."""
    x, y0 = float(panel.x(s)), float(panel.y(5.55))
    text_x = {"start": panel.x0 + 10, "end": panel.x1 - 10}[anchor]
    return [f'<g opacity="1">{fade_in(at)}',
            text(text_x, float(panel.y(5.85)), content, theme, anchor=anchor),
            f'<path d="M{x:.1f},{y0:.1f} L{x:.1f},{y_tip - 6:.1f}" stroke="{theme["ink"]}"/>',
            f'<path d="M{x - 3.5:.1f},{y_tip - 8:.1f} L{x:.1f},{y_tip:.1f} L{x + 3.5:.1f},{y_tip - 8:.1f} Z" fill="{theme["ink"]}"/>',
            '</g>']


def ball(xs, ys, key_times, theme):
    return [f'<circle cx="{xs[-1]:.1f}" cy="{ys[-1]:.1f}" r="5.5" fill="{theme["ink"]}" stroke="{theme["surface"]}" stroke-width="1.5">',
            animate("cx", fmt(xs), key_times), animate("cy", fmt(ys), key_times), '</circle>']


def build(theme):
    ink = theme["ink"]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" width="{WIDTH}" height="{HEIGHT}" '
           f'font-family="{FONT}" font-size="15" role="img" '
           f'aria-label="A fixed small scale gets stuck in a local minimum; a decreasing scale reaches the global minimum.">']
    # an opaque background: GitHub picks the file from the browser's colour scheme, which can differ from the page's theme
    out.append(f'<rect width="{WIDTH}" height="{HEIGHT}" rx="6" fill="{theme["surface"]}"/>')

    # ---------------- left: fixed scale ----------------
    P = Panel(*PANELS["fixed"])
    out += frame(P, theme, f'Fixed scale, {SIGMA} = {SIGMA_END}')
    out.append(f'<text transform="translate(20,{(PLOT_TOP + PLOT_BOTTOM) / 2}) rotate(-90)" text-anchor="middle" '
               f'fill="{ink}">violated equations (smoothed)</text>')
    out.append(f'<path d="{P.curve(SIGMA_END)}" fill="none" stroke="{ink}" stroke-width="1.5" stroke-linejoin="round"/>')

    s_stuck = descend(S0, SIGMA_END)
    path_s = S0 + (s_stuck - S0) * ease(np.linspace(0, 1, 24))
    pts = [P.point(s, SIGMA_END) for s in path_s]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    key_times = [0] + list(np.linspace(T_START, T_DESCENT + 0.12, len(xs))) + [1]
    out += start_marker(xs[0], ys[0], theme, -8, 17, "end")
    out += ball([xs[0]] + xs + [xs[-1]], [ys[0]] + ys + [ys[-1]], key_times, theme)
    out += note(P, s_stuck, ys[-1] - 9, "local minimum, 3 of 5 violated", theme, T_DESCENT + 0.12, "end")

    # ---------------- right: graduated non-convexity ----------------
    P = Panel(*PANELS["gnc"])
    out += frame(P, theme, f'Decreasing scale, {SIGMA} from {SIGMA_START:g} to {SIGMA_END}')

    sigmas = np.geomspace(SIGMA_START, SIGMA_END, 40)
    sigma_times = np.linspace(T_DESCENT, T_ANNEAL, len(sigmas))
    t_mid = float(np.interp(-SIGMA_MID, -sigmas, sigma_times))    # when the scale passes SIGMA_MID

    # scales already visited, kept as dotted and dashed curves and named at their right end
    for sigma, at in ((SIGMA_START, None), (SIGMA_MID, t_mid), (SIGMA_END, T_ANNEAL - 0.04)):
        shown = fade_in(at) if at is not None else ""
        if sigma != SIGMA_END:
            out.append(f'<path d="{P.curve(sigma)}" fill="none" stroke="{ink}" stroke-width="1.1" '
                       f'stroke-dasharray="{DASHES[sigma]}" stroke-linecap="round" opacity="1">{shown}</path>')
        out.append(f'<text x="{P.x1 + 8}" y="{float(P.y(objective(X_MAX, sigma)[0])) + 4.5:.1f}" '
                   f'fill="{ink}" opacity="1">{SIGMA} = {sigma:g}{shown}</text>')

    # the curve at the current scale and the estimate that follows its minimum
    curves = [P.curve(s) for s in sigmas]
    curve_times = [0] + list(sigma_times) + [1]
    out.append(f'<path d="{curves[-1]}" fill="none" stroke="{ink}" stroke-width="1.5" stroke-linejoin="round">'
               + animate("d", ";".join([curves[0]] + curves + [curves[-1]]), curve_times) + '</path>')

    s_first = descend(S0, SIGMA_START)
    descent_s = S0 + (s_first - S0) * ease(np.linspace(0, 1, 16))
    pts = [P.point(s, SIGMA_START) for s in descent_s]
    times = list(np.linspace(T_START, T_DESCENT, len(pts)))
    s = s_first
    for i, (sigma, t) in enumerate(zip(sigmas[1:], sigma_times[1:]), start=1):
        s = descend(s, sigma, steps=4000)       # warm start from the previous scale
        pts.append(P.point(s, sigma))
        times.append(float(t))
        if i % 3 == 0 and i < len(sigmas) - 3:  # a mark where the estimate has been
            out.append(f'<g opacity="1">{fade_in(float(t))}{plus(*pts[-1], theme)}</g>')
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    out += start_marker(pts[0][0], pts[0][1], theme, -7, -9, "end")
    out += ball([xs[0]] + xs + [xs[-1]], [ys[0]] + ys + [ys[-1]], [0] + times + [1], theme)
    out += note(P, s, ys[-1] - 9, "global minimum, 2 of 5 violated", theme, T_ANNEAL, "start")

    out.append('</svg>')
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    for name, theme in THEMES.items():
        (here / f"gnc-{name}.svg").write_text(build(theme))
        print(f"wrote docs/gnc-{name}.svg")
