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
GHOST_SIGMAS = (4.0, 2.0)                    # intermediate scales kept on the figure

X_MIN, X_MAX, Y_MAX = -2.0, 8.0, 5.4
WIDTH, HEIGHT = 980, 412
PLOT_TOP, PLOT_BOTTOM = 104, 338
PANELS = {"fixed": (58, 418), "gnc": (540, 900)}   # x range of each plot, in pixels

LOOP_SECONDS, LOOPS = 11, 3
T_START, T_DESCENT, T_ANNEAL = 0.07, 0.25, 0.80    # fractions of the loop

THEMES = {
    "light": dict(text="#191919", muted="#666666", grid="#e3e3e3", axis="#b5b5b5", surface="#ffffff",
                  ramp=("#84b9f3", "#257de0", "#0f4a96"), good="#0aac23", bad="#dc3c3d"),
    "dark": dict(text="#efefef", muted="#9c9c9c", grid="#262b33", axis="#4a505a", surface="#0d1117",
                 ramp=("#1757ac", "#338ced", "#9dc8f7"), good="#0aac23", bad="#eb6263"),
}
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"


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


def axes(panel, theme, y_labels):
    out = []
    for v in range(0, 6):
        y = float(panel.y(v))
        color = theme["axis"] if v == 0 else theme["grid"]
        out.append(f'<line x1="{panel.x0}" x2="{panel.x1}" y1="{y:.1f}" y2="{y:.1f}" stroke="{color}"/>')
        if y_labels:
            out.append(f'<text x="{panel.x0 - 10}" y="{y + 4:.1f}" text-anchor="end" fill="{theme["muted"]}">{v}</text>')
    for v in (0, 2, 4, 6, 8):
        x = float(panel.x(v))
        out.append(f'<text x="{x:.1f}" y="{PLOT_BOTTOM + 19}" text-anchor="middle" fill="{theme["muted"]}">{v}</text>')
    mid = (panel.x0 + panel.x1) / 2
    out.append(f'<text x="{mid}" y="{PLOT_BOTTOM + 42}" text-anchor="middle" fill="{theme["muted"]}">estimate s</text>')
    # the equations, as ticks on the baseline
    for c in C:
        x = float(panel.x(c))
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{PLOT_BOTTOM - 7}" y2="{PLOT_BOTTOM + 1}" '
                   f'stroke="{theme["text"]}" stroke-width="2" stroke-linecap="round"/>')
    out.append(f'<text x="{float(panel.x(0)):.1f}" y="{PLOT_BOTTOM - 14}" text-anchor="middle" '
               f'fill="{theme["muted"]}">3 exact</text>')
    out.append(f'<text x="{float(panel.x(5.25)):.1f}" y="{PLOT_BOTTOM - 14}" text-anchor="middle" '
               f'fill="{theme["muted"]}">2 concealed</text>')
    return out


def start_marker(x, y, theme, label_dx, label_dy, anchor):
    return [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{theme["surface"]}" stroke="{theme["text"]}" stroke-width="1.5"/>',
            f'<text x="{x + label_dx:.1f}" y="{y + label_dy:.1f}" text-anchor="{anchor}" fill="{theme["muted"]}">start</text>']


def verdict(panel, ok, text, theme, at):
    """Outcome of the panel, as a third header line shown from `at` on."""
    color = theme["good"] if ok else theme["bad"]
    icon = ("M-4.5,0.5 L-1.5,3.5 L4.5,-3.5" if ok else "M-3.5,-3.5 L3.5,3.5 M3.5,-3.5 L-3.5,3.5")
    return [f'<g opacity="1">{fade_in(at)}',
            f'<g transform="translate({panel.x0 + 8},73)"><circle r="8" fill="{color}"/>'
            f'<path d="{icon}" fill="none" stroke="#ffffff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></g>',
            f'<text x="{panel.x0 + 23}" y="78" fill="{theme["text"]}" font-weight="600">{text}</text>',
            '</g>']


def ball(xs, ys, key_times, theme):
    return [f'<circle cx="{xs[-1]:.1f}" cy="{ys[-1]:.1f}" r="6.5" fill="{theme["text"]}" stroke="{theme["surface"]}" stroke-width="2">',
            animate("cx", fmt(xs), key_times), animate("cy", fmt(ys), key_times), '</circle>']


def build(theme):
    light_step, mid_step, dark_step = theme["ramp"]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" width="{WIDTH}" height="{HEIGHT}" '
           f'font-family="{FONT}" font-size="14" role="img" '
           f'aria-label="A fixed small scale gets stuck in a local minimum; a decreasing scale reaches the global minimum.">']

    # ---------------- left: fixed scale ----------------
    P = Panel(*PANELS["fixed"])
    out.append(f'<text x="{P.x0}" y="30" font-size="17" font-weight="600" fill="{theme["text"]}">Fixed scale</text>')
    out.append(f'<text x="{P.x0}" y="52" fill="{theme["muted"]}">&#963; = {SIGMA_END} from the first iteration</text>')
    out.append(f'<text transform="translate(16,{(PLOT_TOP + PLOT_BOTTOM) / 2}) rotate(-90)" text-anchor="middle" '
               f'fill="{theme["muted"]}">violated equations (smoothed)</text>')
    out += axes(P, theme, y_labels=True)
    out.append(f'<path d="{P.curve(SIGMA_END)}" fill="none" stroke="{dark_step}" stroke-width="2" '
               f'stroke-linejoin="round" stroke-linecap="round"/>')

    s_stuck = descend(S0, SIGMA_END)
    path_s = S0 + (s_stuck - S0) * ease(np.linspace(0, 1, 24))
    pts = [P.point(s, SIGMA_END) for s in path_s]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    key_times = [0] + list(np.linspace(T_START, T_DESCENT + 0.12, len(xs))) + [1]
    out += start_marker(xs[0], ys[0], theme, -9, -10, "end")
    out += ball([xs[0]] + xs + [xs[-1]], [ys[0]] + ys + [ys[-1]], key_times, theme)
    out += verdict(P, False, "Stuck in a local minimum: 3 of 5 equations violated", theme, T_DESCENT + 0.12)

    # ---------------- right: graduated non-convexity ----------------
    P = Panel(*PANELS["gnc"])
    out.append(f'<text x="{P.x0}" y="30" font-size="17" font-weight="600" fill="{theme["text"]}">Graduated non-convexity</text>')
    out.append(f'<text x="{P.x0}" y="52" fill="{theme["muted"]}">&#963; decreases, the estimate follows the minimum</text>')
    out += axes(P, theme, y_labels=False)

    # the scale, as a dot travelling along a track
    track0, track1, track_y = P.x1 - 96, P.x1 - 34, 25.5
    out.append(f'<text x="{track0 - 9}" y="30" text-anchor="end" fill="{theme["muted"]}">&#963; = {SIGMA_START:g}</text>')
    out.append(f'<text x="{track1 + 9}" y="30" fill="{theme["muted"]}">{SIGMA_END}</text>')
    out.append(f'<line x1="{track0}" x2="{track1}" y1="{track_y}" y2="{track_y}" stroke="{theme["axis"]}" '
               f'stroke-width="2" stroke-linecap="round"/>')
    out.append(f'<circle cx="{track1}" cy="{track_y}" r="5" fill="{dark_step}">'
               + animate("cx", fmt([track0, track0, track1, track1]), [0, T_DESCENT, T_ANNEAL, 1]) + '</circle>')

    # intermediate scales, kept as lighter curves and named at their right end
    for sigma, color in zip(GHOST_SIGMAS, (light_step, mid_step)):
        out.append(f'<path d="{P.curve(sigma)}" fill="none" stroke="{color}" stroke-width="2" '
                   f'stroke-linejoin="round" stroke-linecap="round"/>')
        out.append(f'<text x="{P.x1 + 8}" y="{float(P.y(objective(X_MAX, sigma)[0])) + 4.5:.1f}" '
                   f'fill="{theme["text"]}">&#963; = {sigma:g}</text>')
    out.append(f'<text x="{P.x1 + 8}" y="{float(P.y(objective(X_MAX, SIGMA_END)[0])) + 4.5:.1f}" '
               f'fill="{theme["text"]}" opacity="1">&#963; = {SIGMA_END}{fade_in(T_ANNEAL - 0.04)}</text>')

    # the annealed curve and the estimate that follows its minimum
    sigmas = np.geomspace(SIGMA_START, SIGMA_END, 40)
    curves = [P.curve(s) for s in sigmas]
    curve_times = [0] + list(np.linspace(T_DESCENT, T_ANNEAL, len(curves))) + [1]
    out.append(f'<path d="{curves[-1]}" fill="none" stroke="{dark_step}" stroke-width="2.5" '
               f'stroke-linejoin="round" stroke-linecap="round">'
               + animate("d", ";".join([curves[0]] + curves + [curves[-1]]), curve_times) + '</path>')

    s_first = descend(S0, SIGMA_START)
    descent_s = S0 + (s_first - S0) * ease(np.linspace(0, 1, 16))
    pts = [P.point(s, SIGMA_START) for s in descent_s]
    times = list(np.linspace(T_START, T_DESCENT, len(pts)))
    s = s_first
    trail = [(float(P.x(S0)), float(P.y(objective(S0, SIGMA_START)[0])))]
    for sigma, t in zip(sigmas[1:], np.linspace(T_DESCENT, T_ANNEAL, len(sigmas))[1:]):
        s = descend(s, sigma, steps=4000)       # warm start from the previous scale
        pts.append(P.point(s, sigma))
        times.append(t)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    trail += pts[15:]
    out.append('<path d="M' + " L".join(f"{a:.1f},{b:.1f}" for a, b in trail)
               + f'" fill="none" stroke="{theme["muted"]}" stroke-width="1.5" stroke-dasharray="1 5" stroke-linecap="round"/>')
    out += start_marker(pts[0][0], pts[0][1], theme, 5, 18, "start")
    out += ball([xs[0]] + xs + [xs[-1]], [ys[0]] + ys + [ys[-1]], [0] + times + [1], theme)
    out += verdict(P, True, "Global minimum: only the concealed equations violated", theme, T_ANNEAL)

    out.append('</svg>')
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    for name, theme in THEMES.items():
        (here / f"gnc-{name}.svg").write_text(build(theme))
        print(f"wrote docs/gnc-{name}.svg")
