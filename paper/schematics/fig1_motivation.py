"""Fig. 1 (motivation), three panels, single column 252 pt, no mathematical symbols.

(a) Time domain: a surcharge only on the slots that exceed the cap when no surcharge is posted moves load into the
    neighboring slots of the grid event, which then exceed the lowered cap. Cap = one continuous stepped dashed line.
(b) Plane of the surcharges of two slots, unstructured model: the model predicts that a surcharge in slot 1 LOWERS
    consumption in slot 2 (a cross effect of the wrong sign, i.e. GS violated), so the slot-2 boundary decreases in the
    slot-1 surcharge. Two cap-meeting points A, B; their slot-wise minimum falls outside the region: no least element.
(c) Same plane under GS: slot 1 needs its surcharge above an increasing function of the slot-2 surcharge and vice versa,
    so the region is a wedge bounded by two increasing curves, closed under the slot-wise minimum; their intersection is
    the least feasible surcharge, reached from zero by raising one slot at a time (raise-only iteration).
Illustrative numbers. Previous versions: fig1_motivation_before_*.py.
"""
from fig3lib import (BLUE, BLUE_BG, DARK, GREY, INK, LINE, LW_AX, ORANGE, ORANGE_BG, RED, RED_BG, S_HEAD, S_MIN,
                     T, arrow, block, check, page, qarrow, tw, xdot)

W, H = 252, 201
LW_PWR = 1.7
b = []


def banner(x, y, text, good, col=BLUE, size=S_MIN + 0.5):
    cy = y
    if good:
        mark = (f'<circle cx="{x + 5}" cy="{cy}" r="4.2" fill="{col}"/>'
                f'<path d="M{x + 3},{cy} l1.5,1.6 l2.8,-3.2" fill="none" stroke="#fff" stroke-width="1.1" '
                f'stroke-linecap="round" stroke-linejoin="round"/>')
    else:
        mark = xdot(x + 5, cy, 4.2)
    return mark + T(x + 12.5, cy + 2.9, text, size, INK if good else RED, "start", 700)


def excess(x, y, w, h):
    return (f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{RED_BG}" stroke="{RED}" '
            f'stroke-width="0.7"/>')


# ============================================================================ (a) time domain
A0, A1 = 2, 99
b.append(block(2, A0, 248, A1 - A0, "(a) Surcharging only the exceeded slots", DARK, size=S_HEAD))
NS, SW, PX0 = 16, 12.5, 38                       # slots, slot width, plot left
EV0, EV1 = 5, 11                                 # grid event (slots)
NOM, EVC = 58, 44                                # cap outside and during the event (illustrative units)
BASE = [27, 28, 30, 33, 36, 40, 43, 50, 54, 50, 43, 38, 34, 31, 29, 28]   # import without surcharge
LOAD = [27, 28, 30, 33, 36, 40, 55, 40, 41, 40, 55, 38, 34, 31, 29, 28]   # import with surcharge on slots 7-9
SUR = {7: 1.0, 8: 1.25, 9: 1.0}
X = lambda k: PX0 + SW * (k + 0.5)                # noqa: E731
XW0, XW1 = X(EV0) - SW / 2, X(EV1) + SW / 2
YAX = 80                                          # time axis
yv = lambda v: YAX - (v - 24) * 1.05              # noqa: E731
SB0, SB1 = 29, 38.5                               # surcharge band

# legend row under the title
LG = 24
lx = 30
for kind, lab in (("imp", "import"), ("zero", "without surcharge"), ("cap", "cap"), ("exc", "excess")):
    if kind == "imp":
        b.append(f'<path d="M{lx},{LG - 2.5} h11" stroke="{DARK}" stroke-width="{LW_PWR}"/>')
    elif kind == "zero":
        b.append(f'<path d="M{lx},{LG - 2.5} h11" stroke="{GREY}" stroke-width="1.0"/>')
    elif kind == "cap":
        b.append(f'<path d="M{lx},{LG - 2.5} h11" stroke="{DARK}" stroke-width="0.9" stroke-dasharray="3 2"/>')
    else:
        b.append(excess(lx + 2, LG - 6.5, 8, 7))
    b.append(T(lx + 14, LG, lab, S_MIN, INK))
    lx += 14 + tw(lab, S_MIN) + 8

# event window across band and plot
b.append(f'<rect x="{XW0:.2f}" y="{SB0 - 1}" width="{XW1 - XW0:.2f}" height="{YAX - SB0 + 1:.2f}" fill="{ORANGE_BG}"/>')
b.append(T((XW0 + XW1) / 2, YAX - 3, "grid event", S_MIN, GREY, "middle", italic=True))
# surcharge band: its own baseline and label
b.append(T(XW0 - 3, SB1 - 1.5, "surcharge", S_MIN, BLUE, "end"))
b.append(f'<path d="M{X(7) - 6:.2f},{SB1} H{X(9) + 6:.2f}" stroke="{GREY}" stroke-width="0.6"/>')
for xe in (XW0, XW1):            # event limits, also visible in grey print
    b.append(f'<path d="M{xe:.2f},{SB0 - 1} V{YAX}" stroke="{GREY}" stroke-width="0.5" stroke-dasharray="1.4 1.4"/>')
for k, v in SUR.items():
    b.append(f'<rect x="{X(k) - 4:.2f}" y="{SB1 - 7.6 * v:.2f}" width="8" height="{7.6 * v:.2f}" fill="{BLUE}"/>')
b.append(T(PX0 - 3, yv(40) + 2.5, "import", S_MIN, INK, "end"))
# excess above the cap
for k, v in enumerate(LOAD):
    c = EVC if EV0 <= k <= EV1 else NOM
    if v > c:
        b.append(excess(X(k) - SW / 2, yv(v), SW, yv(c) - yv(v)))
# cap: one continuous stepped line, dropping at the event
x_0, x_1 = X(0) - SW / 2, X(NS - 1) + SW / 2
b.append(f'<path d="M{x_0:.2f},{yv(NOM):.2f} H{XW0:.2f} V{yv(EVC):.2f} H{XW1:.2f} V{yv(NOM):.2f} H{x_1:.2f}" '
         f'fill="none" stroke="{DARK}" stroke-width="0.9" stroke-dasharray="3 2"/>')


def step(L):
    return " ".join(f"{'M' if k == 0 else 'L'}{X(k) - SW / 2:.2f},{yv(v):.2f} L{X(k) + SW / 2:.2f},{yv(v):.2f}"
                    for k, v in enumerate(L))


b.append(f'<path d="{step(BASE)}" fill="none" stroke="{GREY}" stroke-width="1.0"/>')
b.append(f'<path d="{step(LOAD)}" fill="none" stroke="{DARK}" stroke-width="{LW_PWR}"/>')
b.append(arrow([(x_0, YAX), (x_1 + 7, YAX)], LINE, LW_AX))
b.append(T(x_1 + 7, YAX + 8, "time", S_MIN, GREY, "end"))
# shifts: dot where load leaves (surcharged slot), arrow where it lands (neighbour inside the event)
for k0, k1 in ((7, 6), (9, 10)):
    p0 = (X(k0), yv(BASE[k0]) - 1.5)
    p1 = (X(k1), yv(LOAD[k1]) - 2.0)
    top = min(p0[1], p1[1]) - 4
    cc = ((p0[0] + p1[0]) / 2, 2 * top - (p0[1] + p1[1]) / 2)
    b.append(f'<circle cx="{p0[0]:.2f}" cy="{p0[1]:.2f}" r="1.9" fill="{RED}"/>')
    b.append(qarrow(p0, cc, p1, RED, 1.3))
b.append(banner(8, 93, "Load moves to neighboring slots, which now exceed the cap", False))

# ============================================================================ (b), (c) plane of two surcharges
P0, P1 = 103, 199


def plane(x0, title, col):
    """Panel with axes; returns the mapping from unit coordinates to the page."""
    out = [block(x0, P0, 122, P1 - P0, title, col, size=S_HEAD - 0.5)]
    ox, oy, pw, ph = x0 + 16, P1 - 25, 98, 54
    out.append(arrow([(ox, oy), (ox + pw + 4, oy)], LINE, LW_AX))
    out.append(arrow([(ox, oy), (ox, oy - ph - 4)], LINE, LW_AX))
    out.append(T(ox + pw + 3, oy + 8, "surcharge in slot 1", S_MIN, GREY, "end"))
    out.append(f'<g transform="rotate(-90 {ox - 4} {oy - ph + 1})">'
               + T(ox - 4, oy - ph + 1, "surcharge in slot 2", S_MIN, GREY, "end") + '</g>')
    return out, (lambda u: (ox + pw * u[0], oy - ph * u[1]))


def poly(pts, fill):
    return '<path d="M' + " L".join(f"{x:.2f},{y:.2f}" for x, y in pts) + f' Z" fill="{fill}" stroke="none"/>'


def curve(pts, col, lw=1.0):
    return ('<path d="M' + " L".join(f"{x:.2f},{y:.2f}" for x, y in pts)
            + f'" fill="none" stroke="{col}" stroke-width="{lw}"/>')


def pt(p, lab, dx, dy, col=INK, anchor="start"):
    return (f'<circle cx="{p[0]:.2f}" cy="{p[1]:.2f}" r="1.9" fill="#fff" stroke="{col}" stroke-width="1"/>'
            + T(p[0] + dx, p[1] + dy, lab, S_MIN, col, anchor, 700))


def minlines(pa, pb, pm, col):
    return (f'<path d="M{pa[0]:.2f},{pa[1]:.2f} H{pm[0]:.2f}" fill="none" stroke="{col}" '
            f'stroke-width="0.7" stroke-dasharray="2 1.6"/>'
            f'<path d="M{pb[0]:.2f},{pb[1]:.2f} V{pm[1]:.2f}" fill="none" stroke="{col}" stroke-width="0.7" '
            f'stroke-dasharray="2 1.6"/>')


# (b) unstructured: the slot-2 boundary decreases in the slot-1 surcharge
out, M = plane(2, "(b) Unstructured model", DARK)
b += out
g = lambda x: 0.80 - 0.95 * x + 0.36 * x * x       # noqa: E731  slot-2 boundary (decreasing)
bd = [M((i / 40, g(i / 40))) for i in range(41)]
b.append(poly(bd + [M((1, 1)), M((0, 1))], "#fff"))
b.append(curve(bd, DARK))
b.append(T(*M((0.70, 0.80)), "cap met", S_MIN, BLUE, "middle", italic=True))
A, B = (0.85, 0.40), (0.15, 0.80)
Mn = (B[0], A[1])
b.append(minlines(M(A), M(B), M(Mn), RED))
b += [pt(M(A), "A", 3.5, -2.5), pt(M(B), "B", 3.5, -2.5)]
b.append(xdot(*M(Mn), 3.4))
b.append(T(M(Mn)[0] - 2, M(Mn)[1] + 11, "lower of A, B:", S_MIN, RED, "start"))
b.append(T(M(Mn)[0] - 2, M(Mn)[1] + 19.5, "cap exceeded", S_MIN, RED, "start"))
b.append(banner(8, P1 - 7, "No least surcharge", False))

# (c) built-in structure (GS): two increasing boundaries, wedge, least element at their intersection
out, M = plane(128, "(c) Built-in structure", BLUE)
b += out
f2 = lambda x: 0.22 + 0.35 * x                    # noqa: E731  slot 2 needs its surcharge >= f2(slot-1 surcharge)
f1 = lambda y: 0.25 + 0.30 * y                    # noqa: E731  slot 1 needs its surcharge >= f1(slot-2 surcharge)
lx_ = 0.0
for _ in range(60):
    lx_ = f1(f2(lx_))
L = (lx_, f2(lx_))
c2 = [M((x, f2(x))) for x in [L[0] + (1 - L[0]) * i / 20 for i in range(21)]]
c1 = [M((f1(y), y)) for y in [L[1] + (1 - L[1]) * i / 20 for i in range(21)]]
b.append(poly(c2 + [M((1, 1))] + c1[::-1], "#fff"))
b.append(curve(c2, DARK) + curve(c1, DARK))
b.append(T(*M((0.855, 0.84)), "cap met", S_MIN, BLUE, "middle", italic=True))
A, B = (0.95, 0.72), (0.66, 0.95)
Mn = (B[0], A[1])
b.append(minlines(M(A), M(B), M(Mn), BLUE))
b += [pt(M(A), "A", 3.5, 2.5), pt(M(B), "B", -3.5, 2.5, anchor="end")]
b.append(f'<circle cx="{M(Mn)[0]:.2f}" cy="{M(Mn)[1]:.2f}" r="1.9" fill="{BLUE}"/>')
b.append(T(M(Mn)[0] + 2, M(Mn)[1] + 9.5, "lower of A, B", S_MIN, BLUE, "middle"))
# raise-only iteration from zero (Proposition 2): each sweep lifts every violated slot, the other fixed, to the least
# value that meets its cap
p, path = (0.0, 0.0), [(0.0, 0.0)]
for _ in range(6):
    p = (f1(p[1]), f2(p[0])); path.append(p)
for q0, q1 in zip(path, path[1:3]):
    b.append(arrow([M(q0), M(q1)], BLUE, 1.0))
b.append(curve([M(q) for q in path[2:]], BLUE, 1.0))
b.append(f'<circle cx="{M(L)[0]:.2f}" cy="{M(L)[1]:.2f}" r="2.6" fill="{BLUE}"/>')
b.append(T(M(L)[0] + 5, M(L)[1] + 7, "least", S_MIN, BLUE, "start", 700))
b.append(T(*M((0.24, 0.06)), "raise-only sweeps", S_MIN, BLUE, "start"))
b.append(banner(134, P1 - 7, "Least surcharge exists", True))

body = "\n".join(b)
page("fig1_motivation", W, H, body)
print(check("fig1_motivation", W, H, body) or "self-check passed")
