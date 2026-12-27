"""Method figure, v10. Full width 516 pt. Layout of v7; the other versions are kept.

Upper row: every slot, left to right in the order of Algorithm 1 -- response model (1, Sec. IV-A), meter correction and
storage plan (standard, Sec. IV-D), least feasible surcharge (2, Sec. IV-B), community.
Lower row: training (3, Sec. IV-C) -- pretraining in operation without surcharges, adaptation at the states reached.
Blue numbered panels = the three contributions of the introduction, in that order; grey = standard.
Row 3: state + hypothetical price -> member -> answer, twice; staircases are prices (dashed: hypothetical, solid: charged), bars are
consumption, blue marks what a charged surcharge changed. Checked on recorded summer days: when a surcharge ends, homes are warmer and
their batteries emptier than on the same day without surcharges.
Double lines: the two properties of the model carry the two guarantees of block 2 (GS -> Proposition 1; GS and LAD -> Lemma 2);
they run through the gap between the two grey cards. The storage program uses the corrected prediction (closed_loop.py, planner.py).
Lanes: the meter reading runs above panel 2, the storage command b_0 below it, so no two lines cross.
"""
from fig3lib import (BLUE, BLUE_BG, DARK, GREY, INK, LINE, LW_CMD, RX, S_LAB, S_MIN, T, arrow, block, check, icon, page, tw)

W, H = 516, 252
D = dict(col=GREY, lw=0.9, dashed="0.1 2")
CMD = dict(col=BLUE, lw=LW_CMD)
UPD = dict(col=DARK, lw=0.8, dashed="3 2")
S_P = 8.5
b = []

TOP, BOT = 15, 173.5                                  # upper row
T2, B2 = 190.6, 251                                   # lower row
A, B, C, E = (4, 153), (167, 267), (286.5, 443.5), (454.5, 512)   # x-ranges of the upper panels
C_TOP, C_BOT = 45, 152.6
Y_GS, Y_LAD = 93.4, 103.6                           # common baselines of the two properties in blocks 1 and 2
Y_METER, Y_B0 = 40, 161
EC = (E[0] + E[1]) / 2


def card(x0, x1, y0, y1, new=False):
    col, lw = (BLUE, 1.15) if new else (LINE, 0.8)
    return f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" rx="{RX}" fill="#fff" stroke="{col}" stroke-width="{lw}"/>'


def lab(x, y, s, col=INK, anchor="middle", size=S_MIN, weight=400, italic=False):
    return T(x, y, s, size, col, anchor, weight, italic)


def path(d, col=BLUE, lw=0.9, fill="none", dash=""):
    ex = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<path d="{d}" fill="{fill}" stroke="{col}" stroke-width="{lw}" stroke-linejoin="round"{ex}/>'


def rect(x, y, w, h, fill=BLUE, col="none", lw=0.5, dash=""):
    ex = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<rect x="{x:.2f}" y="{y:.2f}" width="{w}" height="{h:.2f}" fill="{fill}" stroke="{col}" stroke-width="{lw}"{ex}/>'


def dot(x, y, col=GREY, r=1.5):
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{col}"/>'


def small(x0, y0, x1, y1, col=BLUE, lw=0.9):
    """Short arrow with a small head (inside pictograms)."""
    n = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
    ux, uy = (x1 - x0) / n, (y1 - y0) / n
    bx, by = x1 - 3.4 * ux, y1 - 3.4 * uy
    return (path(f"M{x0:.2f},{y0:.2f} L{bx + .3 * ux:.2f},{by + .3 * uy:.2f}", col, lw) +
            f'<path d="M{x1:.2f},{y1:.2f} L{bx - 1.5 * uy:.2f},{by + 1.5 * ux:.2f} L{bx + 1.5 * uy:.2f},{by - 1.5 * ux:.2f} Z" fill="{col}"/>')


def sec(panel, y, s):
    return lab(panel[1] - 5, y, s, GREY, "end")


def implies(x0, x1, y):
    """Guarantee: double line with a filled head."""
    return (path(f"M{x0:.2f},{y - 1.15:.2f} H{x1 - 5:.2f} M{x0:.2f},{y + 1.15:.2f} H{x1 - 5:.2f}", BLUE, 0.75) +
            f'<path d="M{x1:.2f},{y:.2f} l-6,-3 v6 Z" fill="{BLUE}"/>')


# ---------------------------------------------------------------- row headings and legend
b.append(lab(4, 10, "Every slot $t$", DARK, "start", S_LAB, 700))
b.append(lab(4, 184.4, "Training only", DARK, "start", S_LAB, 700))
names = ("data", "command", "guarantee", "training", "new", "standard")
x = 512 - sum(tw(n, S_MIN) for n in names) - 4 * 19 - 2 * 14 - 5 * 12
for st, name in ((D, "data"), (CMD, "command"), (None, "guarantee"), (UPD, "training")):
    b.append(arrow([(x, 8), (x + 15, 8)], **st) if st else implies(x, x + 15, 8)); b.append(lab(x + 19, 10.6, name, INK, "start")); x += 19 + tw(name, S_MIN) + 12
for fill, col, name in ((BLUE_BG, BLUE, "new"), ("#eef0f3", LINE, "standard")):
    b.append(f'<rect x="{x}" y="4" width="11" height="8" rx="2" fill="{fill}" stroke="{col}" stroke-width="0.8"/>')
    b.append(lab(x + 14, 10.6, name, INK, "start")); x += 14 + tw(name, S_MIN) + 12

# ---------------------------------------------------------------- panels
b.append(block(A[0], TOP, A[1] - A[0], BOT - TOP, "Structured response model", BLUE, num=1, size=S_P)); b.append(sec(A, 26.5, "IV-A"))
b.append(block(B[0], TOP, B[1] - B[0], BOT - TOP, "Feedback, storage", DARK, size=S_P)); b.append(sec(B, 26.5, "IV-D"))
b.append(block(C[0], C_TOP, C[1] - C[0], C_BOT - C_TOP, "Least feasible surcharge", BLUE, num=2, size=S_P)); b.append(sec(C, C_TOP + 11.5, "IV-B"))
b.append(block(E[0], TOP, E[1] - E[0], BOT - TOP, "", DARK, size=S_P)); b.append(lab(EC, 26.5, "Community", DARK, size=S_P, weight=700))
b.append(block(4, T2, 508, B2 - T2, "Learning from", BLUE, num=3, size=S_P))
b.append(lab(23, T2 + 21.5, "hypothetical", BLUE, "start", S_P, 700)); b.append(lab(23, T2 + 31.5, "prices", BLUE, "start", S_P, 700))
b.append(lab(23, T2 + 44, "IV-C", GREY, "start"))

# ================================================================ 1 response model
IN = (8, 46); INC = 27; IN_B = 83.5
b.append(card(*IN, 32, IN_B))
b.append(lab(INC, 43, "$z^i_t$", size=S_LAB)); b.append(lab(INC, 52, "descriptor", GREY))
b.append(path("M12.5,58 H41.5", LINE, 0.6))
b.append(lab(INC, 69, "$\\bm{\\psi}_t$", size=S_LAB)); b.append(lab(INC, 78, "context", GREY))
HX = (8, 149, 156.2, 169.5)
b.append(card(*HX)); b.append(lab(78.5, 164.4, "encoder $h_\\xi$"))
b.append(arrow([(INC, IN_B), (INC, HX[2] - 0.5)], **D))
R = (50.5, 149, 32, 143.8); RL = R[0] + 5; RC = (R[0] + R[1]) / 2
b.append(card(*R, new=True))
b.append(lab(RL, 42, "Response structure $\\bm{R}$", BLUE, "start", S_LAB, 700))
b.append(arrow([(RC, HX[2]), (RC, R[3] + 0.5)], **D)); b.append(lab(RC - 4, 152.2, "$\\bm{\\theta}^i_t$", INK, "end"))
# GS picture: the surcharge of one slot is raised; consumption falls there and rises in the other slots
base, x0, p = 83.6, RL + 4, 17.2
b.append(path(f"M{RL},{base} H{R[1] - 5}", GREY, 0.6))
bars = [13, 15, 22, 15, 12]; add = [1.6, 3.5, 0, 3.5, 1.6]; left = 7          # LAD: falls by 15, rises by 10.2 in total
for k in range(5):
    xk = x0 + k * p
    if k == 2:
        b.append(rect(xk, base - bars[k], 6.5, bars[k] - left, "#fff", BLUE, 0.6, "1.2 0.9")); b.append(rect(xk, base - left, 6.5, left))
        b.append(small(xk + 3.25, base - bars[k] + 2, xk + 3.25, base - left - 1))
    else:
        b.append(rect(xk, base - bars[k], 6.5, bars[k])); b.append(rect(xk, base - bars[k] - add[k], 6.5, add[k], BLUE_BG, BLUE, 0.6))
        b.append(small(xk + 3.25, base - bars[k] - add[k] - 0.8, xk + 3.25, base - bars[k] - add[k] - 8))
b.append(small(x0 + 2 * p + 3.25, 54.6, x0 + 2 * p + 3.25, 46.1, DARK, 0.9)); b.append(lab(x0 + 2 * p + 7.5, 53, "surcharge $u_k$", DARK, "start")); b.append(lab(RL, 53, "power", GREY, "start"))
b.append(lab(RL, Y_GS, "GS: other slots never fall", BLUE, "start", weight=700)); b.append(lab(RL, Y_LAD, "LAD: total never rises", BLUE, "start", weight=700))
b.append(lab(RL, 113, "both hold for every $\\bm{\\theta}$", GREY, "start"))
b.append(path(f"M{RL},117 H{R[1] - 5}", LINE, 0.6))
# elements of R
PW, PH, KY = 13, 9.8, 9.8 / 12                       # width and height of the sketches; KY scales their heights
cells = [(RL, 129.4, "curtail"), (RL + 46, 129.4, "defer"), (RL, 141.2, "pools"), (RL + 46, 141.2, "corridor")]      # t: base line
for px, t, word in cells:
    b.append(path(f"M{px},{t - PH:.2f} V{t} H{px + PW}", GREY, 0.6)); b.append(lab(px + PW + 3.5, t - 2.4, word, INK, "start"))
px, t = cells[0][:2]; hi, lo = t - 9 * KY, t - 3 * KY
b.append(path(f"M{px + 1.5},{hi:.2f} H{px + 4} C{px + 6.5},{hi:.2f} {px + 7},{lo:.2f} {px + 9.5},{lo:.2f} H{px + 13}"))
px, t = cells[1][:2]
for k, (h, a) in enumerate([(5, 0), (7, 0), (6, 4)]):
    b.append(rect(px + 1.5 + 4.2 * k, t - h * KY, 3, h * KY))
    if a: b.append(rect(px + 1.5 + 4.2 * k, t - (h + a) * KY, 3, a * KY, BLUE_BG, BLUE))
b.append(rect(px + 1.5, t - 9 * KY, 3, 4 * KY, "none", BLUE, 0.5, "1 0.8"))
px, t = cells[2][:2]
for k, (cap, h) in enumerate([(9, 9), (11, 7), (8, 8)]):
    b.append(rect(px + 1.5 + 4.2 * k, t - h * KY, 3, h * KY)); b.append(path(f"M{px + 1 + 4.2 * k},{t - .4 - cap * KY:.2f} h4", DARK, 0.7))
px, t = cells[3][:2]; q = lambda dx, dy: f"{px + dx},{t - dy * KY:.2f}"
b.append(path(f"M{q(1, 0)} C{q(4, 7)} {q(7, 11)} {q(13, 11.5)} C{q(9, 5)} {q(6, 1)} {q(1, 0)} Z", BLUE, 0.5, BLUE_BG))
b.append(path(f"M{q(1, 0)} C{q(5, 4)} {q(8, 7)} {q(13, 11.5)}", BLUE, 0.8))

# ================================================================ correction and storage plan (standard)
G = (171, 263); GL = G[0] + 5
b.append(card(*G, 32, 84)); b.append(card(*G, 107.8, 169.5))
b.append(lab(GL, 42, "Corrected prediction", INK, "start", S_LAB, 700))
b.append(lab(GL, 55.6, "$\\tilde{P}_{t,k}=\\hat{P}^{\\cal{N}}_{t,k}+\\gamma^{k+1}o_t$", INK, "start"))
b.append(lab(GL, 68.8, "$o_t$: residual of the last", GREY, "start")); b.append(lab(GL, 78, "meter reading", GREY, "start"))
b.append(lab(GL, 118, "Storage plan $\\bm{b}$", INK, "start", S_LAB, 700))
b.append(lab(GL, 129.6, "linear program with $\\tilde{\\bm{P}}_t(\\bm{u})$", GREY, "start")); b.append(lab(GL, 140, "at $\\bm{u}=\\bm{0}$, then at $\\bm{u}^\\star$", GREY, "start"))
b.append(lab(GL, 156.6, "inputs: caps $\\bar{\\bm{P}}$, energy $E_t$", INK, "start"))
b.append(arrow([(R[1], 60.5), (G[0] - 0.5, 60.5)], **D)); b.append(lab(159.85, 54.4, "$\\hat{\\bm{P}}^{\\cal{N}}_t$"))

# ================================================================ 2 least feasible surcharge
K = (290.5, 439.5, 61, 148.6); b.append(card(*K, new=True)); KL = K[0] + 5
b.append(lab(KL, 70.8, "least $\\bm{u}$ with $\\tilde{\\bm{P}}_t(\\bm{u})+\\bm{b}\\le\\bar{\\bm{P}}$", INK, "start"))
b.append(lab(KL, 80.8, "reached from zero by sweeps and jumps", GREY, "start"))
b.append(lab(KL, Y_GS, "GS: a least $\\bm{u}^\\star$ exists", BLUE, "start", weight=700))
b.append(lab(KL, Y_LAD, "GS + LAD: verified jumps never pass $\\bm{u}^\\star$", BLUE, "start", weight=700))
ox, oy, dx, hU = 310.5, 143, 11.4, 27
b.append(small(ox, oy, ox + 105, oy, GREY, 0.7)); b.append(small(ox, oy, ox, oy - 33.5, GREY, 0.7))
b.append(lab(ox - 3, oy - 11, "$u_k$", INK, "end")); b.append(lab(ox + 103, oy - 3.4, "sweeps", GREY, "end"))
b.append(path(f"M{ox},{oy - hU} H{ox + 101}", BLUE, 0.7, dash="2 1.4")); b.append(lab(ox + 104, oy - hU + 2.5, "$u^\\star_k$", BLUE, "start"))
v = [hU * (1 - 0.68 ** n) for n in range(7)]
b.append(path(f"M{ox},{oy}" + "".join(f" H{ox + n * dx:.2f} V{oy - v[n]:.2f}" for n in range(1, 7)) + f" H{ox + 7 * dx:.2f}", INK, 0.7))
b.append(small(ox + 2 * dx, oy - v[2], ox + 3.1 * dx, oy - hU + 1.6, BLUE, 1.1)); b.append(dot(ox + 3.2 * dx, oy - hU, BLUE, 1.9))
b.append(lab(ox + 3.2, oy - hU + 8.6, "jump", BLUE, "start"))

# ================================================================ community (environment)
b.append(card(457.5, 509, 32, 139.6))
b.append(icon("meter", 468, 40, 9, GREY)); b.append(lab(476.5, 42.8, "$P^{\\cal{N}}_t$", INK, "start"))
b.append(path("M462.5,50 H504", LINE, 0.6))
for n, (ix, iy) in zip(("house", "ev", "office", "factory", "server"), ((EC - 14.2, 65), (EC, 65), (EC + 14.2, 65), (EC - 7.4, 81.2), (EC + 7.4, 81.2))): b.append(icon(n, ix, iy, 10, GREY))
b.append(lab(EC, 103.6, "members with", INK)); b.append(lab(EC, 113.8, "their own", INK)); b.append(lab(EC, 124, "controllers", INK))
b.append(card(457.5, 498.5, 152.5, 169.5)); b.append(icon("batt", 465.8, Y_B0, 9.4, GREY)); b.append(lab(472.6, Y_B0 + 2.5, "storage", INK, "start"))

# ---------------------------------------------------------------- flows of the upper row
b.append(arrow([(457.5, Y_METER), (G[1] + 0.5, Y_METER)], **D)); b.append(lab(364, Y_METER - 3.6, "meter reading after slot $t$", GREY))
b.append(arrow([(G[1], 68.2), (K[0] - 0.5, 68.2)], **D)); b.append(lab(276.8, 63.4, "$\\tilde{\\bm{P}}_t(\\bm{u})$"))
b.append(arrow([(G[1], 123.4), (K[0] - 0.5, 123.4)], **D)); b.append(lab(276.8, 119.8, "$\\bm{b}$"))
b.append(arrow([(K[0], 136.6), (G[1] + 0.5, 136.6)], **D)); b.append(lab(276.8, 133.2, "$\\bm{u}^\\star$"))
b.append(arrow([(K[1], 85.8), (457, 85.8)], **CMD)); b.append(lab(449, 79.9, "$\\bm{u}_t$", BLUE))
b.append(arrow([(G[1], Y_B0), (457, Y_B0)], **CMD)); b.append(lab(365, Y_B0 + 8.8, "storage power $b_0$", BLUE))

for y in (Y_GS, Y_LAD): b.append(implies(R[1] + 1.4, K[0] - 0.7, y - 2.6))

# ================================================================ 3 learning
P1, P2 = (86, 288), (306, 508); BT, BB = 194.3, 247.9
YL, YP, YT = 243.1, 224.9, 205.7                     # baselines of words and titles, axis of the pictures
b.append(card(*P1, BT, BB, new=True)); b.append(card(*P2, BT, BB, new=True))


def axes(x, w=29):
    return path(f"M{x},{YP - 9.5} V{YP + 8} H{x + w}", GREY, 0.8)


def surcharge(x):
    """Charged surcharge over a few slots (solid staircase)."""
    y = YP + 8
    d = f"M{x + 1.2},{y - .8} H{x + 7.1} V{y - 11.5} H{x + 13} V{y - 14.5} H{x + 18.9} V{y - .8} H{x + 24.8}"
    return axes(x, 26) + path(d + " Z", "none", 0, BLUE_BG) + path(d, BLUE, 1.2)


def state(xt, xb, temp, soc, col, marks):
    """Indoor temperature and battery charge; marks: small arrows = change caused by the surcharge."""
    y, tb = YP + 5, 12.2 * temp
    s = (f'<path d="M{xt - 1.7},{y - 2.1} V{y - 12.8} a1.7,1.7 0 0 1 3.4,0 V{y - 2.1} a3,3 0 1 1 -3.4,0 z" fill="#fff" stroke="{GREY}" stroke-width="0.8"/>'
         f'<circle cx="{xt}" cy="{y}" r="2" fill="{col}"/>' + rect(xt - .85, y - tb, 1.7, tb, col))
    h = 13 * soc
    s += (rect(xb - 1.7, YP - 9.3, 3.4, 1.9, GREY) + f'<rect x="{xb - 4.1}" y="{YP - 7.6}" width="8.2" height="15.6" rx="1.2" fill="#fff" stroke="{GREY}" stroke-width="0.8"/>'
          + rect(xb - 2.8, YP + 6.7 - h, 5.6, h, col))
    if marks:
        s += f'<path d="M{xt + 5},{YP - 6.9} l-1.7,3 h3.4 z M{xt + 4.55},{YP - 4.1} h0.9 v3.6 h-0.9 z" fill="{col}"/>'
        s += f'<path d="M{xb + 6.8},{YP + 4.9} l-1.7,-3 h3.4 z M{xb + 6.35},{YP + 2.1} h0.9 v-3.6 h-0.9 z" fill="{col}"/>'
    return s


def price(x):
    y = YP + 8
    return (axes(x, 27) + path(f"M{x + 1.1},{y - 4.5} H{x + 6} V{y - 12.5} H{x + 15.8} V{y - 6.5} H{x + 25.6}", INK, 0.95, dash="2.2 1.2")
            + T(x + 22.9, YP - 1.6, "?", 9.5, INK, "middle", 700))


def answer(x, heights, col):
    return axes(x, 26.6) + "".join(rect(x + 1.8 + 4.9 * n, YP + 8 - h, 3.5, h, col) for n, h in enumerate(heights))


def go(x0, x1):
    return small(x0, YP, x1, YP, GREY, 0.9)


plus = lambda x: path(f"M{x - 2.6},{YP} H{x + 2.6} M{x},{YP - 2.6} V{YP + 2.6}", INK, 0.9)
words = []
def word(x, s, **kw): words.append((x, s, kw)); b.append(lab(x, YL, s, kw.get("col", INK), weight=kw.get("weight", 400)))


def chain(X, title, sub, blue, heights):
    """The same five pictures at the same places in both cards; blue = what a charged surcharge changes."""
    c1, c2, c3, c4, c5 = (X + d for d in (26, 62, 105, 152.5, 182.8))
    b.append(lab(X + 6.2, YT, title, BLUE, "start", S_LAB, 700))
    b.append(lab(X + 6.2 + tw(title, S_LAB) + 15, YT, sub, BLUE if blue else INK, "start", weight=700 if blue else 400))
    if blue: b.append(surcharge(c1 - 13))
    else: b.append(axes(c1 - 13, 26) + path(f"M{c1 - 11.8},{YP + 7.1} H{c1 + 11.8}", GREY, 1.4) + lab(c1, YP + 4.2, "0", GREY))
    b.append(go(c1 + 14.6, c2 - 12.4))
    b.append(state(c2 - 7.6, c2 + 4.8, *((0.92, 0.28, BLUE, True) if blue else (0.45, 0.75, GREY, False))))
    b.append(plus((c2 + c3) / 2 - 0.2)); b.append(price(c3 - 13.5)); b.append(go(c3 + 15.6, c4 - 9)); b.append(icon("house", c4, YP + .4, 13.4, GREY))
    b.append(go(c4 + 8.8, c5 - 14.6)); b.append(answer(c5 - 13.2, heights, BLUE if blue else GREY))
    word(c1, "surcharge" if blue else "no surcharge"); word(c2, "state", **(dict(col=BLUE, weight=700) if blue else {}))
    word(c3, "hypothetical price"); word(c4, "member"); word(c5, "answer")


chain(P1[0], "Pretraining", "operation without surcharges", False, (8.5, 4.5, 4, 9.5, 7.5))        # ordinary state
chain(P2[0], "Adaptation", "surcharge-induced states", True, (13, 7, 6, 16.5, 14))       # same hypothetical price, another answer
for (x0, s0, _), (x1, s1, _) in zip(words, words[1:]):
    if x1 > x0 and not x0 < 297 < x1: print(f"gap {s0} | {s1}: {x1 - x0 - (tw(s0, S_MIN) + tw(s1, S_MIN)) / 2:.1f} pt")
YA = (BT + BB) / 2
b.append(arrow([(P1[1], YA), (P2[0] - 0.5, YA)], **UPD))
b.append(arrow([(106, BT), (106, HX[3] + 0.5)], **UPD))
b.append(arrow([(326, BT), (326, 184.7), (132, 184.7), (132, HX[3] + 0.5)], **UPD)); b.append(lab(229, 180.8, "parameters $\\xi$", DARK))
X_Q = (498.5 + E[1]) / 2                            # members' answers: beside the storage card, both directions
b.append(arrow([(X_Q, 156), (X_Q, 140.1)], **UPD)); b.append(arrow([(X_Q, 158), (X_Q, T2 - 0.5)], **UPD))
b.append(lab(X_Q - 5, 184.4, "queries, answers", DARK, "end"))

body = "\n".join(b)
page("fig3_method", W, H, body)
print(check("fig3_method", W, H, body) or "self-check passed")
