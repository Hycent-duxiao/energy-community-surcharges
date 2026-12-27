"""Fig. 2 (Section III system model), single column 252 pt, top-down.
Full-width version kept as fig2_system_fullwidth_*.py; earlier single-column version as fig2_system_before_*.py.

Top: public tariffs and weather, DSO cap with notice. Middle: coordinator (u_t and its re-plan u_{t+1}, current slot
k = 0 in orange), CESS, PCC meter, and beside the coordinator the offline queries to the member EMSs (training only,
dashed blue double arrow). Below: the member boundary as a dashed frame around the five members (icon and name only;
controller types and private states are in the caption). u_t crosses into the frame, P^i_t, z^i_t cross out, each
labelled once. Bottom: electricity bus, PCC meter, grid."""
from fig3lib import (BLUE, DARK, GREY, INK, LINE, LW_AX, LW_BOX, LW_CMD, ORANGE, ORANGE_BG, PALE, RED, RX, RX_PANEL,
                     S_LAB, S_MIN, T, arrow, check, icon, page, tw)

W, H = 252, 230
E = dict(col=DARK, lw=1.7)
C = dict(col=BLUE, lw=LW_CMD)
O = dict(col=GREY, lw=0.9, dashed="0.1 2")
TM = dict(col=ORANGE, lw=0.9)
PR = dict(col=DARK, lw=0.8, dashed="3 2")          # training, as in the method figure
b = []


def card(x, y, w, h, col=LINE, lw=LW_BOX, dash="", fill="#fff"):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{RX}" fill="{fill}" stroke="{col}" '
            f'stroke-width="{lw}"{d}/>')


def line(x1, y1, x2, y2, col=GREY, lw=LW_AX, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<path d="M{x1:.2f},{y1:.2f} L{x2:.2f},{y2:.2f}" stroke="{col}" stroke-width="{lw}" fill="none"{d}/>'


def rect(x, y, w, h, fill):
    return f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}"/>'


def jdot(x, y, col=DARK, r=1.7):
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{col}"/>'


def cal(s):
    """Arrow glyph from the math font (the text font has no arrow)."""
    return s.replace('<tspan font-size="7.50"> →</tspan>',
                     '<tspan font-size="7.50" class="cal" xml:space="preserve"> → </tspan>')


# ------------------------------------------------------------------ top row: public inputs, DSO cap
OB = 42
b.append(card(2, 2, 90, OB - 2))
b.append(T(7, 13.5, "Tariffs, weather", S_LAB, INK, "start", 700))
b.append(T(7, 23.5, "(public)", S_MIN, GREY, "start", italic=True))
b += [icon("tag", 12, 33, 9, GREY), T(19, 36, "$\\mu^{\\rm{tou}}_t$, $\\mu^{\\rm{fi}}$", S_LAB),
      icon("sun", 66, 33, 9, GREY), icon("cloud", 79, 33, 10, GREY)]

DX0, DX1 = 96, 250
b.append(card(DX0, 2, DX1 - DX0, OB - 2))
b.append(T(DX0 + 5, 13.5, "DSO import cap $\\bar{P}^{\\rm{pcc}}_t$", S_LAB, INK, "start", 700))
AX0, AX1, AY = DX0 + 6, DX1 - 5, 38
YN, YE = 21.5, 30
XS, XE = DX0 + 78, DX0 + 120
XA = XS - 36
b.append(arrow([(AX0, AY), (AX1, AY)], col=GREY, lw=LW_AX))
b.append(T(AX1 - 4, AY - 2.5, "$t$", S_MIN, GREY, "middle"))
hump = [(XS + 4 + (XE - XS - 8) * k / 20, YE - 7 * (1 - ((k - 10) / 10) ** 2)) for k in range(21)]
b.append('<path d="M' + " L".join(f"{x:.2f},{y:.2f}" for x, y in hump) + ' Z" fill="url(#hatch-red)" stroke="none"/>')
b.append('<path d="M' + " L".join(f"{x:.2f},{y:.2f}" for x, y in hump)
         + f'" fill="none" stroke="{GREY}" stroke-width="0.7"/>')
b.append(f'<path d="M{AX0},{YN} H{XS} V{YE} H{XE} V{YN} H{AX1 - 8}" fill="none" stroke="{DARK}" stroke-width="1.15"/>')
b.append(T(XE + 3, YE + 0.5, "$\\lambda^{\\rm{v}}$", S_LAB, RED, "start"))
b.append(arrow([(XA, 34), (XS, 34)], both=True, **TM))
b.append(line(XA, 30.5, XA, AY - 0.4, ORANGE, 0.9))
b.append(T((XA + XS) / 2, 31.2, "notice", S_MIN, ORANGE, "middle", italic=True))

# ------------------------------------------------------------------ community
CX0, PY, PB = 22, 47, 206
BUS = 198
b.append(f'<rect x="{CX0}" y="{PY}" width="{250 - CX0}" height="{PB - PY}" rx="{RX_PANEL}" fill="{PALE}"/>')

# coordinator: posted trajectory and its re-plan one slot later; k = 0 is the current slot
KX0, KY0, KX1, KY1 = 28, 52, 170, 122
b.append(card(KX0, KY0, KX1 - KX0, KY1 - KY0, BLUE))
b.append(T(KX0 + 5, KY0 + 11.5, "Coordinator", S_LAB, BLUE, "start", 700))
b.append(rect(88, KY0 + 5, 7, 7, ORANGE) + T(98, KY0 + 11.5, "current slot ($k=0$)", S_MIN, INK))
CW, NK, HK, X0 = 7.5, 12, 8, 62
YB1, YB2 = 84, 104
b.append(rect(X0 + 3 * CW, YB1 - 15, 5 * CW, YB2 - YB1 + 15, ORANGE_BG))   # event (lowered caps known)
h1 = [3, 4, 7, 11, 13, 12, 8, 4]
h2 = [4, 7, 12, 13, 12, 8, 5, 2]
for yb, hs, sh in ((YB1, h1, 0), (YB2, h2, 1)):
    for k, hk in enumerate(hs):
        b.append(rect(X0 + (k + sh) * CW + 1.1, yb - hk, CW - 2.2, hk, ORANGE if k == 0 else BLUE))
    b.append(line(X0 + sh * CW, yb, X0 + (NK + sh) * CW, yb, GREY, LW_AX))
b.append(T(X0 - 4, YB1 - 1, "$\\bm{u}_t$", S_LAB, BLUE, "end"))
b.append(T(X0 - 4, YB2 - 1, "$\\bm{u}_{t+1}$", S_LAB, BLUE, "end"))
for k, lab in ((0, "$t$"), (HK, "$t+H$"), (NK, "$t+L$")):
    b.append(line(X0 + k * CW, YB2, X0 + k * CW, YB2 + 2.2, GREY, LW_AX))
    b.append(T(X0 + k * CW, YB2 + 10, lab, S_MIN, GREY, "middle"))

# inputs from the top row (dotted)
b.append(arrow([(60, OB), (60, KY0 - 0.5)], **O))
b.append(arrow([(133, OB), (133, KY0 - 0.5)], **O))

# offline probe beside the coordinator (training only), dashed double arrow
PX0, PY0, PX1, PY1 = 182, 52, 247.5, 122
b.append(card(PX0, PY0, PX1 - PX0, PY1 - PY0, DARK, 0.8, "3 2"))
b.append(arrow([(KX1 + 0.5, 87), (PX0 - 0.5, 87)], both=True, **PR))
tx = PX0 + 3.5
b.append(T(tx, PY0 + 11, "Training queries", S_MIN, DARK, "start", 700))
b.append(T(tx, PY0 + 20.5, "(not for pricing)", S_MIN, GREY, "start"))
b.append(T(tx, PY0 + 33, "answers of the", S_MIN, INK))
b.append(T(tx, PY0 + 42, "member EMSs:", S_MIN, INK))
b.append(cal(T(tx, PY0 + 53, "$\\bm{u} \\to \\bm{P}^i_t(\\bm{u})$", S_MIN, INK)))
b.append(T(tx, PY0 + 63.5, "never executed", S_MIN, INK))

# CESS under the coordinator, PCC meter at the left end of the bus
SX0, SY0, SX1, SY1 = 37.5, 140, 68.5, 166
SCX = (SX0 + SX1) / 2
b.append(card(SX0, SY0, SX1 - SX0, SY1 - SY0))
b += [icon("batt", SCX, SY0 + 8, 10, DARK), T(SCX, SY0 + 21, "storage", S_MIN, INK, "middle")]
b.append(arrow([(SCX, KY1), (SCX, SY0 - 0.5)], **C))
b.append(line(SCX, SY1, SCX, BUS, DARK, 1.7))
MX = 31
b += [rect(MX - 6, BUS - 6, 12, 12, PALE), icon("meter", MX, BUS, 12, DARK)]
b.append(arrow([(MX, BUS - 6), (MX, KY1 + 0.5)], **O))
b.append(T(MX + 2, 184, "PCC", S_MIN, INK, "start"))
GX = 11
b += [icon("pylon", GX, BUS - 7, 13, DARK), T(GX, 209, "Grid", S_MIN, INK, "middle")]
b.append(line(GX + 4, BUS, MX - 6, BUS, DARK, 1.7))

# member boundary: dashed frame around the members, label and lock on its top edge
FX0, FY0, FX1, FY1 = 72, 138, 248, 190
b.append(card(FX0, FY0, FX1 - FX0, FY1 - FY0, GREY, 0.9, "6 1.8 1.2 1.8", fill="none"))      # dash-dot: a border, not the training flow
lab = "member boundary"
lw_ = tw(lab, S_MIN) * 1.08
lx1 = 208.5
b.append(rect(lx1 - lw_ - 15, FY0 - 4, lw_ + 19.5, 8, PALE))
b.append(icon("lock", lx1 - lw_ - 7, FY0 - 0.5, 8, GREY))
b.append(T(lx1, FY0 + 2.6, lab, S_MIN, GREY, "end", 700))
b.append(T(FX0 + 5, FY0 + 11, "each: own controller, private state", S_MIN, GREY, "start", italic=True))
MEMBERS = [("house", ["Households"]), ("ev", ["Charging", "station"]), ("office", ["Office"]),
           ("factory", ["Industrial", "plant"]), ("server", ["Data", "center"])]
cxs = [94.5, 131, 162, 196, 230]
for (ic, names), cx in zip(MEMBERS, cxs):
    b.append(icon(ic, cx, 159, 12, DARK))
    for n, nm in enumerate(names):
        b.append(T(cx, 174.5 + 8.2 * n, nm, S_MIN, INK, "middle"))
    b.append(line(cx, 185 if len(names) > 1 else 177, cx, BUS, DARK, 1.7))

# flows across the boundary, each labelled once
b.append(arrow([(92, KY1), (92, FY0 - 0.5)], **C))
b.append(T(89, 132.5, "$\\bm{u}_t$", S_LAB, BLUE, "end"))
b.append(arrow([(112, FY0), (112, KY1 + 0.5)], **O))
b.append(T(115, 132.5, "$P^i_t, z^i_t$", S_LAB, INK, "start"))

# the queries go to the members' EMSs and back, training only
PC = (PX0 + PX1) / 2
b.append(arrow([(PC, PY1 + 0.5), (PC, 149)], both=True, **PR))

# electricity bus
b.append(line(MX + 6, BUS, cxs[-1], BUS, DARK, 1.7))
b += [jdot(x, BUS) for x in [SCX] + cxs[:-1]]

# ------------------------------------------------------------------ legend
ly = 224
items = [(E, "electricity"), (C, "command"), (O, "data"), (PR, "training")]
labw = sum(tw(l, S_MIN) for _, l in items)
gap = (W - 4 - labw - 13 * len(items)) / (len(items) - 1)
xs = 2
for st, l in items:
    b.append(arrow([(xs, ly), (xs + 11, ly)], **st))
    b.append(T(xs + 13, ly + 2.6, l, S_MIN))
    xs += 13 + tw(l, S_MIN) + gap

body = "\n".join(b)
page("fig2_system", W, H, body)
print(check("fig2_system", W, H, body) or "self-check passed")
