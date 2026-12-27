"""Learned trajectory-response interface (torch).

    descriptor z^i_t, tariff window  --class adapter-->  shared trunk  --heads-->
    structure parameters (r, a, tau, w, m, delta, kappa, omega, F, theta0, theta, beta)
    --> ctraj.structure.response(params, u)  = P̂^i(u)

Domain constraints are enforced by the heads (softplus / sigmoid), so every
parameter vector the network can emit gives a gross-substitutes response, and
the floor theorem applies to the learned interface and
to any sum of members.

Power-like parameters are expressed in units of a per-class scale (kW) so one
trunk serves members whose loads differ by two orders of magnitude.

Three encoders (``encoder=``), same heads and domains, so all give GS responses:

* ``mlp``  descriptor + tariff window -> class adapter -> shared MLP trunk -> all parameters.
* ``seq``  per-slot tokens of public exogenous inputs over the window (tariff, weather
  forecast, time of day; ``exogenous()``), plus the member's descriptor as context, through a
  small Transformer encoder; per-slot parameters come from each slot's token, the window-level
  ones (F, theta0, beta) from the pooled tokens.
* ``patch``  PatchTST-style variant of ``seq`` (``patch={len, stride}``): every per-slot window series (the
  ``exogenous()`` channels and, for a class with descriptor curves, each curve's energy and slope) is cut into
  overlapping patches; one shared Transformer runs over the patches of each channel on its own (channel-independent,
  a learned channel embedding tells the channels apart, the member context is added to every patch token); the
  patch outputs are mapped back to slots by a learned (L, patches) matrix (initialised to the patch-coverage
  average), averaged over the channels and passed through a residual MLP. Its per-slot output replaces the ``seq``
  tokens; the heads are unchanged.

Three response heads (``head=``):

* ``logit``  give-up + deferral chain + one logit reallocation (GS by construction).
* ``pools``  the logit is replaced by a mixture of ``pools`` behaviours ("experts"): each is an energy
  pool with per-slot power caps, its own slot preferences and price sensitivity; a softmax gate on the
  context shares the member's power scale among them. The gate never sees the surcharge and its
  weights are nonnegative, so the mixture stays GS. Needs ``seq``.
* ``free``   ablation: the same encoder, then an MLP from (slot token, whole surcharge vector) to the
  power change. No structure, so no GS and no floor guarantee. Needs ``seq``.
* ``pools_ev_anchored``  ``pools`` for every class except the EV station, whose plugged-in cars become one
  corridor pool anchored on the published curves: their energy, the cumulative
  corridor latest <= E(k) <= earliest and the station power limit are hard constraints taken from the
  descriptor, the zero-surcharge solution is the published plan, and the network learns only the per-slot
  price sensitivity, how far below the station limit each slot can be filled, and the sensitivity of
  leaving energy for after the window. Later arrivals stay learned (baseline + capped pools that are empty
  in the first slot); give-up and deferral are off for the station (charging is deadline-safe and energy is
  conserved). Needs ``seq`` and the plan baseline (``plan_curve``) for the EV class.
* ``pools_ev_hybrid``  as ``pools_ev_anchored`` (same corridor pool for the plugged-in cars, same hard
  constraints and learned corridor parameters), but later arrivals keep the plain ``pools`` head's EV
  structure: give-up + deferral chain + G capped pools on top of the plan baseline, with the same domains and
  initialisation. The arrival part is empty in the first slot for every surcharge (give-up depth, deferrable
  energy and pool caps are 0 there), so the first slot and its price belong to the corridor alone
  (hybrid). The two parts are added, never coupled, so the sum stays GS.
* ``pools_thermal_hybrid``  ``pools_ev_hybrid`` plus a thermal (1R1C) structure for the residential class. Its baseline is a physical hold-the-setpoint heat-pump power computed from the weather
  forecast with per-home thermal parameters (conductance, heat capacity, solar aperture, internal gain, Carnot
  fractions, COP ceiling, PV area, setpoint, comfort room) that are trainable per home (``thermal.mode``:
  ``learned`` from typical values, ``prior`` from given initial values, ``oracle`` = given values fixed), plus the
  learned residual; give-up depth is capped by that power, the deferral chain carries at most the comfort room,
  and extra pre-cool pools have the thermal storage as energy and the pump's headroom as caps. Every physical
  quantity is surcharge-independent, so the response stays GS. With the 16-entry residential descriptor the zone
  capacity and conductance entries (simulator truths) are masked out of the encoder; with the realistic 17-entry
  descriptor (noisy audit estimates of C / UA plus the thermostat setpoint) they are disclosures and
  stay visible, and option ``setpoint`` uses the disclosed setpoint as T_set. Needs the member id (``member=``).

A class may end its descriptor with per-slot curves over the window (``curves={class: n}``: the
last n*L entries; the EV station's cumulative charging energy: earliest, latest, planned without surcharge). ``mlp`` reads
them as ordinary descriptor entries; ``seq`` also puts each slot's values into that slot's token.

``plan_curve={class: k}`` makes curve k (the published plan without surcharge) that class's
baseline:  P(0) = plan + learned arrivals,  with arrivals zero in the first slot (everyone present
then is already in the plan). The network learns only the arrivals and the change with the
surcharge. This shifts ``r`` alone, so the response stays gross-substitutes.
"""

from __future__ import annotations

import math

from typing import Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .dataset import CLASS_SCALE_KW
from .structure import response as structured_response
from .structure import response_welfare
from .structure import upper_params

CLASSES = ("residential", "ev", "commercial", "industrial", "data_center")
PLAN_CURVE = {"ev": 2}       # which of them is the plan without surcharge
SLOT_CURVES = {"ev": 3}      # cumulative-energy curves (kWh) a descriptor may end with
EXO_FEATURES = 5     # per slot: tariff, outdoor temperature, solar, sin / cos time of day
ENCODERS = ("mlp", "seq", "patch")
SEQUENTIAL = ("seq", "patch")   # encoders with per-slot outputs (every head except logit needs one)
ANCHORED = "pools_ev_anchored"
HYBRID = "pools_ev_hybrid"
THERMAL = "pools_thermal_hybrid"
CORRIDOR_HEADS = (ANCHORED, HYBRID, THERMAL)   # heads with the EV corridor pool (they imply the plan baseline)
HYBRID_EV = (HYBRID, THERMAL)                  # heads with the hybrid EV arrival structure
HEADS = ("logit", "pools", "free", ANCHORED, HYBRID, THERMAL)
EV_EARLIEST, EV_LATEST = 0, 1   # order of the EV curves (world/plants.py EVStation.envelope, then the plan)
EV_STATION_KW = 5               # descriptor entry: ports x per-port power (kW into the cars)
# residential descriptor entries (world/plants.py Home.descriptor)
RES_DEV, RES_PMAX = 1, 7        # indoor - target (degC), heat-pump nameplate power (kW)
RES_HIDDEN = (8, 9)             # zone heat capacity, conductance: simulator truths (16-entry descriptor), masked by the thermal head
RES_SETPOINT = 16               # realistic descriptor (17 entries): thermostat setpoint now (degC); entries 8, 9 are then estimates
RES_WEATHER = (4, 10, 11)       # PV now, outdoor now, outdoor 8 h mean: masked too with thermal.bottleneck
EXO_WEATHER = (1, 2)            # exogenous outdoor and solar channels (``exogenous``)
SETPOINT_SLOPE = (0.0, 0.6, 0.31)   # adaptive setpoint: degC per degC of the window-mean outdoor (ASHRAE 55 adaptive ~0.31)
# per-home thermal parameters of the thermal head: (low, high, typical); soft-bounded lo + (hi - lo) sigmoid(x)
THERMAL_PHYSICAL = {
    "conductance": (0.03, 1.5, 0.3),     # kW/K, envelope + ventilation
    "capacity": (0.3, 12.0, 2.5),        # kWh/K
    "aperture": (0.0, 15.0, 4.0),        # m2: solar gain kW per kW/m2 of irradiance
    "internal": (0.0, 1.5, 0.2),         # kW internal gains
    "eta_cool": (0.02, 0.4, 0.1),        # Carnot fraction, cooling
    "eta_heat": (0.05, 0.5, 0.15),       # Carnot fraction, heating
    "cop_max": (1.5, 8.0, 4.0),
    "pv_area": (0.0, 5.0, 1.0),          # m2 x efficiency: PV kW per kW/m2
}
THERMAL_BEHAVIOUR = {                    # learned in every mode
    "setpoint": (16.0, 30.0, 24.0),      # degC
    "room_low": (0.1, 6.0, 1.5),         # degC below the setpoint a home will pre-cool to (storage)
    "room_high": (0.1, 6.0, 1.5),        # degC above the setpoint it will drift to (deferral)
}
THERMAL_NAMES = tuple(THERMAL_PHYSICAL) + tuple(THERMAL_BEHAVIOUR)
THERMAL_RANGES = THERMAL_PHYSICAL | THERMAL_BEHAVIOUR


def exogenous(t0, tou, outdoor, solar) -> np.ndarray:
    """Public per-slot inputs over the window starting at slot ``t0`` (batched over leading dims):
    tariff ($/kWh, /0.5), outdoor forecast (degC, centred /10), solar forecast (kW/m2), time of day."""
    tou, outdoor, solar = (np.asarray(x, dtype=np.float32) for x in (tou, outdoor, solar))
    L = tou.shape[-1]
    slots = (np.asarray(t0)[..., None] + np.arange(L)) % 96
    angle = 2 * np.pi * slots / 96.0
    return np.stack([tou / 0.5, (outdoor - 20.0) / 10.0, solar / 1000.0,
                     np.sin(angle), np.cos(angle)], -1).astype(np.float32)


class TrajectoryInterface(nn.Module):
    def __init__(
        self,
        descriptor_dims: Mapping[str, int],
        length: int,
        u_bar: float,
        dt: float,
        cliffs: int = 2,
        hidden: int = 128,
        tou_scale: float = 0.5,
        stats: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
        encoder: str = "mlp",
        layers: int = 2,
        heads: int = 4,
        curves: Mapping[str, int] | None = None,
        plan_curve: Mapping[str, int] | None = None,
        head: str = "logit",
        pools: int = 4,
        charger_loss: float = 0.05,
        quantile: Mapping | None = None,
        thermal: Mapping | None = None,
        patch: Mapping | None = None,
        forms: Sequence[str] = (),
    ):
        super().__init__()
        if encoder not in ENCODERS:
            raise ValueError(f"unknown encoder {encoder!r}")
        if head not in HEADS or (head != "logit" and encoder not in SEQUENTIAL):
            raise ValueError(f"unknown head {head!r}, or a head that needs the seq (or patch) encoder")
        self.encoder = encoder
        self.sequential = encoder in SEQUENTIAL
        self.response_head, self.pools = head, int(pools)
        self.forms = tuple(sorted(forms))      # relaxations of the pools (tilt, out) or a limit of the free head (own: own-slot price only; linear), for the ladder
        if set(self.forms) - {"clock"} - ({"own", "linear"} if head == "free" else {"tilt", "out"}) or ("clock" in self.forms and encoder != "seq"):
            raise ValueError(f"forms {self.forms} do not fit the head {head}")
        self.pooled = head in ("pools",) + CORRIDOR_HEADS
        self.charger_loss = float(charger_loss)   # nameplate charger loss at full power: metered <= (1 + loss) x car energy
        self.layers, self.heads = int(layers), int(heads)
        self.classes = [c for c in CLASSES if c in descriptor_dims]
        self.length = int(length)
        self.u_bar = float(u_bar)
        self.dt = float(dt)
        self.cliffs = int(cliffs)
        self.tou_scale = float(tou_scale)
        self.descriptor_dims = {c: int(descriptor_dims[c]) for c in self.classes}
        self.curves = {c: int(n) for c, n in (curves or {}).items() if c in self.classes and n}
        self.plan_curve = {c: int(k) for c, k in (plan_curve or {}).items() if c in self.classes}
        if any(k >= self.curves.get(c, 0) for c, k in self.plan_curve.items()):
            raise ValueError("plan_curve must name one of the class's curves")
        self.anchored = {c for c in self.plan_curve if head in CORRIDOR_HEADS and c == "ev"}
        if head in CORRIDOR_HEADS and "ev" in self.classes and ("ev" not in self.anchored or self.curves["ev"] < 3):
            raise ValueError(f"{head} needs the EV envelope and plan curves and the plan baseline")
        self.adapters = nn.ModuleDict(
            {c: nn.Sequential(nn.Linear(self.descriptor_dims[c] + self.length, hidden), nn.SiLU()) for c in self.classes}
        )
        self.class_embedding = nn.ParameterDict({c: nn.Parameter(torch.zeros(hidden)) for c in self.classes})
        self.trunk = nn.Sequential(
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU()
        )
        L, K = self.length, self.cliffs
        self._sizes = {
            "r": L, "a": L * K, "tau": L * K, "w": L * K,
            "m": L, "delta": L, "kappa": L, "omega": L,
            "F": 1, "theta0": 1, "theta": L, "beta": 1,
        }
        self.head = nn.Linear(hidden, sum(self._sizes.values()))
        if self.sequential:
            # per-slot head: r, a(K), tau(K), w(K), m, delta, kappa, omega, theta; window head: F, theta0, beta
            self.slot_names = ("r", "a", "tau", "w", "m", "delta", "kappa", "omega", "theta")
            if self.pooled:
                self.slot_names = self.slot_names[:-1] + ("pool_cap", "pool_ref")
            if head in CORRIDOR_HEADS:
                self.slot_names = self.slot_names + ("corr_slope", "corr_cap")
            if "tilt" in self.forms:
                self.slot_names = self.slot_names + ("pool_tilt",)
            elif head == "free":
                self.slot_names = ("r",)
                self.decoder = nn.Sequential(nn.Linear(hidden + L + 1, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                             nn.Linear(hidden, 1))
            self.slot_sizes = {n: K if n in ("a", "tau", "w") else self.pools if n.startswith("pool") else 1 for n in self.slot_names}
            if encoder == "seq":       # the patch encoder's modules are built last (_init_patch)
                self.token_in = nn.Linear(EXO_FEATURES, hidden)
                self.position = nn.Parameter(torch.zeros(L, hidden))
                layer = nn.TransformerEncoderLayer(hidden, self.heads, 2 * hidden, dropout=0.0, activation="gelu",
                                                   batch_first=True, norm_first=True)
                self.sequence = nn.TransformerEncoder(layer, self.layers, enable_nested_tensor=False)
            self.slot_head = nn.Linear(hidden, sum(self.slot_sizes.values()))
            # pools: gate, slope, energy (+ the corridor's outside slope)
            self.window_head = nn.Linear(hidden, 3 * self.pools + (head in CORRIDOR_HEADS) if self.pooled else 3)
            if "out" in self.forms:
                self.out_head = nn.Linear(hidden, 2 * self.pools)
            if encoder == "seq":
                self.curve_in = nn.ModuleDict({c: nn.Linear(2 * n, hidden, bias=False) for c, n in self.curves.items()})
        for c in self.classes:
            mean, std = (stats or {}).get(c, (np.zeros(self.descriptor_dims[c]), np.ones(self.descriptor_dims[c])))
            self.register_buffer(f"mean_{c}", torch.as_tensor(np.asarray(mean), dtype=torch.float32))
            self.register_buffer(f"std_{c}", torch.as_tensor(np.asarray(std), dtype=torch.float32))
        self.register_buffer("scales", torch.tensor([CLASS_SCALE_KW[c] for c in self.classes], dtype=torch.float32))
        self._init_head()
        self.quantile = self._init_quantile(quantile, hidden)
        self.thermal = self._init_thermal(thermal, hidden) if head == THERMAL and "residential" in self.classes else None
        # clock: one learned vector per class and quarter hour of the day, added to the window's slot tokens. The sine and cosine of
        # the day are too smooth to single out one slot. Starts at 0; built last, so the others start alike.
        if "clock" in self.forms:
            self.clock = nn.ParameterDict({c: nn.Parameter(torch.zeros(96, hidden)) for c in self.classes})
        # linear (free head, a baseline): the change with the surcharge is one constant L x L matrix per class times u, whatever the
        # member's state, the weather or the hour; the load without surcharge is still the network's. Starts at 0.
        if "linear" in self.forms:
            self.linear = nn.ParameterDict({c: nn.Parameter(torch.zeros(L, L)) for c in self.classes})
        # encoder variants, built after every other module (off: nothing is built, the model is unchanged)
        self.patch_cfg = self._init_patch(patch, hidden) if encoder == "patch" else None

    def spread_cliffs(self) -> None:
        """Start the K give-up steps of a slot at different surcharges, (k + 1/2) / K of the largest. With equal starts
        every step gets the same gradient, so the K steps stay one and the same for ever. Call before training; loading a model is unaffected."""
        share = (torch.arange(self.cliffs, dtype=torch.float32) + 0.5) / self.cliffs
        start = torch.log(share / (1.0 - share))
        with torch.no_grad():
            if self.sequential:
                lo, hi = self._slot_starts["tau"]
                self.slot_head.bias[lo:hi] = start
            else:
                lo, hi = self._starts["tau"]
                self.head.bias[lo:hi] = start.repeat(self.length)

    def _init_head(self) -> None:
        nn.init.zeros_(self.head.weight)
        bias = torch.zeros_like(self.head.bias)
        offset = 0
        starts = {}
        for name, size in self._sizes.items():
            starts[name] = (offset, offset + size)
            offset += size
        # start near "no response": small cliffs/deferral, logit mostly outside
        lo, hi = starts["a"]; bias[lo:hi] = -3.0
        lo, hi = starts["m"]; bias[lo:hi] = -3.0
        lo, hi = starts["F"]; bias[lo:hi] = -3.0
        lo, hi = starts["theta0"]; bias[lo:hi] = 3.0
        with torch.no_grad():
            self.head.bias.copy_(bias)
        self._starts = starts
        if self.sequential:
            slot_bias = torch.zeros(sum(self.slot_sizes.values()))
            offset, self._slot_starts = 0, {}
            for name in self.slot_names:
                self._slot_starts[name] = (offset, offset + self.slot_sizes[name])
                offset += self.slot_sizes[name]
            # corridor caps start close to the plan: a cap only gets a gradient where it binds, so it learns to open up
            for name, value in (("a", -3.0), ("m", -3.0), ("corr_cap", -2.0)):
                if name in self._slot_starts:
                    lo, hi = self._slot_starts[name]; slot_bias[lo:hi] = value
            if "pool_ref" in self._slot_starts:            # break the symmetry between pools
                lo, hi = self._slot_starts["pool_ref"]; slot_bias[lo:hi] = torch.linspace(-0.2, 0.2, self.pools)
            nn.init.zeros_(self.slot_head.weight)
            nn.init.zeros_(self.window_head.weight)
            if "out" in self.forms:              # almost nothing leaves the window at the start
                nn.init.zeros_(self.out_head.weight)
                with torch.no_grad():
                    self.out_head.bias.copy_(torch.cat([torch.full((self.pools,), -3.0), torch.zeros(self.pools)]))
            with torch.no_grad():
                self.slot_head.bias.copy_(slot_bias)
                if self.pooled:          # equal gate, slopes spread around 1, pools half full
                    G = self.pools
                    self.window_head.bias.copy_(torch.cat([torch.zeros(G), torch.linspace(-1.0, 1.0, G), torch.linspace(-0.5, 0.5, G),
                                                           torch.zeros(int(self.response_head in CORRIDOR_HEADS))]))
                else:
                    self.window_head.bias.copy_(torch.tensor([-3.0, 3.0, 0.0]))     # F, theta0, beta

    def _curve_features(self, member_class: str, desc: torch.Tensor) -> torch.Tensor:
        """(B, L, 2n): each curve's energy so far and its slope (kW), in units of the class scale."""
        n, L = self.curves[member_class], self.length
        energy = desc[..., -n * L:].reshape(*desc.shape[:-1], n, L)
        power = torch.diff(energy, dim=-1, prepend=torch.zeros_like(energy[..., :1])) / self.dt
        scale = self.scale(member_class)
        return torch.cat([energy / (scale * self.dt * L / 4), power / scale], -2).transpose(-1, -2)

    def scale(self, member_class: str) -> float:
        return float(CLASS_SCALE_KW[member_class])

    # -------------------------------------------------------------- forward
    def member_context(self, member_class: str, desc: torch.Tensor, tou: torch.Tensor) -> torch.Tensor:
        """Context vector ``(B, H)`` of the class adapter: normalised descriptor (thermal head: masked entries
        zeroed) and tariff window. The encoders start from it."""
        mean = getattr(self, f"mean_{member_class}")
        std = getattr(self, f"std_{member_class}")
        z = torch.clamp((desc - mean) / std, -5.0, 5.0)   # guard against unseen states
        if self.thermal is not None and member_class == "residential":   # masked entries never reach the encoder
            z = z * self.res_visible
        x = torch.cat([z, tou / self.tou_scale], -1)
        return self.adapters[member_class](x) + self.class_embedding[member_class]

    def params(self, member_class: str, desc: torch.Tensor, tou: torch.Tensor,
               exo: torch.Tensor | None = None, member: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Structure parameters for a batch ``desc (B, D_c)``, ``tou (B, L)``; the ``seq`` / ``patch`` encoders
        also need ``exo (B, L, EXO_FEATURES)`` (see ``exogenous``). ``member (B,)``: home indices
        (``home_index``) for the thermal head's per-home parameters (-1 / None = population mean)."""
        thermal = self.thermal is not None and member_class == "residential"
        context = self.member_context(member_class, desc, tou)
        if self.sequential:
            if exo is None:
                raise ValueError(f"the {self.encoder} encoder needs the exogenous window (exo)")
            exo_in = exo * self.res_exo_visible if thermal and self.thermal["bottleneck"] else exo
            if self.encoder == "seq":
                tokens = self.token_in(exo_in) + self.position + context.unsqueeze(-2)
                if "clock" in self.forms:
                    slot = torch.round(torch.atan2(exo[..., 3], exo[..., 4]) * (48.0 / math.pi)).long() % 96
                    tokens = tokens + self.clock[member_class][slot]
                if member_class in self.curves:
                    tokens = tokens + self.curve_in[member_class](self._curve_features(member_class, desc))
                h = self.sequence(tokens)                               # (B, L, H)
            else:
                h = self._patch_encode(member_class, desc, exo_in, context)
            slot = self.slot_head(h)
            if self.response_head == "free":
                out = {"r": self._baseline(member_class, desc, self.scale(member_class) * slot[..., 0]), "token": h}
                if "linear" in self.forms:
                    out["slope"] = self.linear[member_class].expand(h.shape[0], -1, -1)
                return out | self._quantile_params(member_class, h, out) if self.quantile else out
            window = self.window_head(h.mean(-2))
            L, K = self.length, self.cliffs
            part = {}
            for name, (lo, hi) in self._slot_starts.items():
                v = slot[..., lo:hi]
                if name.startswith("pool"):
                    part[name] = v.transpose(-1, -2)                # (B, G, L)
                    continue
                part[name] = v.reshape(*v.shape[:-2], L * K) if name in ("a", "tau", "w") else v[..., 0]
            if self.response_head == "logit":
                part["F"], part["theta0"], part["beta"] = window[..., 0:1], window[..., 1:2], window[..., 2:3]
        else:
            h = self.trunk(context)
            raw = self.head(h)
            part = {name: raw[..., lo:hi] for name, (lo, hi) in self._starts.items()}
        B = part["r"].shape[:-1]
        L, K = self.length, self.cliffs
        s = self.scale(member_class)
        u_bar, dt = self.u_bar, self.dt
        out = {
            "r": s * part["r"],
            "a": s * F.softplus(part["a"]).reshape(*B, L, K),
            "tau": u_bar * torch.sigmoid(part["tau"]).reshape(*B, L, K),
            "w": u_bar * (0.01 + 0.3 * torch.sigmoid(part["w"])).reshape(*B, L, K),
            "m": s * dt * F.softplus(part["m"]),
            "delta": torch.sigmoid(part["delta"]),
            "kappa": u_bar * torch.sigmoid(part["kappa"]),
            "omega": u_bar * (0.01 + 0.3 * torch.sigmoid(part["omega"])),
        }
        if self.pooled:
            gate, slope, energy = window[..., : 3 * self.pools].reshape(*B, 3, self.pools).unbind(-2)
            share = s * torch.softmax(gate, -1)                     # kW given to each behaviour
            out["pool_cap"] = share[..., None] * (1e-3 + F.softplus(part["pool_cap"]))
            out["pool_ref"] = u_bar * part["pool_ref"]
            out["pool_slope"] = share * torch.exp(torch.clamp(slope, -4.0, 4.0)) / u_bar
            if member_class in self.anchored:
                out |= self._corridor(member_class, desc, part, window[..., 3 * self.pools])
                first = torch.ones(L, dtype=out["pool_cap"].dtype, device=out["pool_cap"].device)
                first[0] = 0.0                                      # pools carry later arrivals only
                out["pool_cap"] = out["pool_cap"] * first
                if self.response_head in HYBRID_EV:                 # plain-pools arrival structure, empty in slot 0
                    out["a"] = out["a"] * first[:, None]
                    out["m"] = out["m"] * first
                else:
                    out["a"] = torch.zeros_like(out["a"])           # deadline-safe, energy-conserving station
                    out["m"] = torch.zeros_like(out["m"])
            out["pool_energy"] = dt * out["pool_cap"].sum(-1) * (0.001 + 0.998 * torch.sigmoid(energy))
            if "tilt" in self.forms:
                out["pool_tilt"] = torch.exp(torch.clamp(part["pool_tilt"], -3.0, 3.0))
            if "out" in self.forms:
                size, ref = self.out_head(h.mean(-2)).reshape(*B, 2, self.pools).unbind(-2)
                out["pool_out_cap"] = share * L * 0.25 * F.softplus(size)
                out["pool_out_ref"] = u_bar * ref
            if thermal:
                out = self._thermal_params(desc, exo, h, part, out, member)
        else:
            out |= {
                "F": s * dt * L * 0.25 * F.softplus(part["F"][..., 0]),
                "theta0": part["theta0"][..., 0],
                "theta": part["theta"],
                "beta": (0.5 + 20.0 * torch.sigmoid(part["beta"][..., 0])) / u_bar,
            }
        if member_class in self.plan_curve:
            # the corridor pool returns the published plan at u = 0 by construction: not solved again here
            others = {k: v for k, v in out.items() if not k.startswith("corr_")}
            rest = structured_response(others | {"r": torch.zeros_like(out["r"])}, torch.zeros_like(out["r"]), dt)["power"]
            out["r"] = self._baseline(member_class, desc, out["r"]) - rest - out.get("corr_plan", torch.zeros_like(rest))
        if self.quantile:
            out |= self._quantile_params(member_class, h, out, gate_share=share if self.pooled else None)
            if thermal:
                out |= self._thermal_quantile_pad(out)
        return out

    # -------------------------------------------------------------- upper quantile
    def _init_quantile(self, quantile: Mapping | None, hidden: int) -> dict | None:
        """Quantile heads, built after every other module (the median's initialisation is unchanged).
        ``quantile = {q, member, offset}``: ``member`` = structured upper quantile of each member (dominance
        shifts of the median parameters; the free head gets an unstructured second decoder instead);
        ``offset`` = a signed, surcharge-independent per-slot offset per member whose sum over the community
        is trained on the community total (sum of medians + offset = community upper quantile). Both read the
        encoder output with the gradient stopped, so training them never changes the median."""
        if not quantile:
            return None
        if not self.sequential:
            raise ValueError("quantile heads need the seq (or patch) encoder")
        q = {"q": float(quantile.get("q", 0.9)), "member": bool(quantile.get("member", True)),
             "offset": bool(quantile.get("offset", False))}
        if not 0.5 <= q["q"] < 1.0:
            raise ValueError("upper quantile level must be in [0.5, 1)")
        L, K, G = self.length, self.cliffs, self.pools
        sizes = {}
        if q["member"] and self.response_head != "free":
            sizes |= {"q_r": 1, "q_a": K, "q_m": 1} | ({"q_cap": G} if self.pooled else {})
        if q["offset"]:
            sizes["q_off"] = 1
        self._quant_sizes = sizes
        window = (G if self.pooled else 1) if q["member"] and self.response_head != "free" else 0
        self._quant_window = window
        if sizes:
            self.quant_slot = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, sum(sizes.values())))
            nn.init.zeros_(self.quant_slot[-1].weight)
            bias = torch.full((sum(sizes.values()),), -4.0)        # shifts start small: softplus(-4) = 0.018
            if "q_off" in sizes:
                bias[-1] = 0.0                                      # the signed offset starts at zero
            with torch.no_grad():
                self.quant_slot[-1].bias.copy_(bias)
        if window:
            self.quant_window = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, window))
            nn.init.zeros_(self.quant_window[-1].weight)
            nn.init.constant_(self.quant_window[-1].bias, -4.0)
        if q["member"] and self.response_head == "free":
            self.quant_decoder = nn.Sequential(nn.Linear(hidden + L + 1, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                               nn.Linear(hidden, 1))
            nn.init.zeros_(self.quant_decoder[-1].weight)
            nn.init.constant_(self.quant_decoder[-1].bias, 0.02)
        if q["offset"]:
            # not used by the method; stored in the published models, so they are kept for loading
            self.register_buffer("comm_sigma", torch.ones(L))
            self.register_buffer("comm_theta0", torch.zeros(()))
        return q

    def _quantile_params(self, member_class: str, h: torch.Tensor, out: Mapping[str, torch.Tensor],
                         gate_share: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Context-only quantile parameters from the encoder output ``h (B, L, H)`` (gradient stopped)."""
        h = h.detach()
        res, s, dt = {}, self.scale(member_class), self.dt
        if self._quant_sizes:
            raw = self.quant_slot(h)
            lo = 0
            for name, size in self._quant_sizes.items():
                v = raw[..., lo:lo + size]
                lo += size
                if name == "q_off":
                    res[name] = s * v[..., 0]                       # signed, kW
                elif name == "q_r":
                    res[name] = s * F.softplus(v[..., 0])
                elif name == "q_a":
                    res[name] = s * F.softplus(v)
                elif name == "q_m":
                    res[name] = s * dt * F.softplus(v[..., 0])
                elif name == "q_cap":
                    res[name] = gate_share.detach()[..., None] * F.softplus(v.transpose(-1, -2))
        if member_class in self.anchored and "q_cap" in res:
            first = torch.ones(self.length, dtype=h.dtype, device=h.device)
            first[0] = 0.0                                          # as the median: pools carry later arrivals only
            res["q_cap"] = res["q_cap"] * first
            if self.response_head in HYBRID_EV:
                res["q_a"], res["q_m"] = res["q_a"] * first[:, None], res["q_m"] * first
            else:
                res["q_a"], res["q_m"] = torch.zeros_like(res["q_a"]), torch.zeros_like(res["q_m"])
        if self._quant_window:
            w = self.quant_window(h.mean(-2))
            if self.pooled:
                res["q_fill"] = 0.999 * torch.sigmoid(w)
            else:
                res["q_F"] = s * dt * self.length * 0.25 * F.softplus(w[..., 0])
        return res

    def quantile_forward(self, member_class: str, desc: torch.Tensor, tou: torch.Tensor, U: torch.Tensor,
                         exo: torch.Tensor | None = None, member: torch.Tensor | None = None) -> dict[str, torch.Tensor | None]:
        """Median (B, n, L) as ``forward``; ``upper`` (B, n, L): the member's upper quantile (structured:
        median parameters, gradient stopped, plus the dominance shifts; free: median + second decoder);
        ``offset`` (B, L): the member's share of the community offset."""
        p = self.params(member_class, desc, tou, exo, member)
        scale = self.scale(member_class)
        upper = None
        if self.response_head == "free":
            median = self._free_power(p, U, scale)
            if self.quantile["member"]:
                upper = median.detach() + scale * self._free_decode(self.quant_decoder, p["token"].detach(), U)
        else:
            pb = {k: v.unsqueeze(1) for k, v in p.items()}
            median = structured_response(pb, U, self.dt)["power"]
            if self.quantile["member"]:
                frozen = {k: (v if k.startswith("q_") else v.detach()) for k, v in pb.items()}
                upper = structured_response(upper_params(frozen, self.dt), U, self.dt)["power"]
        return {"median": median, "upper": upper, "offset": p.get("q_off")}

    # -------------------------------------------------------------- residential thermal structure
    def _init_thermal(self, thermal: Mapping | None, hidden: int) -> dict:
        """Per-home thermal parameters and the thermal heads, built after every other module (so the rest of the
        network initialises exactly as ``pools_ev_hybrid``). ``thermal = {mode, homes, init, pools, cliffs}``:
        ``homes`` = residential member ids (index = row), ``init = {name: [value per home]}`` for the physical
        parameters (``prior``: initial values, ``oracle``: fixed values; ignored by ``learned``, which starts every
        home at the typical value of THERMAL_PHYSICAL)."""
        cfg = dict(thermal or {})
        mode = str(cfg.get("mode", "learned"))
        if mode not in ("learned", "prior", "oracle"):
            raise ValueError(f"unknown thermal mode {mode!r}")
        homes = [str(h) for h in cfg.get("homes", [])]
        init = {k: [float(x) for x in v] for k, v in (cfg.get("init") or {}).items()}
        if mode != "learned" and (set(init) != set(THERMAL_PHYSICAL) or any(len(v) != len(homes) for v in init.values())):
            raise ValueError(f"thermal mode {mode!r} needs init values of {sorted(THERMAL_PHYSICAL)} for every home")
        out = {"mode": mode, "homes": homes, "init": init, "pools": int(cfg.get("pools", 2)), "cliffs": int(cfg.get("cliffs", 2)),
               "adaptive": bool(cfg.get("adaptive", False)), "bottleneck": bool(cfg.get("bottleneck", False)),
               "setpoint": bool(cfg.get("setpoint", False))}
        realistic = self.descriptor_dims["residential"] > RES_SETPOINT
        if out["setpoint"] and not realistic:
            raise ValueError("thermal option 'setpoint' needs the realistic residential descriptor (entry 16 = setpoint)")
        if out["setpoint"] and out["adaptive"]:
            raise ValueError("thermal options 'setpoint' and 'adaptive' both set T_set: choose one")
        n = max(len(homes), 1)
        raw = torch.zeros(n, len(THERMAL_NAMES))
        for j, name in enumerate(THERMAL_NAMES):
            lo, hi, typical = THERMAL_RANGES[name]
            value = torch.full((n,), typical)
            if mode == "prior" and name in init and homes:
                value = torch.as_tensor(init[name], dtype=torch.float32)
            frac = ((value - lo) / (hi - lo)).clamp(0.01, 0.99)
            raw[:, j] = torch.log(frac / (1.0 - frac))
        self.home_raw = nn.Parameter(raw)
        fixed = torch.zeros(n, len(THERMAL_PHYSICAL))
        if mode == "oracle" and homes:
            fixed = torch.stack([torch.as_tensor(init[k], dtype=torch.float32) for k in THERMAL_PHYSICAL], -1)
        self.register_buffer("home_fixed", fixed)
        if self.descriptor_dims["residential"] <= max(RES_HIDDEN):
            raise ValueError("the thermal head needs the residential descriptor of world/plants.py Home.descriptor")
        visible = torch.ones(self.descriptor_dims["residential"])
        if not realistic:               # simulator truths never reach the encoder; disclosed estimates do
            visible[list(RES_HIDDEN)] = 0.0
        if out["bottleneck"]:           # weather reaches the residential member only through the physical model
            visible[list(RES_WEATHER)] = 0.0
        self.register_buffer("res_visible", visible)
        if out["bottleneck"]:
            exo_visible = torch.ones(EXO_FEATURES)
            exo_visible[list(EXO_WEATHER)] = 0.0
            self.register_buffer("res_exo_visible", exo_visible)
        if out["adaptive"]:             # shared adaptive-comfort slope of the setpoint (behaviour, learned in every mode)
            lo, hi, typical = SETPOINT_SLOPE
            frac = (typical - lo) / (hi - lo)
            self.setpoint_slope_raw = nn.Parameter(torch.tensor(float(np.log(frac / (1.0 - frac)))))
        G, K = out["pools"], out["cliffs"]
        # per slot: engagement (share of the hold power the home actually runs), give-up shares / thresholds / widths,
        # pre-cool pool slot preferences; per window: pre-cool gates and slopes
        self.thermal_slot = nn.Linear(hidden, 1 + 3 * K + G)
        self.thermal_window = nn.Linear(hidden, 2 * G)
        nn.init.zeros_(self.thermal_slot.weight)
        nn.init.zeros_(self.thermal_window.weight)
        with torch.no_grad():
            self.thermal_slot.bias.copy_(torch.cat([torch.tensor([2.0]), torch.full((K,), -3.0), torch.zeros(2 * K),
                                                    torch.linspace(-0.2, 0.2, G)]))
            self.thermal_window.bias.copy_(torch.cat([torch.zeros(G), torch.linspace(-1.0, 1.0, G)]))
        return out

    def home_values(self, member: torch.Tensor | None, batch: int) -> dict[str, torch.Tensor]:
        """(batch,) value of every per-home thermal parameter; rows with index -1 (or no ``member``) get the mean
        over the homes."""
        lo = torch.tensor([THERMAL_RANGES[k][0] for k in THERMAL_NAMES], device=self.home_raw.device)
        hi = torch.tensor([THERMAL_RANGES[k][1] for k in THERMAL_NAMES], device=self.home_raw.device)
        table = lo + (hi - lo) * torch.sigmoid(self.home_raw)                  # (H, names)
        if self.thermal["mode"] == "oracle":
            table = torch.cat([self.home_fixed, table[:, len(THERMAL_PHYSICAL):]], -1)
        mean = table.mean(0, keepdim=True)
        if member is None or not self.thermal["homes"]:
            rows = mean.expand(batch, -1)
        else:
            member = member.to(table.device).reshape(-1)
            rows = torch.where((member >= 0)[:, None], table[member.clamp_min(0)], mean)
        return {k: rows[:, j] for j, k in enumerate(THERMAL_NAMES)}

    def thermal_baseline(self, desc: torch.Tensor, exo: torch.Tensor, phys: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Physical quantities of the 1R1C home over the window, all surcharge-independent (B, L): the steady
        hold-the-setpoint heat flow, COPs, the hold electric power, the pump's nameplate and the PV power."""
        T_out = 20.0 + 10.0 * exo[..., 1]                                       # degC (``exogenous``)
        solar = exo[..., 2]                                                     # kW/m2
        col = {k: v[:, None] for k, v in phys.items()}
        T_set = col["setpoint"]
        if self.thermal.get("setpoint"):   # the thermostat's disclosed setpoint, held over the window (persistence)
            T_set = desc[..., RES_SETPOINT, None].expand_as(T_out)
        elif self.thermal.get("adaptive"):   # adaptive comfort: setpoint = home level at 20 degC + slope (window-mean outdoor - 20)
            lo, hi, _ = SETPOINT_SLOPE
            slope = lo + (hi - lo) * torch.sigmoid(self.setpoint_slope_raw)
            T_set = T_set + slope * (T_out.mean(-1, keepdim=True) - 20.0)
        load = col["conductance"] * (T_out - T_set) + col["aperture"] * solar + col["internal"]   # kW of heat to remove
        kelvin = T_set + 273.15
        cop_cool = torch.minimum((col["eta_cool"] * kelvin / (T_out - T_set).clamp_min(1e-3)).clamp_min(1.0), col["cop_max"])
        cop_heat = torch.minimum((col["eta_heat"] * kelvin / (T_set - T_out).clamp_min(1e-3)).clamp_min(1.0), col["cop_max"])
        hold = load.clamp_min(0.0) / cop_cool + (-load).clamp_min(0.0) / cop_heat
        cooling = load.clamp_min(0.0) / (load.abs() + 1e-6)                    # 1 cooling mode, 0 heating mode
        return {"load": load, "cop_cool": cop_cool, "cop_heat": cop_heat, "hold": hold, "cooling": cooling,
                "p_max": desc[..., RES_PMAX, None].clamp_min(1e-3), "pv": col["pv_area"] * solar}

    def _thermal_params(self, desc, exo, h, part, out, member) -> dict[str, torch.Tensor]:
        """Residential parameters of the thermal head: the hybrid's residential structure (learned
        give-up cliffs and pools: battery and the rest) plus thermal cliffs, thermal pre-cool pools and the physically
        bounded deferral chain, with the baseline set so that P(0) = learned residual + hold power - PV."""
        cfg, dt, u_bar = self.thermal, self.dt, self.u_bar
        G, K, L = cfg["pools"], cfg["cliffs"], self.length
        B = desc.shape[0]
        phys = self.home_values(member, B)
        base = self.thermal_baseline(desc, exo, phys)
        slot = self.thermal_slot(h)                                             # (B, L, 1 + 3K + G)
        window = self.thermal_window(h.mean(-2))                                # (B, 2G)
        engage = torch.sigmoid(slot[..., 0])
        cap_c = phys["capacity"][:, None]
        dev = desc[..., RES_DEV, None]
        catch = cap_c[:, 0] * (dev[:, 0].clamp_min(0.0) / base["cop_cool"][:, 0] + (-dev[:, 0]).clamp_min(0.0) / base["cop_heat"][:, 0])
        first = torch.zeros(L, dtype=desc.dtype, device=desc.device)
        first[:2] = 1.0 / (2.0 * dt)                                            # recover the deviation within 30 min
        hvac = torch.minimum(engage * (base["hold"] + catch[:, None] * first), base["p_max"])
        baseline = out["r"] + hvac - base["pv"]                                 # learned residual + physics
        # give-up: shed at most the cooling / heating the home is drawing
        share = torch.sigmoid(slot[..., 1:1 + K]) / K
        th = {"a": hvac[..., None] * share,
              "tau": u_bar * torch.sigmoid(slot[..., 1 + K:1 + 2 * K]),
              "w": u_bar * (0.01 + 0.3 * torch.sigmoid(slot[..., 1 + 2 * K:1 + 3 * K]))}
        new = dict(out)
        for k in ("a", "tau", "w"):
            new[k] = torch.cat([out[k], th[k]], -1)
        # deferral chain: a share of the slot's own HVAC energy, carried at most the comfort room above / below the setpoint
        new["m"] = hvac * dt * torch.sigmoid(part["m"])
        room = cap_c * (base["cooling"] * phys["room_high"][:, None] / base["cop_cool"]
                        + (1.0 - base["cooling"]) * phys["room_low"][:, None] / base["cop_heat"])
        new["carry_cap"] = room
        # pre-cool pools: energy = thermal storage (pre-cool below / pre-heat above the setpoint), caps = headroom
        gate = torch.softmax(window[..., :G], -1)                               # (B, G)
        headroom = (base["p_max"] - hvac).clamp_min(0.0)
        cap = gate[..., None] * (headroom[:, None, :] + 1e-3)                    # (B, G, L): own caps per pool
        cool = base["cooling"].mean(-1)
        storage = phys["capacity"] * (cool * phys["room_low"] / base["cop_cool"].mean(-1)
                                      + (1.0 - cool) * phys["room_high"] / base["cop_heat"].mean(-1))
        full = dt * cap.sum(-1)
        energy = full * (0.001 + 0.998 * (1.0 - torch.exp(-gate * storage[:, None] / full)))
        p_max = base["p_max"][:, 0]
        new["pool_cap"] = torch.cat([out["pool_cap"], cap], -2)
        new["pool_ref"] = torch.cat([out["pool_ref"], u_bar * slot[..., 1 + 3 * K:].transpose(-1, -2)], -2)
        new["pool_slope"] = torch.cat([out["pool_slope"], gate * p_max[:, None] * torch.exp(torch.clamp(window[..., G:], -4.0, 4.0)) / u_bar], -1)
        new["pool_energy"] = torch.cat([out["pool_energy"], energy], -1)
        # baseline identity: P(0) = learned residual + hold power - PV (every response part is centred at u = 0)
        rest = structured_response(new | {"r": torch.zeros_like(baseline)}, torch.zeros_like(baseline), dt)["power"]
        new["r"] = baseline - rest
        self.last_thermal = {"baseline": baseline.detach(), "hvac": hvac.detach(), "pv": base["pv"].detach(),
                             "residual": out["r"].detach()}                     # diagnostics (checks, evaluation)
        return new

    def _thermal_quantile_pad(self, out: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Structured upper quantile with the thermal head: no shift on the thermal cliffs and pools (zeros)."""
        G, K = self.thermal["pools"], self.thermal["cliffs"]
        res = {}
        if "q_a" in out and out["q_a"].shape[-1] != out["a"].shape[-1]:
            res["q_a"] = torch.cat([out["q_a"], torch.zeros_like(out["q_a"][..., :1]).expand(*out["q_a"].shape[:-1], K)], -1)
        if "q_cap" in out and out["q_cap"].shape[-2] != out["pool_cap"].shape[-2]:
            res["q_cap"] = torch.cat([out["q_cap"], torch.zeros_like(out["pool_cap"][..., -G:, :])], -2)
        if "q_fill" in out and out["q_fill"].shape[-1] != out["pool_energy"].shape[-1]:
            res["q_fill"] = torch.cat([out["q_fill"], torch.zeros_like(out["pool_energy"][..., -G:])], -1)
        return res

    def _corridor(self, member_class: str, desc: torch.Tensor, part: Mapping[str, torch.Tensor],
                  out_raw: torch.Tensor) -> dict[str, torch.Tensor]:
        """Corridor-pool parameters of the EV station. Hard, from the descriptor:
        the plan (kW, metered), the cumulative corridor (kWh) from the earliest / latest curves (car side,
        widened by the nameplate charger loss to metered energy and to contain the plan) and the station
        limit. Learned: per-slot slopes, each slot's cap between the plan and the station limit, and the
        slope of leaving energy for after the window."""
        n, L, dt = self.curves[member_class], self.length, self.dt
        curves = desc[..., -n * L:].reshape(*desc.shape[:-1], n, L)
        plan_cum = curves[..., self.plan_curve[member_class], :]
        plan = torch.diff(plan_cum, dim=-1, prepend=torch.zeros_like(plan_cum[..., :1])) / dt
        top = torch.maximum((1.0 + self.charger_loss) * desc[..., EV_STATION_KW, None], plan)
        s, u_bar = self.scale(member_class), self.u_bar
        return {
            "corr_plan": plan,
            "corr_lo": torch.minimum(curves[..., EV_LATEST, :], plan_cum),
            "corr_hi": torch.maximum((1.0 + self.charger_loss) * curves[..., EV_EARLIEST, :], plan_cum),
            "corr_cap": plan + torch.sigmoid(part["corr_cap"]) * (top - plan),
            "corr_slope": s * torch.exp(torch.clamp(part["corr_slope"], -4.0, 4.0)) / u_bar,
            "corr_out_slope": s * torch.exp(torch.clamp(out_raw, -4.0, 4.0)) / u_bar,
        }

    def _baseline(self, member_class: str, desc: torch.Tensor, learned: torch.Tensor) -> torch.Tensor:
        """Zero-surcharge power (kW): learned, or the published plan plus learned later arrivals."""
        if member_class not in self.plan_curve:
            return learned
        plan = self._curve_features(member_class, desc)[..., self.curves[member_class] + self.plan_curve[member_class]]
        return self.scale(member_class) * plan + torch.cat([torch.zeros_like(learned[..., :1]), learned[..., 1:]], -1)

    def _free_power(self, p: Mapping[str, torch.Tensor], U: torch.Tensor, scale) -> torch.Tensor:
        """``free`` head: baseline ``r`` + decoder(token, U) - decoder(token, 0); ``U (..., n, L)``."""
        if "linear" in self.forms:
            return p["r"].unsqueeze(-2) + scale * (U / self.u_bar) @ p["slope"].transpose(-1, -2)
        token = p["token"].unsqueeze(-3)                            # (..., 1, L, H)

        def decode(u):
            token_n = token.expand(*u.shape[:-1], *token.shape[-2:])
            whole = (u / self.u_bar).unsqueeze(-2).expand(*u.shape, u.shape[-1])
            if "own" in self.forms:
                whole = torch.zeros_like(whole)
            return self.decoder(torch.cat([token_n, whole, (u / self.u_bar).unsqueeze(-1)], -1))[..., 0]

        return p["r"].unsqueeze(-2) + scale * (decode(U) - decode(torch.zeros_like(U[..., :1, :])))

    def _free_decode(self, decoder, token: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
        """``decoder(token, U)`` for probes ``U (..., n, L)`` (the free head's unstructured upper offset)."""
        token = token.unsqueeze(-3)
        token_n = token.expand(*U.shape[:-1], *token.shape[-2:])
        whole = (U / self.u_bar).unsqueeze(-2).expand(*U.shape, U.shape[-1])
        return decoder(torch.cat([token_n, whole, (U / self.u_bar).unsqueeze(-1)], -1))[..., 0]

    def forward(self, member_class: str, desc: torch.Tensor, tou: torch.Tensor, U: torch.Tensor,
                exo: torch.Tensor | None = None, member: torch.Tensor | None = None) -> torch.Tensor:
        """Predicted power (B, n, L) for probes ``U (B, n, L)``. The surcharge enters the structured response
        only; ``params`` (encoders) never sees it."""
        p = self.params(member_class, desc, tou, exo, member)
        if self.response_head == "free":
            return self._free_power(p, U, self.scale(member_class))
        p = {k: v.unsqueeze(1) for k, v in p.items()}   # broadcast over probes
        return structured_response(p, U, self.dt)["power"]

    # ----------------------------------------------------- numpy-side helpers
    @torch.no_grad()
    def numpy_params(self, member_class: str, desc: np.ndarray, tou: np.ndarray, exo: np.ndarray | None = None,
                     member: str | None = None) -> dict[str, np.ndarray]:
        """``member``: the member id (thermal head: selects the home's parameters; ignored by other heads)."""
        d = torch.as_tensor(np.atleast_2d(desc), dtype=torch.float32)
        t = torch.as_tensor(np.atleast_2d(tou), dtype=torch.float32)
        e = None if exo is None else torch.as_tensor(np.asarray(exo, dtype=np.float32).reshape(-1, self.length, EXO_FEATURES))
        m = None if member is None or not self.member_keyed else self.home_index([member] * d.shape[0])
        return {k: v.double().numpy() for k, v in self.params(member_class, d, t, e, m).items()}

    # -------------------------------------------------------------- encoder variants (off by default)
    def _init_patch(self, patch: Mapping | None, hidden: int) -> dict:
        """PatchTST-style temporal encoder (``encoder="patch"``, ``patch = {len, stride}``): see the module doc."""
        cfg = {"len": 8, "stride": 4} | {k: int(v) for k, v in dict(patch or {}).items()}
        P, S, L = cfg["len"], cfg["stride"], self.length
        if not (1 <= P <= L and 1 <= S <= P):
            raise ValueError(f"patch length {P} / stride {S} must satisfy 1 <= stride <= length <= window {L}")
        n = (L + S - P) // S + 1                       # PatchTST: the series is padded with S copies of its last value
        cover = torch.zeros(L, n)
        for k in range(n):
            cover[k * S:min(k * S + P, L), k] = 1.0
        cfg["patches"] = n
        self.patch_in = nn.Linear(P, hidden)
        self.patch_position = nn.Parameter(0.02 * torch.randn(n, hidden))
        self.channel_exo = nn.Parameter(0.02 * torch.randn(EXO_FEATURES, hidden))
        self.channel_curve = nn.ParameterDict({c: nn.Parameter(0.02 * torch.randn(2 * k, hidden)) for c, k in self.curves.items()})
        layer = nn.TransformerEncoderLayer(hidden, self.heads, 2 * hidden, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.patch_backbone = nn.TransformerEncoder(layer, self.layers, enable_nested_tensor=False)
        self.patch_unpatch = nn.Parameter(cover / cover.sum(-1, keepdim=True))     # (L, n): slot <- patches covering it
        self.patch_slot_position = nn.Parameter(0.02 * torch.randn(L, hidden))
        self.patch_mix = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 2 * hidden), nn.GELU(), nn.Linear(2 * hidden, hidden))
        return cfg

    def _patch_encode(self, member_class: str, desc: torch.Tensor, exo: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Per-slot output ``(B, L, H)`` of the patch encoder from ``exo (B, L, EXO_FEATURES)`` (+ the class's
        descriptor curves) and the member context ``(B, H)``. Nothing here depends on the surcharge."""
        P, S = self.patch_cfg["len"], self.patch_cfg["stride"]
        x = exo.transpose(-1, -2)                                       # (B, C, L): one series per channel
        channel = self.channel_exo
        if member_class in self.curves:
            x = torch.cat([x, self._curve_features(member_class, desc).transpose(-1, -2)], -2)
            channel = torch.cat([channel, self.channel_curve[member_class]], 0)
        B, C = x.shape[0], x.shape[1]
        x = torch.cat([x, x[..., -1:].expand(B, C, S)], -1)
        patches = x.unfold(-1, P, S)                                    # (B, C, n, P)
        tokens = (self.patch_in(patches) + self.patch_position + channel[:, None, :] + context[:, None, None, :])
        n, H = tokens.shape[-2], tokens.shape[-1]
        rep = self.patch_backbone(tokens.reshape(B * C, n, H)).reshape(B, C, n, H)
        slot = torch.einsum("ln,bcnh->blh", self.patch_unpatch, rep) / C     # back to slots, mean over channels
        h = slot + self.patch_slot_position          # the context is already in every patch token (residual stream)
        return h + self.patch_mix(h)

    @property
    def member_keyed(self) -> bool:
        """True when the residential parameters depend on the member id (thermal head)."""
        return getattr(self, "thermal", None) is not None

    def home_index(self, names) -> torch.Tensor:
        """(B,) indices of member ids in the thermal head's home list (-1 = unknown: population mean)."""
        where = {h: i for i, h in enumerate(self.thermal["homes"])} if self.member_keyed else {}
        return torch.as_tensor([where.get(str(n), -1) for n in names], dtype=torch.long)

    def responder(self, kinds: list[str], parts: list[dict[str, np.ndarray]], mode: str = "median"):
        """``U (B, L) -> (B, L)``: predicted community power for members ``kinds`` with ``numpy_params`` ``parts``.
        ``mode``: ``median`` (default), ``member`` (sum of the members' upper quantiles) or ``offset`` (sum of
        the medians + the community offset)."""
        if mode != "median":
            return self._upper_responder(kinds, parts, mode)
        if self.response_head != "free":
            return parts_response(parts, self.dt)
        p = {k: torch.as_tensor(np.concatenate([x[k] for x in parts]), dtype=torch.float32) for k in ("r", "token", "slope") if k in parts[0]}
        scale = torch.tensor([self.scale(k) for k in kinds], dtype=torch.float32)[:, None, None]

        @torch.no_grad()
        def fn(U: np.ndarray) -> np.ndarray:
            u = torch.as_tensor(np.atleast_2d(U), dtype=torch.float32)
            return self._free_power(p, u.expand(len(parts), *u.shape), scale).sum(0).double().numpy()

        return fn

    def config_dict(self) -> dict:
        return {
            "descriptor_dims": self.descriptor_dims,
            "length": self.length,
            "u_bar": self.u_bar,
            "dt": self.dt,
            "cliffs": self.cliffs,
            "hidden": self.head.in_features,
            "tou_scale": self.tou_scale,
            "encoder": self.encoder,
            "layers": self.layers,
            "heads": self.heads,
            "curves": self.curves,
            "plan_curve": self.plan_curve,
            "head": self.response_head,
            "pools": self.pools,
            "charger_loss": self.charger_loss,
        } | ({"forms": list(self.forms)} if self.forms else {}) | ({"quantile": dict(self.quantile)} if self.quantile else {}) | (
            {"thermal": dict(self.thermal)} if getattr(self, "thermal", None) is not None else {}) | (
            {"patch": {k: self.patch_cfg[k] for k in ("len", "stride")}} if getattr(self, "patch_cfg", None) else {})

    def _upper_responder(self, kinds: list[str], parts: list[dict[str, np.ndarray]], mode: str):
        if not self.quantile or not self.quantile.get(mode):
            raise ValueError(f"this interface has no {mode!r} quantile output")
        if mode == "offset":
            median = self.responder(kinds, parts)
            offset = np.sum([p["q_off"][0] for p in parts], 0)

            def shifted(U: np.ndarray) -> np.ndarray:
                return median(U) + offset

            return shifted
        if self.response_head != "free":
            return parts_response([upper_params(p, self.dt) for p in parts], self.dt)
        median = self.responder(kinds, parts)
        token = torch.as_tensor(np.concatenate([x["token"] for x in parts]), dtype=torch.float32)
        scale = torch.tensor([self.scale(k) for k in kinds], dtype=torch.float32)[:, None, None]

        @torch.no_grad()
        def fn(U: np.ndarray) -> np.ndarray:
            u = torch.as_tensor(np.atleast_2d(U), dtype=torch.float32)
            extra = (scale * self._free_decode(self.quant_decoder, token, u.expand(len(parts), *u.shape))).sum(0)
            return median(U) + extra.double().numpy()

        return fn


def save_interface(model: TrajectoryInterface, path) -> None:
    torch.save({"config": model.config_dict(), "state": model.state_dict()}, path)


def load_interface(path) -> TrajectoryInterface:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    model = TrajectoryInterface(**blob["config"])
    model.load_state_dict(blob["state"])
    model.eval()
    model.source_path = str(path)      # where it came from (planner.margin_table: auto looks next to it)
    return model


def stack_params(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Stack per-member params (each with a leading batch of 1) into one (M, 1, ...) set."""
    return {k: np.stack([p[k][0] for p in parts])[:, None] for k in parts[0]}


def parts_response(parts: list[dict[str, np.ndarray]], dt: float):
    """``U (B, L) -> Σ_i P̂^i(U)`` for per-member ``numpy_params`` whose parameter sets may differ (e.g. the
    anchored EV station next to plain pools): members with the same keys are stacked."""
    groups: dict[tuple, list] = {}
    for p in parts:
        groups.setdefault(tuple(sorted(p)), []).append(p)
    fns = [community_response(stack_params(g), dt) for g in groups.values()]
    if len(fns) == 1:
        return fns[0]
    return lambda U: sum(fn(U) for fn in fns)


def community_response(stacked: Mapping[str, np.ndarray], dt: float):
    """``U (B, L) -> Σ_i P̂^i(U) (B, L)`` for params stacked by :func:`stack_params`."""

    def fn(U: np.ndarray) -> np.ndarray:
        return structured_response(stacked, np.atleast_2d(U), dt)["power"].sum(0)

    return fn


def community_welfare(predict, tou: np.ndarray, dt: float):
    """``U (B, L) -> (B,)`` welfare loss from a predicted community response (envelope identity)."""

    def fn(U: np.ndarray) -> np.ndarray:
        return response_welfare(predict, U, tou, dt)

    return fn
