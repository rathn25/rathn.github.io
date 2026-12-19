#!/usr/bin/env python3
"""
wing_stress.py - Preliminary wing structural analysis (semi-monocoque wing box)
================================================================================

Computes, along the semi-span of a tapered wing:

  * Shear force V(y), bending moment M(y), torque T(y)
  * Normal (bending) stress in spar caps, stringers and skin
  * Shear stress in spar webs and skin (vertical shear + torsion, Bredt-Batho)
  * Margins of safety (yield @ limit, ultimate, column buckling, skin
    effective width, web shear buckling, skin shear buckling, von Mises)
  * Wing-box mass, tip deflection and tip twist

Inputs: wing area, span / aspect ratio, taper, thickness, wing material,
airspeed, altitude, aircraft mass, load factor, spars, stringers, ribs,
skin / web thicknesses, point masses (engines, fuel), etc.

Method (all SI units: m, kg, N, Pa)
-----------------------------------
* Lift: Schrenk distribution (average of elliptical and trapezoidal).
  Load is  min(n_limit*W, q*S*CL_max)  at the chosen airspeed, and a simple
  gust load factor (FAR-23 style) is also evaluated; the larger governs.
* Inertia relief from the wing structure, ribs and point masses is included.
* Torque about the box shear centre from lift offset + airfoil Cm0.
* Section = idealised booms (spar caps, stringers, effective skin) + shear
  webs. Compression skin uses von Karman effective width (iterated).
* Airfoil thickness is NACA 4-digit thickness form (symmetric, no camber).

LIMITATIONS: this is a PRELIMINARY SIZING tool (Euler-Bernoulli beam theory,
no sweep, no cutouts, no fatigue, no aeroelasticity, no drag/chordwise
bending, single cell for torsion, no tension-field action). Do NOT use it as
the sole basis for certifying or flying a real structure. Verify with FEM
and a qualified structures engineer.

Requires: numpy (matplotlib optional for plots)
"""

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple, Union
import math
import numpy as np

G0 = 9.80665
RHO0 = 1.225


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _trapz(f, x):
    return float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(x)))


def _cumtrapz(f, x):
    out = np.zeros_like(f, dtype=float)
    out[1:] = np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(x))
    return out


def _rev_cumtrapz(f, x):
    """Integral of f from x[i] to the end (tip)."""
    c = _cumtrapz(f, x)
    return c[-1] - c


def isa_density(h: float) -> float:
    """ISA air density (kg/m^3) up to ~20 km."""
    if h <= 11000.0:
        T = 288.15 - 0.0065 * h
        return RHO0 * (T / 288.15) ** 4.2559
    return 0.3639 * math.exp(-(h - 11000.0) / 6341.6)


def _ms(allow, applied):
    """Margin of safety = allowable/applied - 1 (inf if nothing applied)."""
    applied = abs(applied)
    if applied < 1e-6:
        return np.inf
    return allow / applied - 1.0


def column_allowable(E, sy, L, rg, fixity=1.0):
    """Johnson-Euler column allowable stress (Pa)."""
    lam = L / max(rg, 1e-9)
    lam_c = math.pi * math.sqrt(2.0 * fixity * E / sy)
    if lam >= lam_c:
        return fixity * math.pi ** 2 * E / lam ** 2
    return sy * (1.0 - sy * lam ** 2 / (4.0 * fixity * math.pi ** 2 * E))


def plate_shear_k(a, b):
    """Shear buckling coefficient, simply supported plate a x b."""
    r = max(a, b) / min(a, b)
    return 5.34 + 4.0 / r ** 2


def plate_comp_k(a, b):
    """Compression buckling coefficient, simply supported, loaded edges b."""
    if a >= b:
        return 4.0
    return (b / a + a / b) ** 2


# --------------------------------------------------------------------------
# Materials
# --------------------------------------------------------------------------
@dataclass
class Material:
    name: str
    E: float          # Young's modulus [Pa]
    G: float          # shear modulus [Pa]
    nu: float         # Poisson ratio
    sigma_y: float    # yield (tension & compression) [Pa]
    sigma_u: float    # ultimate tensile [Pa]
    rho: float        # density [kg/m^3]
    tau_u: Optional[float] = None   # ultimate shear [Pa] (default 0.6*sigma_u)

    def __post_init__(self):
        if self.tau_u is None:
            self.tau_u = 0.6 * self.sigma_u


MATERIALS = {
    "2024-T3":   Material("Aluminium 2024-T3", 73.1e9, 28.0e9, 0.33, 345e6, 483e6, 2780),
    "7075-T6":   Material("Aluminium 7075-T6", 71.7e9, 26.9e9, 0.33, 503e6, 572e6, 2810),
    "6061-T6":   Material("Aluminium 6061-T6", 68.9e9, 26.0e9, 0.33, 276e6, 310e6, 2700),
    "Ti-6Al-4V": Material("Titanium Ti-6Al-4V", 113.8e9, 44.0e9, 0.342, 880e6, 950e6, 4430),
    # Quasi-isotropic carbon/epoxy laminate (rough "black aluminium" values)
    "CFRP-QI":   Material("CFRP quasi-isotropic", 55.0e9, 21.0e9, 0.30, 450e6, 600e6, 1580),
    "Spruce":    Material("Sitka spruce (wood)", 10.0e9, 0.7e9, 0.35, 40e6, 60e6, 400, tau_u=7e6),
}


# --------------------------------------------------------------------------
# Airfoil thickness helper (NACA 4-digit thickness distribution)
# --------------------------------------------------------------------------
class Airfoil:
    def __init__(self, tc: float, n: int = 2001):
        self.tc = tc
        beta = np.linspace(0.0, math.pi, n)
        self.x = 0.5 * (1.0 - np.cos(beta))
        self.yt_d = self.yt(self.x)
        ds = np.hypot(np.diff(self.x), np.diff(self.yt_d))
        self.s = np.concatenate([[0.0], np.cumsum(ds)])        # arc length (one surface)
        self.A = _cumtrapz(2.0 * self.yt_d, self.x)            # enclosed area
        self.perimeter = 2.0 * self.s[-1]                      # per unit chord
        self.full_area = self.A[-1]                            # per unit chord^2

    def yt(self, x):
        x = np.asarray(x, float)
        return 5.0 * self.tc * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2
                                + 0.2843 * x ** 3 - 0.1036 * x ** 4)

    def arc(self, x):
        return np.interp(x, self.x, self.s)

    def area(self, x):
        return np.interp(x, self.x, self.A)


# --------------------------------------------------------------------------
# Input dataclasses
# --------------------------------------------------------------------------
@dataclass
class Geometry:
    area: float                              # wing planform area S (both wings) [m^2]
    span: Optional[float] = None             # total span b [m]
    aspect_ratio: Optional[float] = None     # used if span not given
    taper_ratio: float = 0.5                 # tip chord / root chord
    thickness_ratio: float = 0.15            # max t/c

    def __post_init__(self):
        if self.span is None and self.aspect_ratio is None:
            raise ValueError("Give span or aspect_ratio")
        if self.span is None:
            self.span = math.sqrt(self.aspect_ratio * self.area)
        self.aspect_ratio = self.span ** 2 / self.area
        self.root_chord = 2 * self.area / (self.span * (1 + self.taper_ratio))
        self.tip_chord = self.taper_ratio * self.root_chord
        lam = self.taper_ratio
        self.mac = (2 / 3) * self.root_chord * (1 + lam + lam ** 2) / (1 + lam)
        self.airfoil = Airfoil(self.thickness_ratio)

    def chord(self, y):
        return self.root_chord * (1 - (1 - self.taper_ratio) * 2 * np.asarray(y) / self.span)


@dataclass
class Flight:
    airspeed: float                  # true airspeed [m/s]
    mass: float                      # aircraft total mass [kg]
    altitude: float = 0.0            # [m]
    load_factor: float = 3.8         # limit manoeuvre load factor n
    CL_max: float = 1.6              # max lift coefficient (limits load at low speed)
    Cm0: float = -0.05               # airfoil/wing pitching moment coeff about c/4
    x_ac: float = 0.25               # aerodynamic centre, fraction of chord
    gust_velocity: float = 0.0       # derived gust velocity Ue [m/s]; 0 = ignore gust (FAR 23: 15.24)
    ultimate_factor: float = 1.5     # ultimate = factor * limit
    lift_carried_by_wing: float = 1.0  # fraction of weight carried by the wings (rest: tail etc.)


@dataclass
class Structure:
    # --- spars (chordwise positions as fraction of chord; first=front, last=rear) ---
    spar_positions: Sequence[float] = (0.25, 0.70)
    cap_area: Union[float, Sequence[float]] = 3.5e-4   # area of EACH spar cap (top & bottom) at root [m^2]
    web_thickness: float = 2.5e-3                      # spar web thickness at root [m]
    # --- stringers (count per BAY between adjacent spars) ---
    stringers_top: Union[int, Sequence[int]] = 4
    stringers_bottom: Union[int, Sequence[int]] = 4
    stringer_area: float = 1.2e-4                      # per stringer at root [m^2]
    # --- skin ---
    skin_thickness: float = 1.2e-3                     # at root [m]
    # --- ribs (per semi-span) ---
    n_ribs: int = 12                                   # incl. root & tip rib (ignored if rib_positions)
    rib_positions: Optional[Sequence[float]] = None    # explicit spanwise positions y [m]
    rib_thickness: float = 1.0e-3
    rib_lightening: float = 0.5                        # fraction of rib plate left after lightening holes
    # --- spanwise taper of structure (caps, stringers, skin, webs scale linearly) ---
    tip_fraction: float = 0.4                          # section size at tip / at root
    # --- buckling data ---
    stringer_rg: float = 0.010                         # radius of gyration of stringer (+ skin) [m]
    cap_rg: float = 0.012                              # radius of gyration of spar cap [m]
    end_fixity: float = 1.0                            # column end fixity c (1 = pinned at ribs)
    # --- misc ---
    mass_factor: float = 1.15                          # fasteners, sealant, fittings, etc.
    point_masses: List[Tuple[float, float]] = field(default_factory=list)  # (y [m], mass per wing [kg])


# --------------------------------------------------------------------------
# Core analysis
# --------------------------------------------------------------------------
def _per_bay(v, nbays):
    if np.isscalar(v):
        return [int(v)] * nbays
    v = list(v)
    if len(v) != nbays:
        raise ValueError("stringer list must have one entry per bay (n_spars-1)")
    return [int(i) for i in v]


def _build_booms(xs, nper):
    x, kind, spar = [xs[0]], [0], [0]
    for i in range(len(xs) - 1):
        for xx in np.linspace(xs[i], xs[i + 1], nper[i] + 2)[1:-1]:
            x.append(xx); kind.append(1); spar.append(-1)
        x.append(xs[i + 1]); kind.append(0); spar.append(i + 1)
    return np.array(x), np.array(kind), np.array(spar)


def _mass_per_span(c, f, geom, st, mat):
    """Structural mass per unit span [kg/m] at chord c, taper factor f."""
    xs = np.asarray(st.spar_positions, float)
    af = geom.airfoil
    cap = np.broadcast_to(np.asarray(st.cap_area, float), (len(xs),)) * f
    A_caps = 2.0 * np.sum(cap)
    A_str = (sum(_per_bay(st.stringers_top, len(xs) - 1)) +
             sum(_per_bay(st.stringers_bottom, len(xs) - 1))) * st.stringer_area * f
    A_web = np.sum(2.0 * af.yt(xs) * c * st.web_thickness * f)
    A_skin = af.perimeter * c * st.skin_thickness * f
    return st.mass_factor * mat.rho * (A_caps + A_str + A_web + A_skin)


def _section(c, f, a_rib, V_u, M_u, T_u, geom, st, mat):
    """Section analysis at ultimate loads. Returns dict of results."""
    af = geom.airfoil
    xs = np.asarray(st.spar_positions, float)
    ns = len(xs)
    nb = ns - 1
    cap = np.broadcast_to(np.asarray(st.cap_area, float), (ns,)) * f
    t_sk = st.skin_thickness * f
    t_web = st.web_thickness * f
    A_str = st.stringer_area * f
    E, nu = mat.E, mat.nu

    # ---- build booms on both surfaces ----
    xt, kt, spt = _build_booms(xs, _per_bay(st.stringers_top, nb))
    xb, kb, spb = _build_booms(xs, _per_bay(st.stringers_bottom, nb))
    x = np.concatenate([xt, xb])
    kind = np.concatenate([kt, kb])
    spar = np.concatenate([spt, spb])
    sign = np.concatenate([np.ones(len(xt)), -np.ones(len(xb))])
    nt = len(xt)
    z = sign * af.yt(x) * c
    A0 = np.where(kind == 0, cap[np.clip(spar, 0, ns - 1)], A_str)

    # panels between consecutive booms on each surface
    s_arc = af.arc(x) * c
    pan = []   # (j, j+1, width, surface sign)
    for off, n_s in ((0, nt), (nt, len(xb))):
        for j in range(n_s - 1):
            pan.append((off + j, off + j + 1, s_arc[off + j + 1] - s_arc[off + j], sign[off + j]))
    pj = np.array([p[0] for p in pan]); pk = np.array([p[1] for p in pan])
    bp = np.array([p[2] for p in pan]); psg = np.array([p[3] for p in pan])
    kc = np.array([plate_comp_k(a_rib, b) for b in bp])
    sig_cr_p = kc * math.pi ** 2 * E / (12 * (1 - nu ** 2)) * (t_sk / bp) ** 2

    # webs
    h_web = 2.0 * af.yt(xs) * c
    A_web = t_web * h_web
    I_web = t_web * h_web ** 3 / 12.0

    # ---- iterate effective width of compression (top) skin ----
    w_eff = bp.copy()
    for _ in range(25):
        A_skin_b = np.zeros(len(x))
        np.add.at(A_skin_b, pj, 0.5 * t_sk * w_eff)
        np.add.at(A_skin_b, pk, 0.5 * t_sk * w_eff)
        A = A0 + A_skin_b
        Atot = A.sum() + A_web.sum()
        zc = (A * z).sum() / Atot
        I = (A * (z - zc) ** 2).sum() + I_web.sum()
        sig = M_u * (z - zc) / I                       # +ve = compression (top)
        sig_p = 0.5 * (sig[pj] + sig[pk])
        w_new = bp.copy()
        m = (psg > 0) & (sig_p > sig_cr_p)
        w_new[m] = bp[m] * np.sqrt(sig_cr_p[m] / sig_p[m])
        if np.max(np.abs(w_new - w_eff)) < 1e-7:
            w_eff = w_new
            break
        w_eff = 0.5 * w_eff + 0.5 * w_new

    # ---- normal stress / column checks (ULTIMATE) ----
    top = np.arange(len(x)) < nt
    rg_cap = st.cap_rg * math.sqrt(f)
    rg_str = st.stringer_rg * math.sqrt(f)
    ms_cap = ms_str = np.inf
    for j in np.where(top)[0]:
        if sig[j] <= 0:
            continue
        rg = rg_cap if kind[j] == 0 else rg_str
        allow = column_allowable(E, mat.sigma_y, a_rib, rg, st.end_fixity)
        m_ = _ms(allow, sig[j])
        if kind[j] == 0:
            ms_cap = min(ms_cap, m_)
        else:
            ms_str = min(ms_str, m_)
    sig_bot_max = max(0.0, -sig[~top].min())
    sig_top_max = max(0.0, sig[top].max())
    ms_tens_ult = _ms(mat.sigma_u, sig_bot_max)

    # ---- shear: webs (V) + torsion (Bredt-Batho, outer cell) ----
    A_cell = (af.area(xs[-1]) - af.area(xs[0])) * c ** 2
    q_T = abs(T_u) / (2.0 * A_cell)
    tau_V = abs(V_u) / A_web.sum()
    ms_web = np.inf
    tau_web_max = 0.0
    for i in range(ns):
        tau = tau_V + (q_T / t_web if i in (0, ns - 1) else 0.0)
        tau_web_max = max(tau_web_max, tau)
        ks = plate_shear_k(a_rib, h_web[i])
        tau_cr = ks * math.pi ** 2 * E / (12 * (1 - nu ** 2)) * (t_web / h_web[i]) ** 2
        ms_web = min(ms_web, _ms(min(tau_cr, mat.tau_u), tau))
    tau_sk = q_T / t_sk
    b_sk = float(np.max(bp))
    ks_sk = plate_shear_k(a_rib, b_sk)
    tau_cr_sk = ks_sk * math.pi ** 2 * E / (12 * (1 - nu ** 2)) * (t_sk / b_sk) ** 2
    ms_skin_shear = _ms(tau_cr_sk, tau_sk)

    # von Mises on tension skin (bottom) at ultimate: bending + torsion shear
    bot_p = psg < 0
    sig_bp = max(0.0, (-sig_p[bot_p]).max()) if bot_p.any() else 0.0
    vm = math.sqrt(sig_bp ** 2 + 3 * tau_sk ** 2)
    ms_vm = _ms(mat.sigma_u, vm)

    # torsion constant (single closed cell)
    L_skin = (af.arc(xs[-1]) - af.arc(xs[0])) * c
    J = 4 * A_cell ** 2 / (h_web[0] / t_web + h_web[-1] / t_web + 2 * L_skin / t_sk)

    return dict(I=I, J=J, zc=zc, A_cell=A_cell, sig_top=sig_top_max, sig_bot=sig_bot_max,
                tau_web=tau_web_max, tau_skin=tau_sk,
                ms_cap=ms_cap, ms_str=ms_str, ms_tens_ult=ms_tens_ult,
                ms_web=ms_web, ms_skin_shear=ms_skin_shear, ms_vm=ms_vm,
                w_eff_ratio=float(np.min(w_eff[psg > 0] / bp[psg > 0])) if (psg > 0).any() else 1.0,
                sig_cr_skin=float(sig_cr_p[psg > 0].min()) if (psg > 0).any() else np.nan)


def analyze(flight: Flight, geom: Geometry, st: Structure, mat: Material,
            n_stations: int = 201) -> dict:
    b, S = geom.span, geom.area
    y = np.linspace(0.0, b / 2.0, n_stations)
    c = geom.chord(y)
    f = 1.0 - (1.0 - st.tip_fraction) * (2 * y / b)           # structure taper factor

    # ---------------- flight loads ----------------
    rho = isa_density(flight.altitude)
    q = 0.5 * rho * flight.airspeed ** 2
    W = flight.mass * G0 * flight.lift_carried_by_wing
    Wtot = flight.mass * G0
    L_stall = q * S * flight.CL_max
    n_man = min(flight.load_factor, L_stall * flight.lift_carried_by_wing / Wtot)
    CLa = 2 * math.pi * geom.aspect_ratio / (2 + math.sqrt(4 + geom.aspect_ratio ** 2))
    n_gust = 1.0
    if flight.gust_velocity > 0:
        mu = 2 * (Wtot / S) / (rho * geom.mac * CLa * G0)
        Kg = 0.88 * mu / (5.3 + mu)
        Veas = flight.airspeed * math.sqrt(rho / RHO0)
        n_gust = 1.0 + Kg * RHO0 * flight.gust_velocity * Veas * CLa / (2 * Wtot / S)
    n = max(n_man, n_gust)
    CL_req = n * Wtot / (q * S)

    # ---------------- lift distribution (Schrenk) ----------------
    ell = np.sqrt(np.clip(1 - (2 * y / b) ** 2, 0, None))
    ell /= _trapz(ell, y)
    trap = c / _trapz(c, y)
    lift_half = n * Wtot / 2.0 * flight.lift_carried_by_wing
    lprime = lift_half * 0.5 * (ell + trap)                    # N/m

    # ---------------- weights (inertia relief) ----------------
    m_span = np.array([_mass_per_span(ci, fi, geom, st, mat) for ci, fi in zip(c, f)])
    w_struct = n * G0 * m_span                                # N/m
    ribs_y = (np.asarray(st.rib_positions, float) if st.rib_positions is not None
              else np.linspace(0.0, b / 2.0, st.n_ribs))
    rib_masses = []
    for yr in ribs_y:
        cr = float(geom.chord(yr))
        rib_masses.append((yr, mat.rho * st.rib_thickness * geom.airfoil.full_area * cr ** 2
                           * st.rib_lightening))
    point = list(st.point_masses) + rib_masses                 # (y, kg) per wing
    # keep only point masses outboard of root for relief
    p_y = np.array([p[0] for p in point]); p_m = np.array([p[1] for p in point])

    p_net = lprime - w_struct
    V = _rev_cumtrapz(p_net, y)
    for j, yj in enumerate(y):
        sel = p_y > yj + 1e-9          # point masses outboard of this station
        if sel.any():
            V[j] -= n * G0 * np.sum(p_m[sel])
    # integrate the corrected shear (point-mass steps included) to get the moment
    M = _rev_cumtrapz(V, y)

    # ---------------- torque about shear centre ----------------
    xs = np.asarray(st.spar_positions, float)
    x_sc = 0.5 * (xs[0] + xs[-1])
    tprime = lprime * (x_sc - flight.x_ac) * c + flight.Cm0 * q * c ** 2
    T = _rev_cumtrapz(tprime, y)

    fu = flight.ultimate_factor

    # ---------------- rib spacing at each station ----------------
    ribs_sorted = np.sort(ribs_y)
    idx = np.clip(np.searchsorted(ribs_sorted, y, side="right"), 1, len(ribs_sorted) - 1)
    a_rib = ribs_sorted[idx] - ribs_sorted[idx - 1]

    # ---------------- section analysis ----------------
    rows = []
    for i in range(len(y)):
        rows.append(_section(c[i], f[i], a_rib[i], fu * V[i], fu * M[i], fu * T[i],
                             geom, st, mat))
    res = {k: np.array([r[k] for r in rows]) for k in rows[0]}

    # limit-load stresses for reporting
    res["sig_top_limit"] = res["sig_top"] / fu
    res["sig_bot_limit"] = res["sig_bot"] / fu
    res["tau_web_limit"] = res["tau_web"] / fu
    res["tau_skin_limit"] = res["tau_skin"] / fu
    ms_yield = np.array([_ms(mat.sigma_y, max(a, b_)) for a, b_ in
                         zip(res["sig_top_limit"], res["sig_bot_limit"])])
    res["ms_yield_limit"] = ms_yield

    # ---------------- deflection & twist (limit load) ----------------
    curv = M / (mat.E * res["I"])
    slope = _cumtrapz(curv, y)
    defl = _cumtrapz(slope, y)
    twist = _cumtrapz(T / (mat.G * res["J"]), y)

    # ---------------- mass ----------------
    m_struct_half = _trapz(m_span, y)
    m_ribs_half = sum(m for _, m in rib_masses)
    wing_mass = 2 * (m_struct_half + m_ribs_half)

    res.update(y=y, chord=c, lift=lprime, weight=w_struct, V=V, M=M, T=T,
               V_ult=fu * V, M_ult=fu * M, T_ult=fu * T,
               deflection=defl, twist=twist, a_rib=a_rib)
    names = ["ms_yield_limit", "ms_cap", "ms_str", "ms_tens_ult", "ms_web",
             "ms_skin_shear", "ms_vm"]
    res["ms_min"] = np.min(np.vstack([res[k] for k in names]), axis=0)

    res["info"] = dict(rho=rho, q=q, n_applied=n, n_maneuver=n_man, n_gust=n_gust,
                       CL_required=CL_req, CL_max=flight.CL_max, CL_alpha=CLa,
                       stalled_at_speed=CL_req > flight.CL_max + 1e-9,
                       wing_mass=wing_mass, wing_mass_fraction=wing_mass / flight.mass,
                       S=S, b=b, AR=geom.aspect_ratio, c_root=geom.root_chord,
                       c_tip=geom.tip_chord, material=mat.name, lift_half=lift_half,
                       ms_names=names)
    return res


# --------------------------------------------------------------------------
# Reporting & plotting
# --------------------------------------------------------------------------
def report(res: dict, flight: Flight, st: Structure):
    i = res["info"]
    y = res["y"]
    print("=" * 72)
    print("WING STRESS ANALYSIS (preliminary)")
    print("=" * 72)
    print(f"Material            : {i['material']}")
    print(f"Wing area / span    : {i['S']:.2f} m^2 / {i['b']:.2f} m  (AR {i['AR']:.2f})")
    print(f"Chord root / tip    : {i['c_root']:.3f} m / {i['c_tip']:.3f} m")
    print(f"Airspeed / altitude : {flight.airspeed:.1f} m/s / {flight.altitude:.0f} m "
          f"(rho {i['rho']:.4f}, q {i['q']:.0f} Pa)")
    print(f"Load factor applied : {i['n_applied']:.2f} g "
          f"(manoeuvre {i['n_maneuver']:.2f}, gust {i['n_gust']:.2f})")
    print(f"CL required / max   : {i['CL_required']:.2f} / {i['CL_max']:.2f}"
          + ("   <-- WARNING: cannot generate this load at this speed" if i["stalled_at_speed"] else ""))
    print(f"Wing structure mass : {i['wing_mass']:.1f} kg ({100*i['wing_mass_fraction']:.1f}% of aircraft mass)")
    print("-" * 72)
    print("ROOT LOADS (limit)  : "
          f"V = {res['V'][0]/1e3:.2f} kN,  M = {res['M'][0]/1e3:.2f} kN·m,  T = {res['T'][0]/1e3:.2f} kN·m")
    print("ROOT STRESSES (limit): "
          f"top (compr.) {res['sig_top_limit'][0]/1e6:.1f} MPa, bottom (tens.) {res['sig_bot_limit'][0]/1e6:.1f} MPa")
    print(f"                       web shear {res['tau_web_limit'][0]/1e6:.1f} MPa, "
          f"skin shear {res['tau_skin_limit'][0]/1e6:.1f} MPa")
    print(f"Skin eff. width at root: {100*res['w_eff_ratio'][0]:.0f}% (skin buckles at "
          f"{res['sig_cr_skin'][0]/1e6:.0f} MPa)")
    print(f"Tip deflection {res['deflection'][-1]:.3f} m ({100*res['deflection'][-1]/(i['b']/2):.1f}% semi-span), "
          f"tip twist {math.degrees(res['twist'][-1]):.2f} deg")
    print("-" * 72)
    labels = {"ms_yield_limit": "Yield @ limit load",
              "ms_cap": "Spar-cap column buckling (ult)",
              "ms_str": "Stringer column buckling (ult)",
              "ms_tens_ult": "Tension rupture (ult)",
              "ms_web": "Web shear buckling/shear (ult)",
              "ms_skin_shear": "Skin shear buckling (ult)",
              "ms_vm": "Skin von Mises tension+shear (ult)"}
    print(f"{'Margin of safety (min over span)':<40}{'MS':>8}   at y [m]")
    for k, lab in labels.items():
        arr = res[k]
        j = int(np.argmin(arr))
        v = arr[j]
        print(f"{lab:<40}{('inf' if not np.isfinite(v) else f'{v:+.2f}'):>8}   {y[j]:.2f}"
              + ("   <-- NEGATIVE" if v < 0 else ""))
    j = int(np.argmin(res["ms_min"]))
    print(f"{'OVERALL minimum':<40}{res['ms_min'][j]:>+8.2f}   {y[j]:.2f}")
    print("=" * 72)
    print("MS >= 0 means the allowable exceeds the applied (ultimate) stress.")


def plot(res: dict, filename: Optional[str] = "wing_stress.png", show: bool = False):
    try:
        import matplotlib
        if not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - skipping plots")
        return
    y = res["y"]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    ax = ax.ravel()
    ax[0].plot(y, res["lift"] / 1e3, label="lift"); ax[0].plot(y, res["weight"] / 1e3, label="wing weight x n")
    ax[0].set(title="Load per unit span", ylabel="kN/m"); ax[0].legend()
    ax[1].plot(y, res["V"] / 1e3); ax[1].set(title="Shear force V (limit)", ylabel="kN")
    ax[2].plot(y, res["M"] / 1e3, "r"); ax[2].set(title="Bending moment M (limit)", ylabel="kN·m")
    ax[3].plot(y, res["T"] / 1e3, "g"); ax[3].set(title="Torque T (limit)", ylabel="kN·m")
    ax[4].plot(y, res["sig_top_limit"] / 1e6, label="normal, top (compr.)")
    ax[4].plot(y, res["sig_bot_limit"] / 1e6, label="normal, bottom (tens.)")
    ax[4].plot(y, res["tau_web_limit"] / 1e6, label="shear, web")
    ax[4].plot(y, res["tau_skin_limit"] / 1e6, label="shear, skin")
    ax[4].set(title="Stresses (limit load)", ylabel="MPa"); ax[4].legend(fontsize=8)
    ms = np.clip(res["ms_min"], -1, 5)
    ax[5].plot(y, ms); ax[5].axhline(0, color="k", ls="--")
    ax[5].set(title="Minimum margin of safety (ultimate)", ylabel="MS (clipped at 5)")
    for a in ax:
        a.set_xlabel("spanwise station y [m]"); a.grid(alpha=0.3)
    fig.tight_layout()
    if filename:
        fig.savefig(filename, dpi=130)
        print(f"Plots saved to {filename}")
    if show:
        plt.show()


def export_csv(res: dict, filename: str = "wing_stress.csv"):
    cols = ["y", "chord", "V", "M", "T", "sig_top_limit", "sig_bot_limit",
            "tau_web_limit", "tau_skin_limit", "I", "J", "deflection", "twist", "ms_min"]
    data = np.column_stack([res[c] for c in cols])
    np.savetxt(filename, data, delimiter=",", header=",".join(cols), comments="")
    print(f"Spanwise table saved to {filename}")


# --------------------------------------------------------------------------
# Interactive input
# --------------------------------------------------------------------------
def ask(prompt, default, cast=float):
    """Prompt the user; Enter keeps the default. Re-asks on bad input."""
    while True:
        try:
            raw = input(f"  {prompt} [{default}]: ").strip()
        except EOFError:
            return default
        if raw == "":
            return default
        try:
            return cast(raw)
        except ValueError:
            print("    -> invalid value, try again")


def ask_list(prompt, default, cast=float):
    """Comma-separated list input, e.g. '0.25, 0.7'."""
    while True:
        try:
            raw = input(f"  {prompt} [{', '.join(str(d) for d in default)}]: ").strip()
        except EOFError:
            return list(default)
        if raw == "":
            return list(default)
        try:
            return [cast(v) for v in raw.replace(";", ",").split(",") if v.strip()]
        except ValueError:
            print("    -> invalid list, try again")


def ask_yes(prompt, default=False):
    d = "y" if default else "n"
    try:
        raw = input(f"  {prompt} (y/n) [{d}]: ").strip().lower()
    except EOFError:
        return default
    return default if raw == "" else raw.startswith("y")


def get_inputs():
    print("\nWING STRESS ANALYSIS - enter values (SI units). Press Enter for the default.\n")

    print("WING GEOMETRY")
    area = ask("Wing area, both wings [m^2]", 14.0)
    if ask_yes("Specify span directly? (n = give aspect ratio instead)", True):
        span, ar = ask("Total span [m]", 10.5), None
    else:
        span, ar = None, ask("Aspect ratio", 7.9)
    taper = ask("Taper ratio (tip chord / root chord)", 0.5)
    tc = ask("Thickness ratio t/c", 0.15)
    geom = Geometry(area=area, span=span, aspect_ratio=ar, taper_ratio=taper, thickness_ratio=tc)

    print("\nFLIGHT CONDITION")
    V = ask("Airspeed, true [m/s]", 65.0)
    alt = ask("Altitude [m]", 0.0)
    mass = ask("Aircraft mass [kg]", 1000.0)
    n = ask("Limit load factor n [g]", 3.8)
    clmax = ask("Maximum lift coefficient CL_max", 1.6)
    cm0 = ask("Pitching moment coefficient Cm0 (about c/4)", -0.05)
    ue = ask("Gust velocity Ue [m/s] (0 = ignore gust, FAR-23 = 15.24)", 15.24)
    fu = ask("Ultimate factor of safety", 1.5)
    flight = Flight(airspeed=V, mass=mass, altitude=alt, load_factor=n, CL_max=clmax,
                    Cm0=cm0, gust_velocity=ue, ultimate_factor=fu)

    print("\nMATERIAL")
    keys = list(MATERIALS)
    for k in keys:
        m = MATERIALS[k]
        print(f"    {k:<10} {m.name}  E={m.E/1e9:.0f} GPa, yield={m.sigma_y/1e6:.0f} MPa, rho={m.rho:.0f}")
    while True:
        key = ask("Material key", "2024-T3", str)
        if key in MATERIALS:
            mat = MATERIALS[key]
            break
        if ask_yes("Unknown key - define a custom material?", False):
            mat = Material(
                name=ask("Name", "Custom", str),
                E=ask("Young's modulus E [Pa]", 70e9),
                G=ask("Shear modulus G [Pa]", 27e9),
                nu=ask("Poisson ratio", 0.33),
                sigma_y=ask("Yield strength [Pa]", 300e6),
                sigma_u=ask("Ultimate tensile strength [Pa]", 450e6),
                rho=ask("Density [kg/m^3]", 2700.0))
            break
        print("    valid keys:", ", ".join(keys))
    if ask_yes("Override the material with custom property values?", False):
        mat.E = ask("E [Pa]", mat.E); mat.G = ask("G [Pa]", mat.G)
        mat.sigma_y = ask("Yield [Pa]", mat.sigma_y); mat.sigma_u = ask("Ultimate [Pa]", mat.sigma_u)
        mat.rho = ask("Density [kg/m^3]", mat.rho)

    print("\nSPARS")
    spars = ask_list("Spar positions, fraction of chord (front ... rear)", [0.25, 0.70])
    if len(spars) < 2:
        raise SystemExit("Need at least two spars.")
    if ask_yes("Same cap area for every spar?", True):
        cap = ask("Spar cap area, each cap [m^2] (top & bottom)", 3.5e-4)
    else:
        cap = ask_list("Cap area per spar [m^2], one per spar", [3.5e-4] * len(spars))
    web_t = ask("Spar web thickness at root [m]", 2.5e-3)

    print("\nSTRINGERS & SKIN")
    nb = len(spars) - 1
    s_top = ask("Stringers per bay, top surface", 4, int)
    s_bot = ask("Stringers per bay, bottom surface", 4, int)
    s_area = ask("Stringer cross-section area [m^2]", 1.2e-4)
    s_rg = ask("Stringer radius of gyration [m]", 0.010)
    cap_rg = ask("Spar cap radius of gyration [m]", 0.012)
    skin_t = ask("Skin thickness at root [m]", 1.2e-3)
    print(f"    (bays between spars: {nb}; the stringer count applies to each bay)")

    print("\nRIBS")
    if ask_yes("Give explicit rib positions? (n = evenly spaced)", False):
        rib_pos = ask_list("Rib positions along semi-span y [m], include 0 and tip", [0.0, 2.6, 5.25])
        n_ribs = len(rib_pos)
    else:
        rib_pos = None
        n_ribs = ask("Number of ribs per wing (incl. root & tip)", 12, int)
    rib_t = ask("Rib thickness [m]", 1.0e-3)
    rib_l = ask("Rib lightening factor (fraction of plate remaining)", 0.5)

    print("\nOTHER")
    taper_s = ask("Structure size at tip / at root (spanwise taper)", 0.4)
    fix = ask("Column end fixity c (1 = pinned at ribs)", 1.0)
    mfac = ask("Mass factor for fasteners/fittings", 1.15)
    pms = []
    while ask_yes("Add a point mass (engine, fuel tank, ...) on each wing?", False):
        pms.append((ask("  Spanwise position y [m]", 2.5), ask("  Mass per wing [kg]", 30.0)))

    st = Structure(spar_positions=spars, cap_area=cap, web_thickness=web_t,
                   stringers_top=s_top, stringers_bottom=s_bot, stringer_area=s_area,
                   skin_thickness=skin_t, n_ribs=n_ribs, rib_positions=rib_pos,
                   rib_thickness=rib_t, rib_lightening=rib_l, tip_fraction=taper_s,
                   stringer_rg=s_rg, cap_rg=cap_rg, end_fixity=fix, mass_factor=mfac,
                   point_masses=pms)
    return flight, geom, st, mat


def main():
    import sys
    if "--defaults" in sys.argv:          # skip prompts, use all defaults
        import builtins
        builtins.input = lambda *_a, **_k: ""
    flight, geom, structure, material = get_inputs()
    print()
    res = analyze(flight, geom, structure, material)
    report(res, flight, structure)
    plot(res, "wing_stress.png")
    export_csv(res, "wing_stress.csv")


if __name__ == "__main__":
    main()