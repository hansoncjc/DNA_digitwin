# datasets.py
import numpy as np
from pathlib import Path


# ---------------------------------------------------------------------------
# Physics-based mapping (task 0c-1, 2026-10-09)
# ---------------------------------------------------------------------------
#
#   r0/sigma = 1 + k (l + 0.34 L_bridge) / d_si
#   g        = r0 / (r0 - 1)            (particle size / shell thickness)
#   n = a_n g,  m = a_m g,  a_n = a_m + delta
#   U0 = A (C_anchor / C_ref) (1 + K_s C_NaCl)
#
# l is the length of every part of the linker except the bridge: two lipid
# bilayers, two ssDNA spacers and two hybridized ends,
# 2*(t_b + 0.63 L_poly) + 0.34*2*L_HBP with the Chiang et al. 2025 construct
# (t_b = 3.6 nm, L_poly = 10 nt, L_HBP = 18 bp) = 32.04 nm. With these values
# r0 is the same as Dataset.r0_sigma at its defaults. 0.34 nm/bp is the dsDNA
# contour length per base pair; L_bridge is in bp.

FIXED_LINKER_NM = 2.0 * (3.6 + 0.63 * 10.0) + 0.34 * 2.0 * 18.0
DSDNA_RISE_NM = 0.34
C_ANCHOR_REF = 100.0

#: Global coefficients of the physics-based mapping, in trajectory column order.
PHYSICS_COEFFS = ("k", "A", "K_s", "a_m", "delta")

#: Experimental conditions read by physics_map, in its argument order. In
#: bo mode="map" each is taken from the ParamSpace when it is there (one-step
#: inverse design, BO over conditions), else from dataset.exp (training).
CONDITION_NAMES = ("L_bridge", "C_anchor", "C_NaCl")

# Lower limits of the mapped parameters. n >= 5.5 and m >= 4 are from task 0a,
# n - m >= 1 is the inverse-design box (m <= n - 1). What keeps a pair out of
# the zero-force core of the table, r < rmin = 0.5 r0, is the energy U(0.5 r0):
# it must be at least that of the softest potential task 0a checked (U0 0.5,
# n 5.5, m 4: 31.0 kT). U0 >= 0.17 is the lowest U0 simulated (TIMELINE 2.10,
# campaigns/low-u0-check). Both replace U0 >= 0.5 of task 0a; every (U0, n, m)
# inside the old limits is inside these.
U0_MIN = 0.17
N_MIN = 5.5
M_MIN = 4.0
NM_GAP_MIN = 1.0
CORE_RATIO = 0.5   # rmin / r0, simulation.DEFAULT_RMIN_K


def core_barrier(U0, n, m):
    """Pair energy U(0.5 r0) in kT at the start of the table (independent of r0)."""
    return U0 / (n - m) * (m * CORE_RATIO ** -n - n * CORE_RATIO ** -m)


CORE_BARRIER_MIN = core_barrier(0.5, N_MIN, M_MIN)


def physics_map(L_bridge, C_anchor, C_NaCl, *, k, A, K_s, a_m, delta, d_si=24.6):
    """
    Map one experimental condition to Mie parameters (physics-based endpoint).

    Parameters
    ----------
    L_bridge : float
        Bridge length (bp).
    C_anchor : float
        Anchoring DNA coverage (molecules/particle).
    C_NaCl : float
        NaCl concentration (mM).
    k : float
        Fraction of the linker contour length realized as the surface gap at
        the potential minimum; must be > 0.
    A : float
        U0 (kT) at C_anchor = C_ANCHOR_REF and no salt.
    K_s : float
        Linear salt slope (1/mM).
    a_m, delta : float
        m = a_m g and n = (a_m + delta) g, with g = r0 / (r0 - 1).
    d_si : float
        Particle diameter (nm), the simulation length unit sigma.

    Returns
    -------
    dict with ``r0`` (sigma), ``U0`` (kT), ``n``, ``m``.
    """
    if k <= 0:
        raise ValueError(f"k must be > 0 (got {k}).")
    shell = float(k) * (FIXED_LINKER_NM + DSDNA_RISE_NM * float(L_bridge)) / float(d_si)
    r0 = 1.0 + shell
    g = r0 / shell
    U0 = float(A) * (float(C_anchor) / C_ANCHOR_REF) * (1.0 + float(K_s) * float(C_NaCl))
    return {
        "r0": r0,
        "U0": U0,
        "n": (float(a_m) + float(delta)) * g,
        "m": float(a_m) * g,
    }


def check_mapped_params(U0, n, m, tol=1e-9):
    """Raise ValueError if (U0, n, m) is outside the checked forward-model range."""
    problems = []
    if U0 < U0_MIN - tol:
        problems.append(f"U0={U0:.4g} < {U0_MIN}")
    if n < N_MIN - tol:
        problems.append(f"n={n:.4g} < {N_MIN}")
    if m < M_MIN - tol:
        problems.append(f"m={m:.4g} < {M_MIN}")
    if n - m < NM_GAP_MIN - tol:
        problems.append(f"n-m={n - m:.4g} < {NM_GAP_MIN}")
    elif core_barrier(U0, n, m) < CORE_BARRIER_MIN - tol:
        problems.append(f"U(0.5 r0)={core_barrier(U0, n, m):.4g} kT < {CORE_BARRIER_MIN:.4g} kT "
                        f"(U0={U0:.4g}, n={n:.4g}, m={m:.4g})")
    if problems:
        raise ValueError("Mapped parameters outside the checked range: " + ", ".join(problems))


class ExperimentalParams:
    """
    Holds experimental inputs (flat, explicit) and lightweight helpers.

    Stock / mixing (units)
    ----------------------
    C_stock : float
        Silica stock concentration (mg/mL). Default: 60.0
    V_stock : float
        Volume of stock solution added (mL). Default: 0.333
    V_total : float
        Final total volume (mL). Default: 10.0
    rho_si : float
        Silica density (g/cm^3). Default: 2.2   (used by Dataset.rho_N; converted to mg/mL)

    Solution chemistry / sequence
    -----------------------------
    C_NaCl : float
        NaCl concentration (mM). Default: 10.0
    C_anchor : float
        Anchoring DNA coverage per siNP (molecules/particle). Default: 100.0
    b_bridge : float
        Bridge concentration ratio relative to the anchoring DNA coverage (dimensionless), where C_bridge = b_bridge * C_anchor.
        Default: 0.5 (tunable).
    L_poly : float
        Length of ssDNA spacer (nt). Default: 10.0
    L_bridge : float or None
        Length of DNA bridge (bp). No default; set when used in mappings.
    L_HBP : float
        Length of hybridizing base pairs (bp). Default: 18.0

    Geometry
    --------
    d_si : float
        Silica NP diameter (nm). Default: 24.6
    t_b : float
        Lipid bilayer thickness (nm). Default: 3.6

    Optional context
    ----------------
    temperature_C : float or None
    extra : dict
    """

    def __init__(self,
                 C_stock=60.0, V_stock=0.333, V_total=10.0, rho_si=2.2,
                 C_NaCl=10.0, C_anchor=100.0, b_bridge=0.5,
                 L_poly=10.0, L_bridge=None, L_HBP=18.0,
                 d_si=24.6, t_b=3.6, dna_coverage = None,
                 temperature_C=None, extra=None):
        # Stock / mixing
        self.C_stock = C_stock
        self.V_stock = V_stock
        self.V_total = V_total
        self.rho_si  = rho_si

        # Solution chemistry / sequence
        self.C_NaCl   = C_NaCl
        self.C_anchor   = C_anchor
        self.b_bridge = b_bridge  # C_bridge = b_bridge * C_anchor
        self.L_poly   = L_poly
        self.L_bridge = L_bridge  # may be None; required by r0 mapping
        self.L_HBP    = L_HBP

        # Geometry
        self.d_si = d_si
        self.t_b  = t_b

        # Optional context
        self.dna_coverage  = dna_coverage
        self.temperature_C = temperature_C
        self.extra = {} if extra is None else extra

    @property
    def C_bridge(self):
        """
        Generative bridge concentration (molecules/siNP).

        Returns
        -------
        float
            C_bridge = b_bridge * C_anchor
        """
        return self.b_bridge * self.C_anchor


class SimulationParams:
    """
    Holds simulation parameters (shared and sample-specific).
    """
    def __init__(self, density=None, n=12.0, m=6.0, U0=None, r0=None,
                 N=None, steps=None, dt=None, kT=None):
        self.density = density
        self.n = n
        self.m = m
        self.U0 = U0
        self.r0 = r0
        self.N = N
        self.steps = steps
        self.dt = dt
        self.kT = kT


class Dataset:
    """
    Container for one dataset: experimental params, simulation params, data path, and weight.

    Parameters
    ----------
    id : str
        Short identifier, e.g., "d1".
    exp_path : str or pathlib.Path
        Path to experimental I(q) .npy (shape (N,2) as [q, I]).
    exp : ExperimentalParams or None
        If None, defaults are used.
    sim : SimulationParams or None
        If None, defaults are used (n=12, m=6).
    weight : float
        Loss weight for this dataset in global aggregation. Default: 1.0
    out_dir : str or pathlib.Path or None
        Optional output directory for artifacts.

    Methods
    -------
    load_exp_curve(trim_tail=0) -> np.ndarray
        Lazy-load the experimental [q, I] and optionally drop last `trim_tail` rows.
    rho_N(alpha=3.0) -> float
        Number density = alpha * theoretical_base, with theoretical_base computed here.
    r0_sigma(k=0.76, LC_ss=0.63, LC_ds=0.34) -> float
        Map experimental geometry/sequence to r0/σ using your formula.
    U0_from_gaussian(A, mu_c, sigma_c, K_s) -> float
        1D Gaussian in C_anchor times a linear salt prefactor
        S = 1 + K_s * C_NaCl (K_s is the salt-response slope k_s, 1/mM).
        The former b_bridge Gaussian term is removed.
    physics_params(k, A, K_s, a_m, delta) -> dict
        Physics-based mapping (module ``physics_map``): r0, U0, n, m. This is
        the mapping bo.py uses in mode="map"; density is taken from
        ``sim.density``.
    """

    def __init__(self, id, exp_path, exp=None, sim=None, weight=1.0, out_dir=None, datatype="sq"):
        self.id = id
        self.exp_path = Path(exp_path)
        self.exp = exp if exp is not None else ExperimentalParams()
        self.sim = sim if sim is not None else SimulationParams()
        self.weight = float(weight)
        self.out_dir = out_dir
        self.datatype = datatype
        self._exp_curve_cache = None  # in-memory cache for the .npy

    def load_exp_curve(self, trim_tail=0):
        """
        Load the experimental curve from .npy (first two columns as [q, I]) and cache it.

        Parameters
        ----------
        trim_tail : int, default 0
            Number of rows to drop from the end after loading. Keep 0 for an
            S(q) target; a positive value is only for a measured I(q) tail.

        Returns
        -------
        numpy.ndarray
            Array of shape (N', 2): [q, I].
        """
        if trim_tail < 0:
            raise ValueError("trim_tail must be >= 0")
        if self._exp_curve_cache is None:
            if not self.exp_path.exists():
                raise FileNotFoundError(f"Experimental data not found: {self.exp_path}")
            arr = np.load(self.exp_path)
            if arr.ndim != 2 or arr.shape[1] < 2:
                raise ValueError(f"Expected (N, 2+) array in {self.exp_path}, got {arr.shape}")
            self._exp_curve_cache = arr[:, :2].astype(np.float64, copy=False)
        arr = self._exp_curve_cache
        if trim_tail and arr.shape[0] > trim_tail:
            return arr[:-trim_tail]
        return arr

    def rho_N(self, alpha=3.0):
        """
        Compute simulation number density as alpha * theoretical_base.

        Theoretical base is computed here (not in ExperimentalParams):
            base = (6/pi) * (C_stock / (rho_si * 1000)) * (V_stock / V_total)

        Parameters
        ----------
        alpha : float, default 3.0
            Global coefficient to be fitted in Stage 1. Default value is 3.0. 

        Returns
        -------
        float
            density = alpha * base
        """
        rho_si_mg_per_ml = self.exp.rho_si * 1000.0  # g/cm^3 → mg/mL
        base = (6.0 / np.pi) * (
            (self.exp.C_stock / rho_si_mg_per_ml) * (self.exp.V_stock / self.exp.V_total)
        )
        return float(alpha) * float(base)

    def r0_sigma(self, k=0.76, LC_ss=0.63, LC_ds=0.34):
        """
        Compute r0 in units of σ from experimental geometry/sequence.

        Formula
        -------
            r0/σ = 1 + k * ( 2*(t_b + LC_ss*L_poly) + LC_ds*(2*L_HBP + L_bridge) ) / d_si

        Defaults
        --------
        k     = 0.76        (dimensionless; fitted in Stage 2)
        LC_ss = 0.63 nm/nt  (contour length per nt of ssDNA)
        LC_ds = 0.34 nm/bp  (contour length per bp of dsDNA)

        Returns
        -------
        float
            r0 in σ units.

        Raises
        ------
        ValueError
            If L_bridge is None (required by the formula).
        """
        if self.exp.L_bridge is None:
            raise ValueError("L_bridge is required to compute r0 but is None.")
        num = 2.0 * (self.exp.t_b + LC_ss * self.exp.L_poly) + LC_ds * (2.0 * self.exp.L_HBP + self.exp.L_bridge)
        return 1.0 + float(k) * (num / self.exp.d_si)

    def U0_from_gaussian(self, A=2.0, mu_c=100.0, sigma_c=10.0, K_s=0.05):
        """
        Compute U0 from a 1D Gaussian in C_anchor multiplied by a monotonic
        linear salt prefactor.

        Mapping Function
        -------
            S  = 1 + K_s * C_NaCl                         # salt prefactor
            U0 = A * S * exp( - ((C_anchor - mu_c)^2) / (2*sigma_c^2) )

        The former ``b_bridge`` Gaussian term has been removed: experiments
        fix ``b_bridge = 0.5``, so that term was always identically 1 and
        carried no information. ``ExperimentalParams.b_bridge`` is retained
        as metadata only.

        ``K_s`` is the linear salt-response slope ``k_s`` (units 1/mM). Salt is
        decoupled from the anchoring DNA coverage: the Gaussian uses the raw ``C_anchor``.
        At ``C_NaCl = 0``, ``S = 1`` (no salt keeps the full anchor-driven
        well; sufficient C_anchor can still aggregate). Increasing salt only
        raises U0, never collapses it, so there is no re-entrant high-salt
        dispersion (the failure mode of the previous ``C_anchor_eff``-inside-
        Gaussian form; see Salt_Concentration.md).

        Defaults
        --------
            A       = 2.0
            mu_c    = 100.0
            sigma_c = 10.0
            K_s     = 0.05

        Parameters
        ----------
        A : float
            Zero-salt amplitude of U0.
        mu_c : float
            Center for the anchoring DNA coverage `C_anchor` (molecules/particle).
        sigma_c : float
            Std. dev. for the C_anchor term (same unit as C_anchor); must be > 0.
        K_s : float
            Linear salt-response slope k_s (1/mM); fractional increase of U0
            per mM NaCl. Should be >= 0 to keep the prefactor monotonic.

        Returns
        -------
        float
            U0 value.
        """
        if sigma_c <= 0:
            raise ValueError("sigma_c must be > 0.")

        C_anchor = float(self.exp.C_anchor)
        C_NaCl = float(self.exp.C_NaCl)

        salt_gate = 1.0 + float(K_s) * C_NaCl
        term_c = ((C_anchor - float(mu_c)) ** 2) / (2.0 * (float(sigma_c) ** 2))

        return float(A) * salt_gate * np.exp(-term_c)

    def physics_params(self, *, k, A, K_s, a_m, delta):
        """``physics_map`` for this dataset's condition (L_bridge, C_anchor, C_NaCl, d_si)."""
        if self.exp.L_bridge is None:
            raise ValueError("L_bridge is required by the physics-based mapping but is None.")
        return physics_map(
            self.exp.L_bridge, self.exp.C_anchor, self.exp.C_NaCl,
            k=k, A=A, K_s=K_s, a_m=a_m, delta=delta, d_si=self.exp.d_si,
        )

    def _autofill_sim_from_default(self,
                                    *,
                                    alpha=3.0,
                                    k=0.76,
                                    A=2.0, mu_c=100.0, sigma_c=10.0,
                                    K_s=0.05):
        """
        Fill self.sim.{density,r0,U0} from mappings if any of them is None.
        Does NOT overwrite fields that are already set.
        """
        if getattr(self.sim, "density", None) is None:
            self.sim.density = self.rho_N(alpha=alpha)
        if getattr(self.sim, "r0", None) is None:
            self.sim.r0 = self.r0_sigma(k=k)
        if getattr(self.sim, "U0", None) is None:
            self.sim.U0 = self.U0_from_gaussian(A=A, mu_c=mu_c, sigma_c=sigma_c,
                                                K_s=K_s)
    @classmethod
    def from_dict(cls, d):
        """
        Expected keys:
        {
            "id": "itr0",
            "exp_path": "path/to/curve.npy",
            "experimental": { ... ExperimentalParams ... },
            "simulation":   { ... SimulationParams ... }   # optional/partial
            "mapping": {                                  # optional overrides for auto-fill
            "alpha": 3.0,
            "k": 0.76,
            "A": 2.0, "mu_c": 100.0, "sigma_c": 10.0,
            "K_s": 0.05
            },
            "weight": 1.0,
            "out_dir": "Results/itr0"
        }
        """
        exp = ExperimentalParams(**d.get("experimental", {}))

        sim_dict = d.get("simulation", {})
        sim = SimulationParams(**sim_dict) if isinstance(sim_dict, dict) else SimulationParams()

        ds = cls(
            id=d["id"],
            exp_path=d["exp_path"],
            exp=exp,
            sim=sim,
            weight=d.get("weight", 1.0),
            out_dir=d.get("out_dir"),
            datatype=d.get("datatype", "sq"),
        )

        # Auto-fill any missing sim fields, allowing per-dataset overrides via "mapping"
        ds._autofill_sim_from_default(**d.get("mapping", {}))
        return ds
