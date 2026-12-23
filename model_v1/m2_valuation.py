"""
=============================================================================
MODUL 2 — Oceňovací engine (model_v1)
=============================================================================
Bakalářská práce: Analýza citlivosti SCR – Ondřej Kříž, IES FSV UK 2026/27

CO SE ZMĚNILO OPROTI PILOTU (`project_insight`) A PROČ:
  1. Výnosová křivka a problém nuly u záporných sazeb (`shift` / čl. 167 vs. Revize 2027):
     V pilotu byla jen plochá křivka 3,5 % a funkce `shift()` sazby uměle
     zastavovala na 0 %. V nové verzi používáme přesnou extrapolaci Smith–Wilson
     podle EIOPA (oficiální CZK LLP = 15 let dle EIOPA-BoS-26-198 str. 56,
     UFR = 3,45 %, alpha = 0,12; pro srovnání je k dispozici i EUR LLP = 20 let).
     Běžné posuny křivky (`shift()` a `shift_parallel()`) už sazby na nule
     nezastavují (`floor_zero=False`). Zákonné zastropování na 0 % zůstává
     jen tam, kde ho nařizuje stará regulace z roku 2015 (`ir_regime="sii_current"`),
     kterou v hypotéze H3 kritizujeme jako „past nízkých sazeb“. Nový režim
     `ir_regime="sii_review"` pak implementuje posunutý přístup z Revize 2027
     (Směrnice (EU) 2025/2, posun s = 125 bps), který už záporné sazby dovoluje.

  2. Mechanika endowmentu, pojistné placené předem a odkupné z rezervy V_t:
     Tarifní pojistné (`P_net`, `P_gross`) i průběžná matematická rezerva
     `V_0 ... V_N` se odvozují přímo z `tmr` principem ekvivalence (ověřeno
     proti Thieleho rekurenci s přesností ~1e-13). Pojistné a náklady se
     diskontují na začátku roku (t - 1), zatímco úmrtí, dožití a odkupné
     (`85 % * V_{elapsed+t}`) na konci roku (t).

  3. Dynamická riziková přirážka Cost-of-Capital (čl. 37–39 vs. Revize 2027):
     Místo zjednodušených 3 % z BEL model počítá dynamickou CoC Risk Margin
     z odtoku BEL: pro SII 2015 (`6,00 %, lambda = 1,00`) i pro Revizi 2027
     (`4,75 %, lambda = 0,975`).

  4. Spojité kompozitní portfolio aktiv (Bullet a Barbell):
     Odstranili jsme zaokrouhlování splatností na celé roky. Funkce
     `build_composite_portfolio()` díky tomu trefí přesně cílovou modifikovanou
     duraci D_A v intervalu [2, 24] let i přesnou tržní hodnotu MV.
=============================================================================
"""

from functools import lru_cache
from typing import List, Optional, Sequence, Union
import numpy as np
from m1_portfolio import Liability, Bond, DEFAULT_CREDIT_SPREADS


# ---------------------------------------------------------------------------
# ZÁKONNÉ TABULKY ÚROKOVÝCH ŠOKŮ EIOPA (Nařízení (EU) 2015/35, čl. 166 a 167)
# ---------------------------------------------------------------------------

EIOPA_IR_TENORS = np.array(
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 90],
    dtype=float,
)

# Článek 166 odst. 1: relativní šoky pro růst sazeb s_up(t)
EIOPA_IR_SHOCK_UP = np.array(
    [
        0.70, 0.70, 0.64, 0.59, 0.55,
        0.52, 0.49, 0.47, 0.44, 0.42,
        0.39, 0.37, 0.35, 0.34, 0.33,
        0.31, 0.30, 0.29, 0.27, 0.26,
        0.20,
    ],
    dtype=float,
)

# Článek 167 odst. 1: relativní šoky pro pokles sazeb s_down(t)
EIOPA_IR_SHOCK_DOWN = np.array(
    [
        0.75, 0.65, 0.56, 0.50, 0.46,
        0.42, 0.39, 0.36, 0.33, 0.31,
        0.30, 0.29, 0.28, 0.28, 0.27,
        0.28, 0.28, 0.28, 0.29, 0.29,
        0.20,
    ],
    dtype=float,
)

# Parametr posunutého úrokového přístupu z Revize Solvency II (Směrnice (EU) 2025/2,
# čl. 1 bod 35 / technická specifikace EIOPA-BoS-20/749).
# Posun s = 125 bps dovoluje stresovaným sazbám klesnout do záporu a odstraňuje
# „past nulového dna“ z čl. 167 odst. 2 původního nařízení z roku 2015.
SII_REVIEW_IR_SHIFT = 0.0125   # 125 bps (1,25 %) zákonný posun s

# Stylizovaná výchozí bezriziková swapová křivka CZK (roční složené nulové sazby).
# - Splatnosti a bod poslední likvidity (LLP):
#     * CZK: oficiální LLP = 15 let dle EIOPA RFR Technical Documentation
#       (EIOPA-BoS-26-198, str. 56; v modelu výchozí křivka pro všechny hlavní výsledky).
#     * EUR: srovnávací LLP = 20 let (použito v H2 pro test citlivosti na extrapolaci k UFR).
# - Úrovně sazeb (3,55 % až 3,80 %): reprezentativní stylizovaná výchozí křivka
#   odpovídající českému swapovému prostředí po normalizaci sazeb ČNB (mírně inverzní
#   krátký konec, pozvolna rostoucí dlouhý konec); nejde o snímek jediného obchodního dne,
#   protože práce zkoumá citlivost napříč úrokovými režimy (včetně nízkých sazeb 0,50 %).
# - Parametry extrapolace Smith–Wilson: UFR = 3,45 % (oficiální hodnota EIOPA pro CZK/EUR
#   pro roky 2024–2025) a rychlost konvergence alpha = 0,12 (typická kalibrace EIOPA
#   zajišťující konvergenci k UFR do 60 let s tolerancí <= 1 bp).
DEFAULT_CZK_LIQUID_TENORS_LLP15 = np.array([1, 2, 3, 5, 7, 10, 12, 15], dtype=float)
DEFAULT_CZK_LIQUID_RATES_LLP15 = np.array(
    [0.0380, 0.0365, 0.0358, 0.0355, 0.0358, 0.0365, 0.0368, 0.0372],
    dtype=float,
)
DEFAULT_EUR_LIQUID_TENORS_LLP20 = np.array([1, 2, 3, 5, 7, 10, 15, 20], dtype=float)
DEFAULT_EUR_LIQUID_RATES_LLP20 = np.array(
    [0.0380, 0.0365, 0.0358, 0.0355, 0.0358, 0.0365, 0.0372, 0.0375],
    dtype=float,
)
DEFAULT_CZK_LIQUID_TENORS = DEFAULT_CZK_LIQUID_TENORS_LLP15
DEFAULT_CZK_LIQUID_RATES = DEFAULT_CZK_LIQUID_RATES_LLP15


def eiopa_ir_shock_factor(
    tenor: Union[float, np.ndarray],
    direction: str = "UP",
) -> Union[float, np.ndarray]:
    """
    Vrátí zákonný relativní úrokový šok s_up(t) nebo s_down(t) podle
    Nařízení (EU) 2015/35, čl. 166 odst. 1 a čl. 167 odst. 1.

    Mezi uvedenými splatnostmi (včetně 20–90 let) interpoluje lineárně;
    pro t <= 1 rok drží konstantní hodnotu (0,70 UP / 0,75 DOWN) a pro t >= 90 let 0,20.
    """
    table = EIOPA_IR_SHOCK_UP if direction.upper() == "UP" else EIOPA_IR_SHOCK_DOWN
    if np.ndim(tenor) == 0:
        return float(np.interp(float(tenor), EIOPA_IR_TENORS, table))
    t_arr = np.asarray(tenor, dtype=float)
    return np.interp(t_arr, EIOPA_IR_TENORS, table)


# ---------------------------------------------------------------------------
# ENGINE BEZRIZIKOVÉ VÝNOSOVÉ KŘIVKY
# ---------------------------------------------------------------------------
# Přehled tříd v této sekci:
#   - _YieldCurveBase      : společná šablona (spot, diskontní faktor, forward, šoky)
#   - _EiopaShockedCurve   : zákonný šok UP/DOWN (čl. 166–167 nebo Revize 2027)
#   - _ParallelShiftedCurve: čistý paralelní posun celé křivky (pro DV01 a testy)
#   - FlatYieldCurve       : plochá křivka z pilotu (jen pro unit testy, ne v diplomce)
#   - SmithWilsonCurve     : hlavní produkční křivka dle metodiky EIOPA (Smith–Wilson)

class _YieldCurveBase:
    """Společné rozhraní a konstrukce šoků pro všechny typy výnosových křivek."""

    label: str = "Curve"

    def spot_rate(self, tenor: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        raise NotImplementedError

    def discount_factor(self, tenor: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        raise NotImplementedError

    def forward_rate(self, t: float, dt: float = 1.0) -> float:
        """Roční forwardová sazba na intervalu [t, t + dt]: (P(t)/P(t+dt))^(1/dt) - 1."""
        p1 = float(self.discount_factor(t))
        p2 = float(self.discount_factor(t + dt))
        return float((p1 / p2) ** (1.0 / dt) - 1.0)

    def shock_eiopa_up(
        self,
        label: Optional[str] = None,
        ir_regime: str = "sii_current",
    ) -> "_EiopaShockedCurve":
        """
        Vrátí křivku po regulatorním šoku UP: buď podle čl. 166 Nařízení 2015/35
        ('sii_current'), nebo posunutý přístup Revize 2027 ('sii_review').
        """
        if label is None:
            cache = getattr(self, "_cached_eiopa_up_map", None)
            if cache is None:
                cache = {}
                self._cached_eiopa_up_map = cache
            if ir_regime in cache:
                return cache[ir_regime]
            res = _EiopaShockedCurve(
                self, direction="UP", ir_regime=ir_regime,
                label=f"{self.label} [EIOPA UP/{ir_regime}]",
            )
            cache[ir_regime] = res
            return res
        return _EiopaShockedCurve(self, direction="UP", ir_regime=ir_regime, label=label)

    def shock_eiopa_down(
        self,
        label: Optional[str] = None,
        ir_regime: str = "sii_current",
    ) -> "_EiopaShockedCurve":
        """
        Vrátí křivku po regulatorním šoku DOWN: buď podle čl. 167 Nařízení 2015/35
        ('sii_current'), nebo posunutý přístup Revize 2027 ('sii_review').
        """
        if label is None:
            cache = getattr(self, "_cached_eiopa_down_map", None)
            if cache is None:
                cache = {}
                self._cached_eiopa_down_map = cache
            if ir_regime in cache:
                return cache[ir_regime]
            res = _EiopaShockedCurve(
                self, direction="DOWN", ir_regime=ir_regime,
                label=f"{self.label} [EIOPA DOWN/{ir_regime}]",
            )
            cache[ir_regime] = res
            return res
        return _EiopaShockedCurve(self, direction="DOWN", ir_regime=ir_regime, label=label)

    def shift_parallel(
        self,
        delta_bps: float,
        label: Optional[str] = None,
        floor_zero: bool = False,
    ) -> "_ParallelShiftedCurve":
        """Vrátí křivku posunutou paralelně ve spotových sazbách o delta_bps."""
        return _ParallelShiftedCurve(
            self,
            delta_bps=delta_bps,
            label=label or f"{self.label} ({delta_bps:+.1f}bps)",
            floor_zero=floor_zero,
        )


class _EiopaShockedCurve(_YieldCurveBase):
    """
    Regulatorně stresovaná výnosová křivka podle dvou zákonných režimů:
      1. `ir_regime == "sii_current"` — Nařízení Komise v přenesené pravomoci (EU) 2015/35,
         čl. 166 (šok UP, min. +100 bps) a čl. 167 (šok DOWN s nulovým dnem v odst. 2):
         - UP   : r_up(t)   = r(t) + max(r(t) * s_up(t), 0.01) pro r(t) >= 0; jinak r(t) + 0.01
         - DOWN : r_down(t) = max(0.0, r(t) * (1 - s_down(t))) pro r(t) > 0; jinak r(t)
      2. `ir_regime == "sii_review"` — Revize Solvency II 2027, Směrnice (EU) 2025/2
         (posunutý úrokový přístup, posun s = 125 bps, dovoluje záporné stresované sazby):
         - UP   : r_up(t)   = max((r(t) + s) * (1 + s_up(t)) - s, r(t) + 0.01)
         - DOWN : r_down(t) = (r(t) + s) * (1 - s_down(t)) - s  (pro r > -s, jinak r)
    """

    def __init__(
        self,
        base_curve: _YieldCurveBase,
        direction: str,
        label: str = "",
        ir_regime: str = "sii_current",
        shift_s: float = SII_REVIEW_IR_SHIFT,
    ):
        self.base_curve = base_curve
        self.direction = direction.upper()
        self.ir_regime = ir_regime
        self.shift_s = float(shift_s)
        if self.direction not in ("UP", "DOWN"):
            raise ValueError(f"direction must be 'UP' or 'DOWN', got {direction!r}")
        if self.ir_regime not in ("sii_current", "sii_review"):
            raise ValueError(f"ir_regime must be 'sii_current' or 'sii_review', got {ir_regime!r}")
        self.label = label or f"{base_curve.label} [EIOPA {self.direction}/{self.ir_regime}]"

    def spot_rate(self, tenor: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        r = self.base_curve.spot_rate(tenor)
        s = eiopa_ir_shock_factor(tenor, self.direction)
        sh = self.shift_s

        if np.ndim(tenor) == 0:
            r_f = float(r)
            s_f = float(s)
            if self.ir_regime == "sii_review":
                if self.direction == "UP":
                    return max((r_f + sh) * (1.0 + s_f) - sh, r_f + 0.01)
                return (r_f + sh) * (1.0 - s_f) - sh if r_f > -sh else r_f
            if self.direction == "UP":
                return r_f + max(r_f * s_f, 0.01) if r_f >= 0.0 else r_f + 0.01
            return max(0.0, r_f * (1.0 - s_f)) if r_f > 0.0 else r_f

        r_arr = np.asarray(r, dtype=float)
        s_arr = np.asarray(s, dtype=float)
        if self.ir_regime == "sii_review":
            if self.direction == "UP":
                return np.maximum((r_arr + sh) * (1.0 + s_arr) - sh, r_arr + 0.01)
            return np.where(r_arr > -sh, (r_arr + sh) * (1.0 - s_arr) - sh, r_arr)
        if self.direction == "UP":
            return np.where(r_arr >= 0.0, r_arr + np.maximum(r_arr * s_arr, 0.01), r_arr + 0.01)
        return np.where(r_arr > 0.0, np.maximum(0.0, r_arr * (1.0 - s_arr)), r_arr)

    def discount_factor(self, tenor: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        if np.ndim(tenor) == 0:
            t = float(tenor)
            if t <= 0.0:
                return 1.0
            return float((1.0 + self.spot_rate(t)) ** (-t))
        t_arr = np.asarray(tenor, dtype=float)
        pos = t_arr > 0.0
        out = np.ones_like(t_arr, dtype=float)
        if np.any(pos):
            r_pos = self.spot_rate(t_arr[pos])
            out[pos] = (1.0 + r_pos) ** (-t_arr[pos])
        return out


class _ParallelShiftedCurve(_YieldCurveBase):
    """Rovnoměrný paralelní posun spotových sazeb: r_shifted(t) = r_base(t) + delta."""

    def __init__(
        self,
        base_curve: _YieldCurveBase,
        delta_bps: float,
        label: str = "",
        floor_zero: bool = False,
    ):
        self.base_curve = base_curve
        self.delta = float(delta_bps) / 10_000.0
        self.floor_zero = floor_zero
        self.label = label or f"{base_curve.label} ({delta_bps:+.1f}bps)"

    def spot_rate(self, tenor: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        r = self.base_curve.spot_rate(tenor) + self.delta
        if self.floor_zero:
            if np.ndim(tenor) == 0:
                return float(max(r, 0.0))
            return np.maximum(r, 0.0)
        return float(r) if np.ndim(tenor) == 0 else r

    def discount_factor(self, tenor: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        if np.ndim(tenor) == 0:
            t = float(tenor)
            if t <= 0.0:
                return 1.0
            return float((1.0 + self.spot_rate(t)) ** (-t))
        t_arr = np.asarray(tenor, dtype=float)
        pos = t_arr > 0.0
        out = np.ones_like(t_arr, dtype=float)
        if np.any(pos):
            r_pos = self.spot_rate(t_arr[pos])
            out[pos] = (1.0 + r_pos) ** (-t_arr[pos])
        return out


class FlatYieldCurve(_YieldCurveBase):
    """
    Plochá bezriziková křivka (zachována jen pro unit testy a srovnání s pilotem).
    Podporuje skalární i vektorové splatnosti (NumPy).
    """

    def __init__(self, rate: float, label: str = "Base"):
        self.rate = float(rate)
        self.label = label

    def spot_rate(self, tenor: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        if np.ndim(tenor) == 0:
            return self.rate
        return np.full(np.shape(tenor), self.rate, dtype=float)

    def discount_factor(self, tenor: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """df(t) = 1 / (1 + r)^t (equals 1.0 for t <= 0)."""
        if np.ndim(tenor) == 0:
            t = float(tenor)
            if t <= 0.0:
                return 1.0
            return float((1.0 + self.rate) ** (-t))
        t_arr = np.asarray(tenor, dtype=float)
        return np.where(t_arr <= 0.0, 1.0, (1.0 + self.rate) ** (-t_arr))

    def shift(
        self,
        delta_bps: float,
        label: Optional[str] = None,
        floor_zero: bool = True,
    ) -> "FlatYieldCurve":
        """
        Vrátí paralelně posunutou kopii ploché křivky z pilotu.

        Poznámka k nulovému dnu: tahle třída zůstává jen pro zpětnou kompatibilitu
        s testy z pilotu. Produkční `SmithWilsonCurve.shift()` má výchozí
        `floor_zero=False` (dovoluje záporné sazby) a zákonná nula platí jen
        v režimu `ir_regime="sii_current"` podle čl. 167 odst. 2.
        """
        new_rate = self.rate + delta_bps / 10_000.0
        if floor_zero:
            new_rate = max(new_rate, 0.0)
        return FlatYieldCurve(
            rate=new_rate,
            label=label or f"{self.label}{delta_bps:+.0f}bps",
        )


class SmithWilsonCurve(_YieldCurveBase):
    """
    Přesná bezriziková výnosová křivka Smith–Wilson podle metodiky EIOPA.

    Zdroj metodiky:
      EIOPA (2024/2026), Technical Documentation of the Methodology to Derive EIOPA's
      Risk-Free Interest Rate Term Structures (sekce 7 — Smith–Wilson extrapolace;
      EIOPA-BoS-26-198, str. 56 pro CZK LLP = 15 let a UFR = 3,45 %).

    Princip:
      Do bodu poslední likvidity (LLP) přesně proloží likvidní roční nulové sazby
      a za LLP křivku hladce extrapoluje k dlouhodobé forwardové sazbě (UFR)
      rychlostí konvergence `alpha`.

    Matematický zápis:
      omega      = ln(1 + ufr)
      p_j        = (1 + r_liq_j + va)^(-u_j)     (VA dle čl. 77d se přičítá před extrapolací)
      mu_j       = exp(-omega * u_j)
      W(t, u_j)  = exp(-omega * (t + u_j)) * [alpha * min(t, u_j)
                     - exp(-alpha * max(t, u_j)) * sinh(alpha * min(t, u_j))]
      W * zeta   = p - mu
      P(t)       = exp(-omega * t) + W(t, u) @ zeta
      r(t)       = P(t)^(-1/t) - 1
    """

    def __init__(
        self,
        liquid_tenors: Sequence[float] = DEFAULT_CZK_LIQUID_TENORS_LLP15,
        liquid_rates: Sequence[float] = DEFAULT_CZK_LIQUID_RATES_LLP15,
        ufr: float = 0.0345,
        alpha: float = 0.12,
        va_bps: float = 0.0,
        label: str = "Smith-Wilson CZK Base (LLP=15)",
    ):
        u = np.asarray(liquid_tenors, dtype=float)
        r = np.asarray(liquid_rates, dtype=float)
        if u.ndim != 1 or r.ndim != 1 or u.shape != r.shape or u.size == 0:
            raise ValueError("liquid_tenors and liquid_rates must be non-empty 1D sequences of equal length.")
        if np.any(u <= 0.0):
            raise ValueError("All liquid_tenors must be strictly positive.")
        if alpha <= 0.0:
            raise ValueError("Convergence speed alpha must be strictly positive.")

        self.liquid_tenors = u.copy()
        self.liquid_rates = r.copy()
        self.llp = float(np.max(u))
        self.ufr = float(ufr)
        self.alpha = float(alpha)
        self.va_bps = float(va_bps)
        self.va = self.va_bps / 10_000.0
        self.omega = float(np.log(1.0 + self.ufr))
        self.label = label

        # Cílové ceny bezkupónových dluhopisů na likvidních splatnostech (VA se přičítá před extrapolací)
        p = (1.0 + self.liquid_rates + self.va) ** (-self.liquid_tenors)
        mu = np.exp(-self.omega * self.liquid_tenors)
        W_uu = self._wilson_matrix(self.liquid_tenors)
        self.zeta = np.linalg.solve(W_uu, p - mu)

        # Předvýpočet exp(-omega * u) * zeta pro rychlé vyhodnocování křivky
        self._exp_neg_wu_zeta = np.exp(-self.omega * self.liquid_tenors) * self.zeta

    def _shock_eiopa_with_va(
        self,
        direction: str,
        label: Optional[str] = None,
        ir_regime: str = "sii_current",
    ) -> "SmithWilsonCurve":
        """
        Čl. 77d + čl. 166–167 / Revize 2027: zákonný šok se aplikuje POUZE na
        základní bezrizikové sazby (`va_bps = 0`), přirážka VA zůstává zafixovaná
        a přičte se zpět až před extrapolací Smith–Wilson.
        """
        s = eiopa_ir_shock_factor(self.liquid_tenors, direction)
        r_b = self.liquid_rates
        sh = SII_REVIEW_IR_SHIFT
        if ir_regime == "sii_review":
            if direction == "UP":
                r_shocked_basic = np.maximum((r_b + sh) * (1.0 + s) - sh, r_b + 0.01)
            else:
                r_shocked_basic = np.where(r_b > -sh, (r_b + sh) * (1.0 - s) - sh, r_b)
        elif ir_regime == "sii_current":
            if direction == "UP":
                r_shocked_basic = np.where(r_b >= 0.0, r_b + np.maximum(r_b * s, 0.01), r_b + 0.01)
            else:
                r_shocked_basic = np.where(r_b > 0.0, np.maximum(0.0, r_b * (1.0 - s)), r_b)
        else:
            raise ValueError(f"Unknown ir_regime={ir_regime!r}")

        return SmithWilsonCurve(
            liquid_tenors=self.liquid_tenors,
            liquid_rates=r_shocked_basic,
            ufr=self.ufr,
            alpha=self.alpha,
            va_bps=self.va_bps,
            label=label or f"{self.label} [EIOPA {direction}/{ir_regime}, fixed VA]",
        )

    def shock_eiopa_up(
        self,
        label: Optional[str] = None,
        ir_regime: str = "sii_current",
    ) -> "_YieldCurveBase":
        """Šok UP dle čl. 166 nebo Revize 2027 (při va_bps != 0 drží VA fixní dle čl. 77d)."""
        if abs(self.va_bps) < 1e-12:
            return super().shock_eiopa_up(label=label, ir_regime=ir_regime)
        if label is None:
            cache = getattr(self, "_cached_eiopa_up_va_map", None)
            if cache is None:
                cache = {}
                self._cached_eiopa_up_va_map = cache
            if ir_regime in cache:
                return cache[ir_regime]
            res = self._shock_eiopa_with_va("UP", ir_regime=ir_regime)
            cache[ir_regime] = res
            return res
        return self._shock_eiopa_with_va("UP", label=label, ir_regime=ir_regime)

    def shock_eiopa_down(
        self,
        label: Optional[str] = None,
        ir_regime: str = "sii_current",
    ) -> "_YieldCurveBase":
        """Šok DOWN dle čl. 167 nebo Revize 2027 (při va_bps != 0 drží VA fixní dle čl. 77d)."""
        if abs(self.va_bps) < 1e-12:
            return super().shock_eiopa_down(label=label, ir_regime=ir_regime)
        if label is None:
            cache = getattr(self, "_cached_eiopa_down_va_map", None)
            if cache is None:
                cache = {}
                self._cached_eiopa_down_va_map = cache
            if ir_regime in cache:
                return cache[ir_regime]
            res = self._shock_eiopa_with_va("DOWN", ir_regime=ir_regime)
            cache[ir_regime] = res
            return res
        return self._shock_eiopa_with_va("DOWN", label=label, ir_regime=ir_regime)

    def _wilson_matrix(self, t_arr: np.ndarray) -> np.ndarray:
        """
        Spočítá přesnou Wilsonovu jádrovou matici W(t, u_j).
        Používá algebraicky totožný, numericky stabilní tvar bez přetečení:
          exp(-alpha * max(t, u)) * sinh(alpha * min(t, u))
            = 0.5 * (exp(-alpha * |t - u|) - exp(-alpha * (t + u))).
        """
        t_col = t_arr[:, None]
        u_row = self.liquid_tenors[None, :]
        t_min = np.minimum(t_col, u_row)
        t_sum = t_col + u_row
        t_diff = np.abs(t_col - u_row)
        heart = self.alpha * t_min - 0.5 * (
            np.exp(-self.alpha * t_diff) - np.exp(-self.alpha * t_sum)
        )
        return np.exp(-self.omega * t_sum) * heart

    def discount_factor(self, tenor: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Vrátí přesný diskontní faktor Smith–Wilson P(t) pro skalár či pole t >= 0."""
        if np.ndim(tenor) == 0:
            t = float(tenor)
            if t <= 0.0:
                return 1.0
            u = self.liquid_tenors
            t_min = np.minimum(t, u)
            heart = self.alpha * t_min - 0.5 * (
                np.exp(-self.alpha * np.abs(t - u)) - np.exp(-self.alpha * (t + u))
            )
            return float(np.exp(-self.omega * t) * (1.0 + float(np.dot(heart, self._exp_neg_wu_zeta))))

        t_arr = np.asarray(tenor, dtype=float)
        pos = t_arr > 0.0
        out = np.ones_like(t_arr, dtype=float)
        if np.any(pos):
            tp = t_arr[pos]
            out[pos] = np.exp(-self.omega * tp) + self._wilson_matrix(tp) @ self.zeta
        return out

    def spot_rate(self, tenor: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Vrátí roční složenou nulovou spotovou sazbu r(t) = P(t)^(-1/t) - 1."""
        if np.ndim(tenor) == 0:
            t = float(tenor)
            if t <= 0.0:
                t = 1e-6
            p = float(self.discount_factor(t))
            return float(p ** (-1.0 / t) - 1.0)

        t_arr = np.asarray(tenor, dtype=float)
        t_safe = np.where(t_arr > 0.0, t_arr, 1e-6)
        p_arr = self.discount_factor(t_safe)
        return p_arr ** (-1.0 / t_safe) - 1.0

    def shift_liquid_rates(
        self,
        delta_bps: Union[float, Sequence[float], np.ndarray],
        label: Optional[str] = None,
    ) -> "SmithWilsonCurve":
        """
        Přefituje křivku Smith–Wilson na posunuté likvidní sazby při zachování UFR,
        alpha a VA. Přijímá skalár (paralelní posun likvidní části) i vektor
        odpovídající `liquid_tenors` (např. PCA Twist / Butterfly šoky).
        """
        delta_arr = np.asarray(delta_bps, dtype=float) / 10_000.0
        new_rates = self.liquid_rates + delta_arr
        if label is None:
            if delta_arr.ndim == 0:
                label = f"{self.label} (liq {float(delta_bps):+.0f}bps)"
            else:
                label = f"{self.label} (custom liq shift)"
        return SmithWilsonCurve(
            liquid_tenors=self.liquid_tenors,
            liquid_rates=new_rates,
            ufr=self.ufr,
            alpha=self.alpha,
            va_bps=self.va_bps,
            label=label,
        )

    def shift(self, delta_bps: float, label: Optional[str] = None) -> "_ParallelShiftedCurve":
        """
        Rovnoměrný paralelní posun spotové křivky (pro přesnou citlivost DV01 a duraci).
        Výslovně používá `floor_zero=False`, takže sazby nejsou uměle zastavovány na nule.
        """
        return self.shift_parallel(delta_bps, label=label, floor_zero=False)


def czk_rfr_curve(
    llp: int = 15,
    ufr: float = 0.0345,
    alpha: float = 0.12,
    va_bps: float = 0.0,
    liquid_rates: Optional[Sequence[float]] = None,
    label: Optional[str] = None,
) -> SmithWilsonCurve:
    """
    Sestaví přednastavenou bezrizikovou křivku Smith–Wilson:
      - llp = 15: oficiální CZK bod poslední likvidity ([1,2,3,5,7,10,12,15] let, EIOPA-BoS-26-198 str. 56)
      - llp = 20: srovnávací EUR bod poslední likvidity ([1,2,3,5,7,10,15,20] let) pro test citlivosti UFR
    """
    if llp == 15:
        tenors = DEFAULT_CZK_LIQUID_TENORS_LLP15
        rates = DEFAULT_CZK_LIQUID_RATES_LLP15 if liquid_rates is None else liquid_rates
        default_label = "Smith-Wilson CZK Base (LLP=15)"
    elif llp == 20:
        tenors = DEFAULT_EUR_LIQUID_TENORS_LLP20
        rates = DEFAULT_EUR_LIQUID_RATES_LLP20 if liquid_rates is None else liquid_rates
        default_label = "Smith-Wilson EUR Benchmark (LLP=20)"
    else:
        raise ValueError(f"Unsupported preset llp={llp!r}; expected 15 or 20.")

    return SmithWilsonCurve(
        liquid_tenors=tenors,
        liquid_rates=rates,
        ufr=ufr,
        alpha=alpha,
        va_bps=va_bps,
        label=label or default_label,
    )


# ---------------------------------------------------------------------------
# ÚMRTNOSTNÍ TABULKA (Makeham–Gompertz)
# ---------------------------------------------------------------------------
# Literatura: Dickson, Hardy & Waters (2020), kap. 2 a 3.

_MA = 0.0007     # Složka náhodných (úrazových) úmrtí
_MB = 0.000022   # Gompertzův základ
_MC = 1.099      # Gompertzův růstový faktor (zdvojnásobení cca každých 7,26 let)


def _qx(age: int, loading: float = 1.0) -> float:
    """Roční pravděpodobnost úmrtí q_x v celočíselném věku x."""
    mu_x = _MA + _MB * (_MC ** age)
    mu_x1 = _MA + _MB * (_MC ** (age + 1))
    q = 1.0 - np.exp(-(mu_x + mu_x1) / 2.0)
    return float(np.clip(q * loading, 0.0, 1.0))


def _qx_vec(ages: np.ndarray, loading: float = 1.0) -> np.ndarray:
    """Vektorizované roční pravděpodobnosti úmrtí q_x pro pole věků."""
    ages_f = np.asarray(ages, dtype=float)
    mu_x = _MA + _MB * (_MC ** ages_f)
    mu_x1 = _MA + _MB * (_MC ** (ages_f + 1.0))
    q = 1.0 - np.exp(-0.5 * (mu_x + mu_x1))
    return np.clip(q * loading, 0.0, 1.0)


# ---------------------------------------------------------------------------
# PRINCIP EKVIVALENCE: TARIFNÍ POJISTNÉ A PROSPEKTIVNÍ REZERVA V_t
# ---------------------------------------------------------------------------
# Princip ekvivalence určuje tarifní pojistné v okamžiku sjednání smlouvy tak,
# aby se současná hodnota všech očekávaných pojistných rovnala současné hodnotě
# očekávaných výplat (úmrtí + dožití), obojí diskontováno garantovanou sazbou TMR.
#
# Oproti pilotu (`project_insight`), kde bylo pojistné zadané ručně a odkupné
# činilo fixně 80 % pojistné částky, to řeší dvě věci najednou:
#   1. Při změně TMR se pojistné automaticky přepočítá (vyšší TMR = nižší pojistné,
#      protože větší část výplaty má pokrýt slíbené úročení -> vyšší citlivost na sazby).
#   2. Z téže rekurence vychází průběžná matematická rezerva V_t (od V_0 = 0 až po
#      V_N = SA), z níž se při stornu vyplácí 85 % odkupného (reakce na bod XI).
#
# Literatura: Dickson, Hardy & Waters (2020), Actuarial Mathematics for Life
# Contingent Risks, kap. 6–7 (Thieleho rovnice ověřena v testech na ~1e-13).
# Nákladové přirážky (shodné pro tarif i projekci BEL; hrazeny na začátku roku):

EXPENSE_PCT = 0.05      # 5 % z hrubého pojistného
EXPENSE_FIX = 0.50      # 500 CZK na aktivní smlouvu ročně (v tis. CZK)


@lru_cache(maxsize=4096)
def _tariff_and_reserves_cached(x0: int, n: int, tmr: float, sa: float) -> tuple:
    """
    Spočítá čisté a hrubé tarifní pojistné a celý vektor prospektivních rezerv V[0..N]
    v jediné zpětné rekurenci O(N) (splňuje Thieleho rovnici s přesností ~1e-13).
    """
    v = 1.0 / (1.0 + tmr)
    q = _qx_vec(np.arange(x0, x0 + n, dtype=float))
    p = 1.0 - q

    A = np.empty(n + 1, dtype=float)
    ae = np.empty(n + 1, dtype=float)
    A[n] = 1.0
    ae[n] = 0.0
    for s in range(n - 1, -1, -1):
        A[s] = v * (q[s] + p[s] * A[s + 1])
        ae[s] = 1.0 + v * p[s] * ae[s + 1]

    p_net = float(sa * A[0] / ae[0])
    p_gross = float((p_net + EXPENSE_FIX) / (1.0 - EXPENSE_PCT))
    V = sa * A - p_net * ae
    V[0] = 0.0
    V[n] = float(sa)
    V.setflags(write=False)
    return p_net, p_gross, V


def _contract_dims(liab: Liability) -> tuple:
    """Vrátí dvojici (vstupní věk x0, původní pojistná doba N)."""
    return liab.age - liab.elapsed_years, liab.elapsed_years + liab.remaining_term


def compute_tariff_premium(liab: Liability) -> dict:
    """
    Čisté a hrubé roční tarifní pojistné z principu ekvivalence při `liab.tmr`.

        P_net   = SA * A_{x0:N|} / ae_{x0:N|}
        P_gross = (P_net + EXPENSE_FIX) / (1 - EXPENSE_PCT)
    """
    x0, N = _contract_dims(liab)
    p_net, p_gross, _ = _tariff_and_reserves_cached(x0, N, float(liab.tmr), float(liab.sum_assured))
    return {"net_premium": p_net, "gross_premium": p_gross}


def compute_technical_reserve(liab: Liability, policy_year_s: int) -> float:
    """
    Prospektivní čistá matematická rezerva na smlouvu v pojistném roce s (0..N):

        V_s = SA * A_{x0+s:N-s|} - P_net * ae_{x0+s:N-s|},    V_N = SA
    """
    x0, N = _contract_dims(liab)
    s = int(policy_year_s)
    if s <= 0:
        return 0.0
    if s >= N:
        return float(liab.sum_assured)
    _, _, V = _tariff_and_reserves_cached(x0, N, float(liab.tmr), float(liab.sum_assured))
    return float(V[s])


@lru_cache(maxsize=4096)
def _project_liability_cashflows_cached(
    age: int,
    elapsed_years: int,
    remaining_term: int,
    tmr: float,
    sum_assured: float,
    lapse_rate: float,
    surrender_rate: float,
    num_policies: int,
    annual_premium_override: Optional[float],
) -> dict:
    """
    Nediskontovaná projekce peněžních toků pasiv nezávislá na výnosové křivce (NumPy).
    Výsledek je cachován pro zrychlení výpočtu 3D mřížky a Monte Carlo simulací.
    """
    T = int(remaining_term)
    x0 = int(age - elapsed_years)
    N = int(elapsed_years + T)

    p_net, p_gross, V = _tariff_and_reserves_cached(x0, N, tmr, sum_assured)
    prem = float(annual_premium_override) if annual_premium_override is not None else p_gross

    ages = np.arange(age, age + T, dtype=float)
    q = _qx_vec(ages)
    surv_step = (1.0 - q) * (1.0 - lapse_rate)

    # Aktivní smlouvy na začátku každého roku projekce t = 1..T
    active = np.empty(T, dtype=float)
    active[0] = float(num_policies)
    if T > 1:
        active[1:] = float(num_policies) * np.cumprod(surv_step[:-1])

    deaths = active * q
    lapses = (active - deaths) * lapse_rate
    survivors = np.maximum(active - deaths - lapses, 0.0)

    # Toky na začátku roku (čas t - 1 = 0 .. T - 1): pojistné a náklady
    premiums = active * prem
    expenses = active * (prem * EXPENSE_PCT + EXPENSE_FIX)
    cf_start = expenses - premiums

    # Toky na konci roku (čas t = 1 .. T): úmrtí, odkupné z rezervy V_t a dožití
    reserves_end = V[elapsed_years + 1 : elapsed_years + T + 1]
    death_claims = deaths * sum_assured
    lapse_payouts = lapses * surrender_rate * reserves_end
    maturity = np.zeros(T, dtype=float)
    maturity[-1] = survivors[-1] * sum_assured
    cf_end = death_claims + lapse_payouts + maturity

    t_start = np.arange(0, T, dtype=float)
    t_end = np.arange(1, T + 1, dtype=float)

    for arr in (
        active, premiums, expenses, death_claims, lapse_payouts, maturity,
        reserves_end, cf_start, cf_end, t_start, t_end,
    ):
        arr.setflags(write=False)

    return {
        "t_start": t_start,
        "t_end": t_end,
        "active": active,
        "premiums": premiums,
        "expenses": expenses,
        "death_claims": death_claims,
        "lapse_payouts": lapse_payouts,
        "maturity": maturity,
        "reserves_end": reserves_end,
        "cf_start": cf_start,
        "cf_end": cf_end,
        "p_net": p_net,
        "p_gross": prem,
        "v_initial": float(V[elapsed_years]),
    }


def project_liability_cashflows(liab: Liability) -> dict:
    """Vrátí cachovaná pole nediskontovaných peněžních toků pro kmen `liab`."""
    return _project_liability_cashflows_cached(
        int(liab.age),
        int(liab.elapsed_years),
        int(liab.remaining_term),
        float(liab.tmr),
        float(liab.sum_assured),
        float(liab.lapse_rate),
        float(liab.surrender_rate),
        int(liab.num_policies),
        None if liab.annual_premium is None else float(liab.annual_premium),
    )


# ---------------------------------------------------------------------------
# OCENĚNÍ PASIV (Nejlepší odhad závazků — Best Estimate Liability, BEL)
# ---------------------------------------------------------------------------
# Oproti pilotu (`project_insight`) jsou peněžní toky správně časově rozlišené
# (připomínka č. VII): pojistné a náklady na začátku roku (t - 1), zatímco úmrtí,
# odkupné z rezervy V_t a dožití na konci roku (t).
#
# Výstupem je vedle samotného BEL i:
#   - `bel_runoff`   : profil zbývajícího BEL_t v budoucích letech (vstup pro CoC RM),
#   - `mod_duration` : v základu ~18,03 roku (delší než 15 let do splatnosti, protože
#                      budoucí inkasa pojistného působí jako úroková páka),
#   - `dv01`         : změna BEL v KCZK při paralelním posunu sazeb o 1 bp.

class LiabilityValuation:
    """
    Projektuje a diskontuje peněžní toky běžícího kmene kapitálového životního pojištění.

    Časování toků (rok t = 1 ... T):
      Začátek roku (t-1): pojistné (příjem) a náklady (5 % z hrubého pojistného + fix)
      Konec roku   (t)  : výplaty při úmrtí (SA), odkupné (surrender_rate * V_{elapsed+t}),
                          výplata při dožití v čase t = T (přeživší * SA)

    BEL = sum_t [ CF_start_t * df(t-1) + CF_end_t * df(t) ]
    """

    EXPENSE_PCT = EXPENSE_PCT
    EXPENSE_FIX = EXPENSE_FIX

    def __init__(self, curve: _YieldCurveBase):
        self.curve = curve

    def value(self, liab: Liability, include_schedule: bool = True) -> dict:
        """
        Spočítá BEL, profil odtoku BEL_t, přesnou Macaulayovu a modifikovanou duraci,
        DV01, tarifní metriky a (volitelně) roční tabulku peněžních toků.
        """
        proj = project_liability_cashflows(liab)
        t_start = proj["t_start"]
        t_end = proj["t_end"]
        cf_start = proj["cf_start"]
        cf_end = proj["cf_end"]
        T = t_end.size

        # Vektorové vyhodnocení křivky v t = 1..T dá df_end i df_start
        r_end = np.asarray(self.curve.spot_rate(t_end), dtype=float)
        df_end = np.asarray(self.curve.discount_factor(t_end), dtype=float)

        df_start = np.empty(T, dtype=float)
        df_start[0] = 1.0
        if T > 1:
            df_start[1:] = df_end[:-1]

        r_start = np.empty(T, dtype=float)
        r_start[0] = 0.0
        if T > 1:
            r_start[1:] = r_end[:-1]

        pv_start = cf_start * df_start
        pv_end = cf_end * df_end
        pv_net = pv_start + pv_end
        bel = float(np.sum(pv_net))

        # Prospektivní profil BEL_t zbývající na začátku každého roku t = 0..T-1
        tail_pv = np.cumsum(pv_net[::-1])[::-1]
        bel_runoff = tail_pv / df_start

        # Macaulayova a modifikovaná durace
        pv_weighted_sum = float(np.sum(t_start * pv_start + t_end * pv_end))
        mod_weighted_sum = float(
            np.sum(t_start * pv_start / (1.0 + r_start) + t_end * pv_end / (1.0 + r_end))
        )
        ok = abs(bel) > 1e-9
        duration = (pv_weighted_sum / bel) if ok else 0.0
        mod_duration = (mod_weighted_sum / bel) if ok else 0.0
        dv01 = mod_weighted_sum * 1e-4

        rows = None
        if include_schedule:
            active = proj["active"]
            premiums = proj["premiums"]
            expenses = proj["expenses"]
            death_claims = proj["death_claims"]
            maturity = proj["maturity"]
            lapse_payouts = proj["lapse_payouts"]
            reserves_end = proj["reserves_end"]
            net_cf = cf_start + cf_end
            rows = [
                {
                    "year":            i + 1,
                    "active":          round(float(active[i])),
                    "premiums":        float(premiums[i]),
                    "expenses":        float(expenses[i]),
                    "death_claims":    float(death_claims[i]),
                    "maturity":        float(maturity[i]),
                    "lapse_payouts":   float(lapse_payouts[i]),
                    "reserve_per_pol": float(reserves_end[i]),
                    "net_cf":          float(net_cf[i]),
                    "df_start":        float(df_start[i]),
                    "df_end":          float(df_end[i]),
                    "pv_start":        float(pv_start[i]),
                    "pv_end":          float(pv_end[i]),
                    "pv_net_cf":       float(pv_net[i]),
                    "bel_t":           float(bel_runoff[i]),
                }
                for i in range(T)
            ]

        return {
            "bel":                        bel,
            "bel_runoff":                 bel_runoff,
            "duration":                   duration,
            "mod_duration":               mod_duration,
            "dv01":                       dv01,
            "annual_premium_gross":       proj["p_gross"],
            "annual_premium_net":         proj["p_net"],
            "initial_reserve_per_policy": proj["v_initial"],
            "cf_schedule":                rows,
        }


# ---------------------------------------------------------------------------
# DYNAMICKÁ RIZIKOVÁ PŘIRÁŽKA COST-OF-CAPITAL (čl. 37–39 a Revize 2027)
# ---------------------------------------------------------------------------
# Oproti zjednodušenému odhadu z pilotu (fixní 3 % z BEL) model počítá dynamickou
# rizikovou přirážku metodou Cost-of-Capital z očekávaného odtoku BEL (EIOPA Level 2):
#   - `sii_current` (2015, čl. 39 Nařízení 2015/35): CoC = 6,00 %, lambda = 1,00.
#   - `sii_review`  (Revize 2027, Směrnice 2025/2): CoC = 4,75 %, lambda = 0,975^t.
#
# Proč je dynamická RM klíčová pro hypotézy H3 a H4:
#   Protože se budoucí náklady kapitálu diskontují výnosovou křivkou df(t + 1),
#   při poklesu sazeb (např. na 0,50 %) RM silně roste (+69,4 %) a ukrajuje vlastní
#   zdroje pojišťovny — tento procyklický efekt plochý 3% odhad vůbec nezachycoval.
#
# Kalibrace `DEFAULT_SCR_NH_RATIO = 0.025`:
#   Podíl počátečního nezajistitelného upisovacího a operačního rizika (SCR_nh,0 / BEL_0)
#   pro klasický běžící endowment bez investičních opcí (v normálních sazbách dává
#   realistickou výslednou RM kolem 2,5–2,6 % BEL).

RISK_MARGIN_PCT = 0.03       # Zjednodušený odhad z pilotu: 3 % z |BEL|
DEFAULT_SCR_NH_RATIO = 0.025  # Poměr nezajistitelného upisovacího + op. rizika SCR_nh,0 / BEL_0

RM_REGIMES = {
    "sii_current": {"coc_rate": 0.0600, "lam": 1.000},  # Nařízení (EU) 2015/35, čl. 39
    "sii_review":  {"coc_rate": 0.0475, "lam": 0.975},  # Revize 2027, Směrnice (EU) 2025/2
}


def compute_risk_margin(
    bel_runoff: Union[np.ndarray, float],
    curve: _YieldCurveBase,
    method: str = "coc",
    rm_regime: str = "sii_current",
    scr_nh_0: Optional[float] = None,
    scr_nh_ratio: float = DEFAULT_SCR_NH_RATIO,
    coc_rate: Optional[float] = None,
    lam: Optional[float] = None,
) -> float:
    """
    Spočítá rizikovou přirážku (Risk Margin) metodou Cost-of-Capital podle odtoku BEL
    (čl. 37–39 / Revize 2027), případně zjednodušený plochý odhad z pilotu.

    Vzorec CoC:
      RM = coc_rate * sum_{t=0}^{T-1} [ lam^t * SCR_nh,0 * (max(0, BEL_t) / max(1e-9, BEL_0))
                                        * df(t + 1) ]
    """
    if method == "flat":
        bel_0 = float(bel_runoff[0]) if np.ndim(bel_runoff) > 0 else float(bel_runoff)
        return RISK_MARGIN_PCT * abs(bel_0)

    if method != "coc":
        raise ValueError(f"Unknown Risk Margin method: {method!r} (expected 'coc' or 'flat')")

    if rm_regime not in RM_REGIMES:
        raise ValueError(f"Unknown rm_regime: {rm_regime!r} (expected one of {list(RM_REGIMES)})")

    cfg = RM_REGIMES[rm_regime]
    c_rate = cfg["coc_rate"] if coc_rate is None else float(coc_rate)
    l_decay = cfg["lam"] if lam is None else float(lam)

    bel_vec = np.asarray(bel_runoff, dtype=float)
    if bel_vec.ndim == 0:
        bel_vec = np.array([float(bel_vec)], dtype=float)

    bel_0 = float(bel_vec[0])
    if bel_0 <= 1e-9:
        return 0.0

    # 1. Počáteční nezajistitelný kapitálový požadavek v roce t = 0 (upisovací + operační riziko)
    scr0 = float(scr_nh_0) if scr_nh_0 is not None else float(scr_nh_ratio) * bel_0
    T = bel_vec.size
    t_idx = np.arange(0, T, dtype=float)

    # 2. Diskontní faktory na konec každého roku (t + 1): nižší sazby -> vyšší df_end -> vyšší RM
    df_end = np.asarray(curve.discount_factor(t_idx + 1.0), dtype=float)

    # 3. Proporcionální odtok budoucího SCR_nh(t) podle zbývajícího BEL_t (zjednodušení EIOPA Level 2)
    weights = np.maximum(0.0, bel_vec) / max(1e-9, bel_0)

    # 4. Časový rozpadový faktor lambda^t: SII 2015 má 1,00 (bez tlumení), Revize 2027 má 0,975^t
    decay = (l_decay ** t_idx) if l_decay != 1.0 else 1.0

    # 5. Současná hodnota ročních nákladů kapitálu (CoC = 6,00 % nebo 4,75 %) po celou dobu dožití kmene
    return float(c_rate * scr0 * np.sum(decay * weights * df_end))


# ---------------------------------------------------------------------------
# SPOJITÉ OCENĚNÍ AKTIV A GENERÁTOR KOMPOZITNÍHO PORTFOLIA
# ---------------------------------------------------------------------------

class AssetValuation:
    """
    Bezesstavový oceňovací engine dluhopisů se spojitou splatností.
    Diskontuje peněžní toky bezrizikovou spotovou sazbou r_f(t) + kreditním spreadem s.

    Zpracování splatností (bez zaokrouhlování na celé roky):
      - Bezkupónové dluhopisy (coupon_rate == 0): přesná spojitá splatnost T > 0.
      - Kupónové dluhopisy s T <= 1: jednorázová platba v přesném čase T.
      - Kupónové dluhopisy s celočíselnou splatností T >= 1: roční kupóny t = 1..T.
      - Kupónové dluhopisy s neceločíselným T > 1: hladká konvexní kombinace
        sousedních celých splatností floor(T) a ceil(T) pro monotonii a konzistentní duraci.
    """

    def __init__(self, curve: _YieldCurveBase):
        self.curve = curve

    def _integer_coupon_metrics(self, F: float, c: float, T_int: int, s: float) -> tuple:
        """Vektorový výpočet (pv, mac_weighted, mod_weighted) pro celočíselný kupónový dluhopis."""
        t = np.arange(1, T_int + 1, dtype=float)
        cf = np.full(T_int, c * F, dtype=float)
        cf[-1] += F
        r = np.asarray(self.curve.spot_rate(t), dtype=float)
        y = r + s
        pv_vec = cf * (1.0 + y) ** (-t)
        pv = float(np.sum(pv_vec))
        mac_w = float(np.sum(t * pv_vec))
        mod_w = float(np.sum(t * pv_vec / (1.0 + y)))
        return pv, mac_w, mod_w

    def bond_metrics(self, bond: Bond) -> dict:
        """
        Spočítá přesnou tržní hodnotu, dirty cenu, Macaulayovu a modifikovanou duraci
        a DV01 (KCZK/bp) bez jakékoli mutace objektu `bond`.
        """
        F = float(bond.face_value)
        c = float(bond.coupon_rate)
        T = float(bond.maturity_years)
        s = float(getattr(bond, "credit_spread", 0.0))

        if F <= 0.0 or T <= 0.0:
            return {
                "mv": 0.0,
                "dirty_price": 0.0,
                "mac_duration": 0.0,
                "mod_duration": 0.0,
                "dv01": 0.0,
            }

        # Větev 1: Bezkupónový dluhopis (c == 0) — přesná spojitá splatnost T
        # (používá se pro hlavní kompozitní portfolia v 3D ploše a H1–H4)
        if c == 0.0:
            r_T = float(self.curve.spot_rate(T))
            y_T = r_T + s
            pv = F * (1.0 + y_T) ** (-T)
            mac_dur = T
            mod_dur = T / (1.0 + y_T)
            dv01 = pv * mod_dur * 1e-4
            return {
                "mv": float(pv),
                "dirty_price": float((pv / F) * 100.0),
                "mac_duration": float(mac_dur),
                "mod_duration": float(mod_dur),
                "dv01": float(dv01),
            }

        # Větev 2: Krátký kupónový dluhopis (T <= 1 rok) — jednorázová výplata v čase T
        if T <= 1.0:
            r_T = float(self.curve.spot_rate(T))
            y_T = r_T + s
            pv = F * (1.0 + c * T) * (1.0 + y_T) ** (-T)
            mac_dur = T
            mod_dur = T / (1.0 + y_T)
            dv01 = pv * mod_dur * 1e-4
            return {
                "mv": float(pv),
                "dirty_price": float((pv / F) * 100.0),
                "mac_duration": float(mac_dur),
                "mod_duration": float(mod_dur),
                "dv01": float(dv01),
            }

        # Větev 3: Delší kupónový dluhopis (T > 1 rok) — u necelých let hladká
        # konvexní kombinace sousedních celých splatností floor(T) a ceil(T),
        # aby cena ani durace neskákaly po schodech (využívá 600 mikro-portfolií)
        T_floor = int(np.floor(T))
        theta = T - T_floor
        if theta < 1e-9:
            pv, mac_w, mod_w = self._integer_coupon_metrics(F, c, T_floor, s)
        elif (1.0 - theta) < 1e-9:
            pv, mac_w, mod_w = self._integer_coupon_metrics(F, c, T_floor + 1, s)
        else:
            pv0, mac_w0, mod_w0 = self._integer_coupon_metrics(F, c, T_floor, s)
            pv1, mac_w1, mod_w1 = self._integer_coupon_metrics(F, c, T_floor + 1, s)
            pv = (1.0 - theta) * pv0 + theta * pv1
            mac_w = (1.0 - theta) * mac_w0 + theta * mac_w1
            mod_w = (1.0 - theta) * mod_w0 + theta * mod_w1

        mac_dur = (mac_w / pv) if pv > 1e-12 else 0.0
        mod_dur = (mod_w / pv) if pv > 1e-12 else 0.0
        dv01 = mod_w * 1e-4
        return {
            "mv": float(pv),
            "dirty_price": float((pv / F) * 100.0),
            "mac_duration": float(mac_dur),
            "mod_duration": float(mod_dur),
            "dv01": float(dv01),
        }

    def price_bond(self, bond: Bond) -> float:
        """Spočítá současnou hodnotu peněžních toků dluhopisu (v tis. CZK)."""
        F = float(bond.face_value)
        c = float(bond.coupon_rate)
        T = float(bond.maturity_years)
        s = float(getattr(bond, "credit_spread", 0.0))
        if F <= 0.0 or T <= 0.0:
            return 0.0
        if c == 0.0:
            r_T = float(self.curve.spot_rate(T))
            return float(F * (1.0 + r_T + s) ** (-T))
        return self.bond_metrics(bond)["mv"]

    def modified_duration(self, bond: Bond) -> float:
        """Vrátí přesnou analytickou modifikovanou duraci dluhopisu na křivce self.curve."""
        return self.bond_metrics(bond)["mod_duration"]

    def portfolio_value(self, bonds: Sequence[Bond]) -> float:
        """Vrátí celkovou modelovou tržní hodnotu portfolia dluhopisů (v tis. CZK)."""
        return float(sum(self.price_bond(b) for b in bonds))

    def portfolio_metrics(self, bonds: Sequence[Bond]) -> dict:
        """Vrátí agregovanou MV, Macaulayovu duraci, modifikovanou duraci a DV01 (KCZK/bp)."""
        total_mv = 0.0
        total_mac_w = 0.0
        total_mod_w = 0.0
        for b in bonds:
            m = self.bond_metrics(b)
            total_mv += m["mv"]
            total_mac_w += m["mv"] * m["mac_duration"]
            total_mod_w += m["mv"] * m["mod_duration"]
        mac_dur = (total_mac_w / total_mv) if total_mv > 1e-12 else 0.0
        mod_dur = (total_mod_w / total_mv) if total_mv > 1e-12 else 0.0
        return {
            "mv": float(total_mv),
            "mac_duration": float(mac_dur),
            "mod_duration": float(mod_dur),
            "dv01": float(total_mod_w * 1e-4),
        }


def _solve_zero_maturity(target_mod_dur: float, curve: _YieldCurveBase, spread: float) -> float:
    """
    Řeší rovnici T / (1 + r_f(T) + s) = target_mod_dur pro spojitou splatnost T > 0.
    Iterace pevného bodu konverguje na < 1e-12 za 1–5 kroků, protože |r_f'(T)| << 1.
    """
    d_target = float(target_mod_dur)
    T = d_target * (1.0 + float(curve.spot_rate(max(d_target, 0.5))) + spread)
    for _ in range(20):
        r = float(curve.spot_rate(max(T, 1e-4)))
        T_new = d_target * (1.0 + r + spread)
        if abs(T_new - T) < 1e-13:
            return float(T_new)
        T = T_new
    return float(T)


def _append_sleeve_bonds(
    bonds: List[Bond],
    sleeve_mv: float,
    target_mod_dur: float,
    curve: _YieldCurveBase,
    issuer_type: str,
    rating: str,
    spread: float,
    structure: str,
) -> None:
    """Přidá 1 bullet nebo 2 barbell bezkupónové dluhopisy s přesnou MV a modifikovanou durací."""
    T_star = _solve_zero_maturity(target_mod_dur, curve, spread)

    if structure == "bullet":
        r_t = float(curve.spot_rate(T_star))
        df_t = (1.0 + r_t + spread) ** (-T_star)
        bonds.append(
            Bond(
                name=f"Composite {issuer_type} {rating} Zero ({T_star:.2f}Y)",
                issuer_type=issuer_type,
                rating=rating,
                face_value=float(sleeve_mv / df_t),
                coupon_rate=0.0,
                maturity_years=T_star,
                market_price=float(df_t * 100.0),
                credit_spread=spread,
            )
        )
        return

    if structure != "barbell":
        raise ValueError(f"Unknown structure={structure!r}; expected 'bullet' or 'barbell'.")

    # Dvoubodový barbell obklopující T_star (D_short < target_mod_dur < D_long)
    T_short = max(0.5, 0.5 * T_star)
    T_long = min(45.0, max(1.5 * T_star, T_star + 1.0))
    r_s = float(curve.spot_rate(T_short))
    r_l = float(curve.spot_rate(T_long))
    d_s = T_short / (1.0 + r_s + spread)
    d_l = T_long / (1.0 + r_l + spread)

    if d_l <= target_mod_dur + 1e-9 or d_s >= target_mod_dur - 1e-9:
        # Hraniční záloha zpět na bullet, pokud nelze barbell rozumně sevřít
        _append_sleeve_bonds(bonds, sleeve_mv, target_mod_dur, curve, issuer_type, rating, spread, "bullet")
        return

    w_long = (target_mod_dur - d_s) / (d_l - d_s)
    w_short = 1.0 - w_long
    df_s = (1.0 + r_s + spread) ** (-T_short)
    df_l = (1.0 + r_l + spread) ** (-T_long)

    bonds.append(
        Bond(
            name=f"Composite {issuer_type} {rating} Short ({T_short:.2f}Y)",
            issuer_type=issuer_type,
            rating=rating,
            face_value=float((sleeve_mv * w_short) / df_s),
            coupon_rate=0.0,
            maturity_years=T_short,
            market_price=float(df_s * 100.0),
            credit_spread=spread,
        )
    )
    bonds.append(
        Bond(
            name=f"Composite {issuer_type} {rating} Long ({T_long:.2f}Y)",
            issuer_type=issuer_type,
            rating=rating,
            face_value=float((sleeve_mv * w_long) / df_l),
            coupon_rate=0.0,
            maturity_years=T_long,
            market_price=float(df_l * 100.0),
            credit_spread=spread,
        )
    )


def build_composite_portfolio(
    target_mod_dur: float,
    corp_weight: float,
    target_total_mv: float,
    curve: _YieldCurveBase,
    corp_rating: str = "A",
    corp_spread: Optional[float] = None,
    govt_rating: str = "AA",
    structure: str = "bullet",
) -> List[Bond]:
    """
    Sestaví hladké dvousložkové kompozitní portfolio bezkupónových dluhopisů:
      - (1 - corp_weight) v domácích státních dluhopisech EHP (GOVT, spread = 0,0)
      - corp_weight       v korporátní složce (CORP, spread = corp_spread)

    Podporuje `structure="bullet"` (jedna splatnost na složku) nebo `structure="barbell"`
    (krátká + dlouhá splatnost okolo T*, vážená na přesnou cílovou modifikovanou duraci).

    Analytická kalibrace zajišťuje, že na výchozí křivce `curve` platí přesně:
      - Celková tržní hodnota == target_total_mv  (na strojovou přesnost)
      - Agregátní ModD        == target_mod_dur   (přesně v rozsahu 0,5 až 40+ let)
    """
    if not (0.0 <= corp_weight <= 1.0):
        raise ValueError(f"corp_weight must be in [0, 1], got {corp_weight}")
    if target_mod_dur <= 0.0:
        raise ValueError(f"target_mod_dur must be > 0, got {target_mod_dur}")
    if target_total_mv < 0.0:
        raise ValueError(f"target_total_mv must be >= 0, got {target_total_mv}")

    s_corp = (
        float(corp_spread)
        if corp_spread is not None
        else float(DEFAULT_CREDIT_SPREADS.get(corp_rating, 0.0065))
    )

    bonds: List[Bond] = []
    govt_weight = 1.0 - corp_weight

    if govt_weight > 1e-12:
        _append_sleeve_bonds(
            bonds, target_total_mv * govt_weight, target_mod_dur, curve,
            "GOVT", govt_rating, 0.0, structure,
        )

    if corp_weight > 1e-12:
        _append_sleeve_bonds(
            bonds, target_total_mv * corp_weight, target_mod_dur, curve,
            "CORP", corp_rating, s_corp, structure,
        )

    return bonds


# ---------------------------------------------------------------------------
# EKONOMICKÁ ROZVAHA SOLVENCY II
# ---------------------------------------------------------------------------

def build_balance_sheet(
    asset_mv: float,
    bel_total: float,
    risk_margin: Optional[float] = None,
    bel_runoff: Optional[np.ndarray] = None,
    curve: Optional[_YieldCurveBase] = None,
    rm_method: str = "coc",
    rm_regime: str = "sii_current",
    scr_nh_0: Optional[float] = None,
    scr_nh_ratio: float = DEFAULT_SCR_NH_RATIO,
    coc_rate: Optional[float] = None,
    lam: Optional[float] = None,
) -> dict:
    """
    Sestaví ekonomickou rozvahu Solvency II a odvodí vlastní zdroje (Own Funds).

    Priorita určení rizikové přirážky (Risk Margin):
      1. Pokud je `risk_margin` zadána explicitně (např. držená fixně dle čl. 83(1)(a)
         při přecenění SCR_ir), použije se přímo.
      2. Jinak při `rm_method == "coc"` a předaném `bel_runoff` + `curve` spočítá
         dynamickou CoC Risk Margin (čl. 37–39 / Revize 2027).
      3. Jinak použije zjednodušený plochý odhad z pilotu (`3 % * |BEL|`).
    """
    if risk_margin is not None:
        rm = float(risk_margin)
    elif rm_method == "coc" and bel_runoff is not None and curve is not None:
        rm = compute_risk_margin(
            bel_runoff=bel_runoff,
            curve=curve,
            method="coc",
            rm_regime=rm_regime,
            scr_nh_0=scr_nh_0,
            scr_nh_ratio=scr_nh_ratio,
            coc_rate=coc_rate,
            lam=lam,
        )
    else:
        rm = abs(bel_total) * RISK_MARGIN_PCT

    total_liabilities = float(bel_total) + rm
    own_funds = float(asset_mv) - total_liabilities

    return {
        "asset_mv":          float(asset_mv),
        "bel":               float(bel_total),
        "risk_margin":       rm,
        "total_liabilities": total_liabilities,
        "own_funds":         own_funds,
    }
