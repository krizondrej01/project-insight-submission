"""
=============================================================================
MODUL 3 — Výpočetní engine SCR (Standardní vzorec Solvency II, model_v1)
=============================================================================
Bakalářská práce: Analýza citlivosti SCR – Ondřej Kříž, IES FSV UK 2026/27

CO SE ZMĚNILO OPROTI PILOTU (`project_insight`) A PROČ:
  1. Oprava nadhodnocení spreadového rizika u dlouhých korporátů (čl. 176 odst. 3):
     V pilotu byl jen jeden lineární koeficient pro všechny splatnosti, což u delších
     korporátních dluhopisů výrazně nadhodnocovalo SCR. Nově jsou použity přesné
     pětipásmové konkávní tabulky ze zákona (<= 5, 5–10, 10–15, 15–20, > 20 let)
     pro všechny ratingy CQS 0–6 (ověřeno přímo proti CELEX 32015R0035), plus
     zvláštní tabulka pro kryté dluhopisy (čl. 180 odst. 1) a 0 % pro státní
     dluhopisy EHP v domácí měně (čl. 180 odst. 2).

  2. Úrokové riziko (čl. 166–167 vs. posunutý přístup Revize 2027):
     Místo plochých posunů +100 / -75 bps používáme přesné tabulky EIOPA podle
     splatnosti, při přecenění držíme fixní Risk Margin dle čl. 83 odst. 1 písm. a)
     a doplnili jsme režim `ir_regime="sii_review"` (Revize 2027 — záporné sazby).

  3. Rozsah solventnostního poměru (`SR = Own Funds / SCR_market`):
     Poměr SR se soustředí čistě na tržní riziko (úrokové + spreadové).
     Úmrtnost a storna jsou držena konstantně, akciové,
     nemovitostní a měnové riziko ani diverzifikace BSCR a LAC DT nejsou zahrnuty,
     aby bylo možné přesně izolovat dluhopisovou ALM mechaniku (viz kap. 8.1 a 10.2).

  4. Rozšíření citlivosti ze 2 parametrů na plnou 3D mřížku:
     Bezesstavová funkce `evaluate_portfolio()` nahrazuje 2parametrovou tabulku z pilotu
     a vyhodnocuje normalizovanou (`Funding Ratio = 115 %`) 3D mřížku `(D_A, w_corp, TMR)`
     o 5 250 portfoliích napříč 6 režimy.

PRÁVNÍ ZÁKLAD
-------------
Nařízení Komise v přenesené pravomoci (EU) 2015/35 a Směrnice (EU) 2025/2:
  - čl. 83 odst. 1 písm. a) a odst. 2 : Risk Margin zůstává během šoku SCR fixní
  - čl. 164 odst. 2                   : korelace tržního rizika (rho = 0,00 UP / 0,50 DOWN)
  - čl. 165–167                       : úrokové riziko (2015 relativní vs. 2027 posunuté)
  - čl. 176 odst. 2–4                 : spreadové riziko korporátních a nehodnocených dluhopisů
  - čl. 180 odst. 1–2                 : kryté dluhopisy (CQS 0–1) a státní dluhopisy EHP (0 %)
=============================================================================
"""

from dataclasses import replace
from typing import Optional, Sequence
import numpy as np

from m1_portfolio import Liability, Bond, make_baseline_liability
from m2_valuation import (
    _YieldCurveBase,
    FlatYieldCurve,
    LiabilityValuation,
    AssetValuation,
    DEFAULT_SCR_NH_RATIO,
    compute_risk_margin,
    build_balance_sheet,
    build_composite_portfolio,
)


# ---------------------------------------------------------------------------
# KONSTANTY PARALELNÍCH POSUNŮ Z PILOTU (použity jen při shock_mode == "parallel")
# ---------------------------------------------------------------------------

IR_SHOCK_UP_BPS = 100     # +100 bps paralelní posun
IR_SHOCK_DOWN_BPS = -75   #  -75 bps paralelní posun


# ---------------------------------------------------------------------------
# ZÁKONNÉ TABULKY SPREADOVÉHO RIZIKA (EU 2015/35, čl. 176(3), 176(4), 180(1), 180(2))
# ---------------------------------------------------------------------------

RATING_TO_CQS = {
    "AAA": 0,
    "AA":  1,
    "A":   2,
    "BBB": 3,
    "BB":  4,
    "B":   5,
    "CCC": 6,
}

# Korporátní dluhopisy — čl. 176 odst. 3 Nařízení Komise (EU) 2015/35.
# Pro každý stupeň úvěrové kvality CQS je definováno 5 duracních pásem (a_i, b_i):
#   <= 5 let, (5, 10], (10, 15], (15, 20], > 20 let.
# Vzorec: stress_i = min(1.0, a_i + b_i * (dur - dolní_mez)), kde dur = max(mod_dur, 1.0).
#
# Přímé ověření proti Úřednímu věstníku EU (CELEX 32015R0035):
#   1. CQS 1 (AA): oficiální tabulka má pro pásmo 10–15 let a = 8,4 % (místo 5,5 + 5*0,6 = 8,5 %,
#      protože EIOPA zaokrouhlila sklon v pásmu 5–10 let z 0,58 % na 0,6 %), následně 10,9 % a 13,4 %.
#   2. CQS 4 (BB): pro > 20 let platí a = 46,5 % dle konsolidované opravy (koriguje tiskovou
#      chybu 46,6 % z roku 2015, aby navazovalo 44,0 % + 5*0,5 % = 46,5 % i čl. 180(3)).
#   3. CQS 5 (B) a CQS 6 (CCC) sdílejí v nařízení společný sloupec („5 a 6“).
_BRACKET_BOUNDS = (
    (0.0,  5.0),
    (5.0,  10.0),
    (10.0, 15.0),
    (15.0, 20.0),
    (20.0, float("inf")),
)

SPREAD_CORP_TABLE = {
    0: (  # AAA
        (0.000, 0.009),
        (0.045, 0.005),
        (0.070, 0.005),
        (0.095, 0.005),
        (0.120, 0.005),
    ),
    1: (  # AA
        (0.000, 0.011),
        (0.055, 0.006),
        (0.084, 0.005),
        (0.109, 0.005),
        (0.134, 0.005),
    ),
    2: (  # A
        (0.000, 0.014),
        (0.070, 0.007),
        (0.105, 0.005),
        (0.130, 0.005),
        (0.155, 0.005),
    ),
    3: (  # BBB
        (0.000, 0.025),
        (0.125, 0.015),
        (0.200, 0.010),
        (0.250, 0.010),
        (0.300, 0.005),
    ),
    4: (  # BB
        (0.000, 0.045),
        (0.225, 0.025),
        (0.350, 0.018),
        (0.440, 0.005),
        (0.465, 0.005),
    ),
    5: (  # B
        (0.000, 0.075),
        (0.375, 0.042),
        (0.585, 0.005),
        (0.610, 0.005),
        (0.635, 0.005),
    ),
    6: (  # CCC (sdílí v čl. 176(3) sloupec s CQS 5)
        (0.000, 0.075),
        (0.375, 0.042),
        (0.585, 0.005),
        (0.610, 0.005),
        (0.635, 0.005),
    ),
}

# Nehodnocené dluhopisy bez uznatelného zajištění — čl. 176 odst. 4
SPREAD_UNRATED_TABLE = (
    (0.000, 0.030),   # <= 5
    (0.150, 0.017),   # (5, 10]
    (0.235, 0.012),   # (10, 15]
    (0.295, 0.012),   # (15, 20]
    (0.355, 0.005),   # > 20
)

# Kryté dluhopisy (čl. 52 odst. 4 UCITS) — čl. 180 odst. 1 pro CQS 0 a CQS 1.
# Od CQS 2 výše se kryté dluhopisy oceňují podle korporátní tabulky čl. 176(3).
SPREAD_COVERED_TABLE = {
    0: (  # AAA kryté
        (0.0, 5.0,          0.000, 0.007),
        (5.0, float("inf"), 0.035, 0.005),
    ),
    1: (  # AA kryté
        (0.0, 5.0,          0.000, 0.009),
        (5.0, float("inf"), 0.045, 0.005),
    ),
}

GOVT_SPREAD_FACTOR = 0.00


def spread_stress_factor(issuer_type: str, rating: str, mod_dur: float) -> float:
    """
    Spočítá přesný zákonný šokový faktor spreadového rizika `stress_i` v [0, 1]
    dle Nařízení (EU) 2015/35, čl. 176 odst. 2–4 a čl. 180 odst. 1–2.
    """
    itype = issuer_type.upper()

    # Čl. 180 odst. 2: státní dluhopisy centrálních vlád EHP v domácí měně -> 0 %
    if itype == "GOVT":
        return GOVT_SPREAD_FACTOR

    # Čl. 176 odst. 2: minimální durace pro výpočet šoku je 1,0 rok
    dur = max(float(mod_dur), 1.0)
    cqs = RATING_TO_CQS.get(rating.upper(), None)

    # Čl. 180 odst. 1: zvýhodněná tabulka pro kryté dluhopisy s CQS 0 nebo 1
    if itype == "COVERED" and cqs in SPREAD_COVERED_TABLE:
        for floor, upper, a_i, b_i in SPREAD_COVERED_TABLE[cqs]:
            if dur <= upper:
                return float(min(1.0, a_i + b_i * (dur - floor)))

    # Čl. 176 odst. 3 (hodnocené korporáty a kryté od CQS 2) nebo čl. 176 odst. 4 (nehodnocené)
    table = SPREAD_CORP_TABLE[cqs] if cqs is not None else SPREAD_UNRATED_TABLE
    for (floor, upper), (a_i, b_i) in zip(_BRACKET_BOUNDS, table):
        if dur <= upper:
            return float(min(1.0, a_i + b_i * (dur - floor)))

    return 1.0


# ---------------------------------------------------------------------------
# KORELAČNÍ PARAMETR PRO AGREGACI (Nařízení (EU) 2015/35, čl. 164 odst. 2)
# ---------------------------------------------------------------------------

RHO_IR_SPREAD_UP = 0.00     # Čl. 164(2): rho = 0,00, pokud dominuje šok UP (růst sazeb)
RHO_IR_SPREAD_DOWN = 0.50   # Čl. 164(2): rho = 0,50, pokud dominuje šok DOWN (pokles sazeb)
RHO_IR_SPREAD = RHO_IR_SPREAD_DOWN


def get_ir_spread_correlation(dominant_scenario: str) -> float:
    """Vrátí zákonný korelační parametr rho podle čl. 164 odst. 2 Nařízení (EU) 2015/35."""
    return RHO_IR_SPREAD_UP if dominant_scenario == "UP" else RHO_IR_SPREAD_DOWN


# ---------------------------------------------------------------------------
# PODMODUL 1: Úrokové riziko SCR_ir (čl. 165–167 + fixní RM dle čl. 83(1)(a))
# ---------------------------------------------------------------------------

def _portfolio_bel(curve: _YieldCurveBase, liabilities: Sequence[Liability]) -> tuple:
    """Vrátí (celkové BEL, agregovaný odtok BEL_t) pro kmen pasiv na křivce `curve`."""
    lv = LiabilityValuation(curve)
    bel_total = 0.0
    max_len = 0
    runoffs = []
    for liab in liabilities:
        res = lv.value(liab, include_schedule=False)
        bel_total += res["bel"]
        ro = res["bel_runoff"]
        runoffs.append(ro)
        if ro.size > max_len:
            max_len = ro.size
    agg_runoff = np.zeros(max_len, dtype=float)
    for ro in runoffs:
        agg_runoff[: ro.size] += ro
    return float(bel_total), agg_runoff


def scr_interest_rate(
    base_curve: _YieldCurveBase,
    liabilities: Sequence[Liability],
    bonds: Sequence[Bond],
    risk_margin: Optional[float] = None,
    rm_method: str = "coc",
    rm_regime: str = "sii_current",
    scr_nh_ratio: float = DEFAULT_SCR_NH_RATIO,
    shock_mode: str = "eiopa",
    ir_regime: str = "sii_current",
) -> dict:
    """
    Spočítá kapitálový požadavek na úrokové riziko (SCR_ir) metodou přecenění rozvahy
    (Shock-and-Reprice) dle čl. 165–167 Nařízení (EU) 2015/35.

    Důležité zákonné pravidlo (čl. 83 odst. 1 písm. a) a odst. 2):
      Riziková přirážka (Risk Margin) se spočítá na základní křivce a během stresových
      scénářů UP a DOWN zůstává FIXNÍ, aby nedocházelo k zacyklení výpočtu.

    Parametry
    ---------
    shock_mode : 'eiopa' (výchozí: zákonné šoky podle splatnosti čl. 166/167)
                 nebo 'parallel' (starý paralelní posun +100 / -75 bps z pilotu).
    """
    # --- 1. Základní ocenění rozvahy ---
    bel_base, bel_runoff_base = _portfolio_bel(base_curve, liabilities)
    asset_base = AssetValuation(base_curve).portfolio_value(bonds)

    bs_base = build_balance_sheet(
        asset_mv=asset_base,
        bel_total=bel_base,
        risk_margin=risk_margin,
        bel_runoff=bel_runoff_base,
        curve=base_curve,
        rm_method=rm_method,
        rm_regime=rm_regime,
        scr_nh_ratio=scr_nh_ratio,
    )
    rm_fixed = bs_base["risk_margin"]
    of_base = bs_base["own_funds"]

    # --- 2. Sestavení stresovaných křivek UP a DOWN ---
    if shock_mode == "eiopa":
        curve_up = base_curve.shock_eiopa_up(ir_regime=ir_regime)
        curve_down = base_curve.shock_eiopa_down(ir_regime=ir_regime)
    elif shock_mode == "parallel":
        curve_up = base_curve.shift(IR_SHOCK_UP_BPS)
        curve_down = base_curve.shift(IR_SHOCK_DOWN_BPS)
    else:
        raise ValueError(f"Unknown shock_mode: {shock_mode!r} (expected 'eiopa' or 'parallel')")

    # --- 3. Přecenění scénáře UP (Risk Margin držená fixně dle čl. 83(1)(a)) ---
    bel_up, _ = _portfolio_bel(curve_up, liabilities)
    asset_up = AssetValuation(curve_up).portfolio_value(bonds)
    of_up = asset_up - (bel_up + rm_fixed)
    loss_up = max(0.0, of_base - of_up)

    # --- 4. Přecenění scénáře DOWN (Risk Margin držená fixně dle čl. 83(1)(a)) ---
    bel_down, _ = _portfolio_bel(curve_down, liabilities)
    asset_down = AssetValuation(curve_down).portfolio_value(bonds)
    of_down = asset_down - (bel_down + rm_fixed)
    loss_down = max(0.0, of_base - of_down)

    scr_ir = max(loss_up, loss_down)
    dominant = "UP" if loss_up >= loss_down else "DOWN"

    return {
        "of_base":           float(of_base),
        "of_up":             float(of_up),
        "loss_up":           float(loss_up),
        "of_down":           float(of_down),
        "loss_down":         float(loss_down),
        "scr_ir":            float(scr_ir),
        "dominant_scenario": dominant,
        "bel_base":          float(bel_base),
        "bel_up":            float(bel_up),
        "bel_down":          float(bel_down),
        "asset_base":        float(asset_base),
        "asset_up":          float(asset_up),
        "asset_down":        float(asset_down),
        "risk_margin_fixed": float(rm_fixed),
    }


# ---------------------------------------------------------------------------
# PODMODUL 2: Spreadové riziko SCR_spread (čl. 176 a čl. 180 — bezesstavově)
# ---------------------------------------------------------------------------

def _modified_duration(bond: Bond, base_curve: Optional[_YieldCurveBase] = None) -> float:
    """Vrátí přesnou spojitou modifikovanou duraci dluhopisu bez mutace vstupu."""
    curve = base_curve if base_curve is not None else FlatYieldCurve(rate=0.035)
    return AssetValuation(curve).modified_duration(bond)


def scr_spread(bonds: Sequence[Bond], base_curve: Optional[_YieldCurveBase] = None) -> dict:
    """
    Spočítá zákonný kapitálový požadavek na spreadové riziko (SCR_spread)
    dle Nařízení (EU) 2015/35, čl. 176 odst. 2–4 a čl. 180 odst. 1–2.

    Striktně bezesstavové: nikdy nemění `bond.market_price` ani jiné atributy vstupu.
    """
    if base_curve is None:
        curve = FlatYieldCurve(rate=0.035, label="Base (flat 3.5 %)")
        av = AssetValuation(curve)
    elif isinstance(base_curve, AssetValuation):
        av = base_curve
    else:
        av = AssetValuation(base_curve)

    per_bond = []
    scr_spread_total = 0.0

    for bond in bonds:
        m = av.bond_metrics(bond)
        mv = m["mv"]
        mod_dur = m["mod_duration"]
        factor = spread_stress_factor(bond.issuer_type, bond.rating, mod_dur)
        charge = mv * factor
        scr_spread_total += charge

        per_bond.append({
            "bond":        bond.name,
            "rating":      bond.rating,
            "cqs":         RATING_TO_CQS.get(bond.rating.upper(), "NR"),
            "issuer_type": bond.issuer_type,
            "mv_kczk":     mv,
            "mod_dur":     mod_dur,
            "factor":      factor,
            "charge_kczk": charge,
        })

    return {
        "per_bond":         per_bond,
        "scr_spread_total": float(scr_spread_total),
    }


# ---------------------------------------------------------------------------
# AGREGACE TRŽNÍHO RIZIKA A SOLVENTNOSTNÍ POMĚR
# ---------------------------------------------------------------------------

def aggregate_scr(
    scr_ir: float,
    scr_sp: float,
    rho: Optional[float] = None,
    dominant_scenario: str = "DOWN",
) -> float:
    """
    Agreguje podmoduly tržního rizika dle čl. 164 odst. 2 Nařízení (EU) 2015/35:
        SCR_market = sqrt( SCR_ir^2 + SCR_sp^2 + 2 * rho * SCR_ir * SCR_sp )
    """
    if rho is None:
        rho = get_ir_spread_correlation(dominant_scenario)

    return float(np.sqrt(
        scr_ir ** 2
        + scr_sp ** 2
        + 2.0 * rho * scr_ir * scr_sp
    ))


def solvency_ratio(own_funds: float, scr: float) -> float:
    """
    Solventnostní poměr = Vlastní zdroje / SCR (vrací inf při SCR <= 0).

    Poznámka k rozsahu modelu: `scr` v této práci představuje dílčí požadavek
    tržního rizika `SCR_market` (úrokové + spreadové riziko dle čl. 164 odst. 2).
    Biometrická rizika jsou držena fixně (*ceteris paribus*) a akcie, nemovitosti,
    měnové riziko, diverzifikace BSCR ani LAC DT nejsou modelovány (viz kap. 8.1 a 10.2).
    """
    if scr <= 0.0:
        return float("inf")
    return float(own_funds / scr)


# ---------------------------------------------------------------------------
# HLAVNÍ VÝPOČETNÍ JÁDRO PRÁCE
# ---------------------------------------------------------------------------

def evaluate_portfolio(
    target_mod_dur_a: float,
    corp_weight: float,
    tmr: float,
    curve: _YieldCurveBase,
    funding_ratio: float = 1.15,
    rm_regime: str = "sii_current",
    rm_method: str = "coc",
    corp_rating: str = "A",
    corp_spread: Optional[float] = None,
    shock_mode: str = "eiopa",
    scr_nh_ratio: float = DEFAULT_SCR_NH_RATIO,
    liab_template: Optional[Liability] = None,
    structure: str = "bullet",
    ir_regime: str = "sii_current",
) -> dict:
    """
    Čistý, bezesstavový a rychlý vyhodnocovač pro 3D prostor parametrů
    (target_mod_dur_a, corp_weight, tmr) na libovolné výnosové křivce.

    Postup výpočtu (8 kroků):
      1. Ocení kmen pasiv při `tmr` na křivce `curve` -> BEL_0, odtok BEL_t, ModD_L, DV01_L.
      2. Spočítá dynamickou CoC Risk Margin RM_0 -> technické rezervy TP_0 = BEL_0 + RM_0.
      3. Normalizuje počáteční aktiva přes Funding Ratio: Assets_0 = funding_ratio * TP_0.
      4. Sestaví dvousložkové kompozitní portfolio (státní + korporátní) s přesnou MV a ModD.
      5. Spočítá přesný DV01 gap a pákou upravený durační nesoulad.
      6. Spočítá zákonné SCR_ir (s fixní RM_0 dle čl. 83(1)(a)).
      7. Spočítá zákonné SCR_spread (čl. 176/180).
      8. Agreguje SCR_market (čl. 164(2)), určí vlastní zdroje (Own Funds) a solventnostní poměr.
    """
    # 1. Bezesstavové sestavení kmene pasiv a výchozí ocenění BEL
    if liab_template is None:
        liab = make_baseline_liability(tmr=tmr)
    else:
        liab = replace(liab_template, tmr=float(tmr))

    liab_res = LiabilityValuation(curve).value(liab, include_schedule=False)
    bel_base = liab_res["bel"]
    bel_runoff = liab_res["bel_runoff"]
    mod_dur_l = liab_res["mod_duration"]
    mac_dur_l = liab_res["duration"]
    dv01_bel = liab_res["dv01"]

    # 2. Výchozí Risk Margin a celkové technické rezervy (TP = BEL + RM)
    rm_base = compute_risk_margin(
        bel_runoff=bel_runoff,
        curve=curve,
        method=rm_method,
        rm_regime=rm_regime,
        scr_nh_ratio=scr_nh_ratio,
    )
    tp_base = bel_base + rm_base

    # 3. Normalizace objemu aktiv přes fixní poměr krytí (Funding Ratio = 115 %)
    asset_mv_base = float(funding_ratio) * tp_base
    of_base = asset_mv_base - tp_base

    # 4. Sestavení spojitého dvousložkového portfolia aktiv (státní + korporátní)
    bonds = build_composite_portfolio(
        target_mod_dur=target_mod_dur_a,
        corp_weight=corp_weight,
        target_total_mv=asset_mv_base,
        curve=curve,
        corp_rating=corp_rating,
        corp_spread=corp_spread,
        structure=structure,
    )

    # 5. Výpočet DV01 aktiv, DV01 gapu a pákou upraveného duračního nesouladu
    av_base = AssetValuation(curve)
    asset_m = av_base.portfolio_metrics(bonds)
    mod_dur_a = asset_m["mod_duration"]
    dv01_assets = asset_m["dv01"]
    dv01_gap = dv01_assets - dv01_bel
    leverage_adjusted_dgap = mod_dur_a - (bel_base / asset_mv_base) * mod_dur_l if asset_mv_base > 1e-9 else 0.0

    # 6. Zákonné SCR_ir (přecenění UP a DOWN s fixní RM_0 dle čl. 83(1)(a))
    if shock_mode == "eiopa":
        curve_up = curve.shock_eiopa_up(ir_regime=ir_regime)
        curve_down = curve.shock_eiopa_down(ir_regime=ir_regime)
    elif shock_mode == "parallel":
        curve_up = curve.shift(IR_SHOCK_UP_BPS)
        curve_down = curve.shift(IR_SHOCK_DOWN_BPS)
    else:
        raise ValueError(f"Unknown shock_mode: {shock_mode!r}")

    bel_up = LiabilityValuation(curve_up).value(liab, include_schedule=False)["bel"]
    asset_up = AssetValuation(curve_up).portfolio_value(bonds)
    of_up = asset_up - (bel_up + rm_base)
    loss_up = max(0.0, of_base - of_up)

    bel_down = LiabilityValuation(curve_down).value(liab, include_schedule=False)["bel"]
    asset_down = AssetValuation(curve_down).portfolio_value(bonds)
    of_down = asset_down - (bel_down + rm_base)
    loss_down = max(0.0, of_base - of_down)

    scr_ir = max(loss_up, loss_down)
    dominant = "UP" if loss_up >= loss_down else "DOWN"

    # 7. Zákonné SCR_spread (čl. 176(3) a čl. 180(2))
    scr_sp = 0.0
    for b in bonds:
        if b.issuer_type != "GOVT":
            bm = av_base.bond_metrics(b)
            scr_sp += bm["mv"] * spread_stress_factor(b.issuer_type, b.rating, bm["mod_duration"])

    # 8. Agregace tržního rizika (čl. 164(2)) a solventnostní poměr
    rho = get_ir_spread_correlation(dominant)
    scr_mkt = aggregate_scr(scr_ir, scr_sp, rho=rho)
    sr = solvency_ratio(of_base, scr_mkt)

    return {
        "target_mod_dur_a":       float(target_mod_dur_a),
        "mod_dur_a":              float(mod_dur_a),
        "mod_dur_l":              float(mod_dur_l),
        "mac_dur_l":              float(mac_dur_l),
        "corp_weight":            float(corp_weight),
        "corp_rating":            corp_rating,
        "structure":              structure,
        "tmr":                    float(tmr),
        "funding_ratio":          float(funding_ratio),
        "rm_regime":              rm_regime,
        "ir_regime":              ir_regime,
        "bel":                    float(bel_base),
        "risk_margin":            float(rm_base),
        "technical_provisions":   float(tp_base),
        "asset_mv":               float(asset_mv_base),
        "own_funds":              float(of_base),
        "dv01_assets":            float(dv01_assets),
        "dv01_bel":               float(dv01_bel),
        "dv01_gap":               float(dv01_gap),
        "leverage_adjusted_dgap": float(leverage_adjusted_dgap),
        "of_up":                  float(of_up),
        "of_down":                float(of_down),
        "loss_up":                float(loss_up),
        "loss_down":              float(loss_down),
        "scr_ir":                 float(scr_ir),
        "dominant_scenario":      dominant,
        "scr_spread":             float(scr_sp),
        "rho":                    float(rho),
        "scr_market":             float(scr_mkt),
        "solvency_ratio":         float(sr),
        "surplus":                float(of_base - scr_mkt),
    }
