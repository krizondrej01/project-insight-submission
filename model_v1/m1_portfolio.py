"""
=============================================================================
MODUL 1 — Definice portfolia (model_v1)
=============================================================================
Bakalářská práce: Analýza citlivosti SCR – Ondřej Kříž, IES FSV UK 2026/27

CO SE ZMĚNILO OPROTI PILOTU (`project_insight`) A PROČ:
  1. Mechanika endowmentu a odkupné z rezervy V_t (reakce na body V a XI):
     V pilotu bylo roční pojistné zadané ručně a klient při stornu dostával
     natvrdo 80 % celé pojistné částky. V nové verzi model pracuje s běžícím
     legacy kmenem (`elapsed_years = 10` z původních 25 let), roční pojistné
     se automaticky dopočítává z `tmr` principem ekvivalence (`annual_premium=None`)
     a odkupné odpovídá 85 % aktuálně naspořené technické rezervy V_t.

  2. Měna CZK vs. starší ukázkové dluhopisy (`DE Govt`, `Slovak Telekom`):
     Reportovací měnou celého modelu jsou tisíce CZK. Veškeré hlavní empirické
     výsledky práce (H1–H4, 3D plocha selhání, krizové scénáře i 600 mikro-
     portfolií) pracují výhradně s čistě korunovým kompozitním portfoliem z
     `m2_valuation.build_composite_portfolio()`. Pětidluhopisový seznam `ASSETS`
     na konci souboru zůstává pouze jako zpětná ukázka navazující na pilot
     (zahraniční emise jsou brány jako měnově zajištěné do CZK; FX riziko
     není předmětem modelu).

  3. Nulový kreditní spread u českých státních dluhopisů (`credit_spread = 0.0`):
     Nulový kapitálový požadavek na spreadové riziko (0 %) plyne přímo ze zákona
     (čl. 180 odst. 2 Nařízení (EU) 2015/35 pro státní dluhopisy EHP v domácí měně).
     V samotném ocenění nad swapovou křivkou RFR je spread zjednodušeně držen na
     nule, aby se nemíchal s korporátním spreadem BBB; proměnlivá suverénní prémie
     ČR v praxi je otevřeně uvedena mezi omezeními modelu v kapitole 10.2.
=============================================================================
"""

from dataclasses import dataclass
from typing import List, Optional


# ---------------------------------------------------------------------------
# DATOVÉ TŘÍDY
# ---------------------------------------------------------------------------

@dataclass
class Liability:
    """
    Reprezentativní skupina pojistných smluv (tzv. model point).

    Atributy
    --------
    name          : čitelný název kmene
    product       : ENDOWMENT | TERM_LIFE | ANNUITY
    num_policies  : počet aktivních smluv ve skupině
    age           : současný věk reprezentativního pojištěného (roky)
    remaining_term: zbývající doba do splatnosti smlouvy (roky)
    tmr           : garantovaná technická úroková míra (určuje tarifní pojistné a rezervu)
    sum_assured   : pojistná částka na jednu smlouvu (tis. CZK)
    lapse_rate    : roční pravděpodobnost dobrovolného storna (podíl 0–1)
    annual_premium: hrubé roční pojistné na smlouvu (tis. CZK); při hodnotě None se
                    odvozuje endogenně z `tmr` principem ekvivalence
    elapsed_years : počet let uplynulých od počátku smlouvy (původní doba N = elapsed + remaining,
                    vstupní věk x0 = age - elapsed_years)
    surrender_rate: podíl matematické rezervy V_t vyplacený jako odkupné při stornu
    """
    name: str
    product: str
    num_policies: int
    age: int
    remaining_term: int
    tmr: float
    sum_assured: float
    lapse_rate: float
    annual_premium: Optional[float] = None
    elapsed_years: int = 10
    surrender_rate: float = 0.85


@dataclass
class Bond:
    """
    Jeden dluhopis v portfoliu aktiv.

    Atributy
    --------
    name          : čitelný název emise
    issuer_type   : GOVT | CORP | COVERED
    rating        : kreditní rating emitenta (AAA … CCC)
    face_value    : jmenovitá hodnota celé pozice (tis. CZK)
    coupon_rate   : roční kupón v desetinném tvaru (např. 0.035 = 3,5 %)
    maturity_years: zbývající doba do splatnosti (roky, spojitá hodnota)
    market_price  : tržní cena v % nominálu (kalibrovaná na DCF ocenění na výchozí křivce)
    credit_spread : kreditní spread emitenta nad bezrizikovou křivkou (např. 0.0055 = 55 bps)
    """
    name: str
    issuer_type: str
    rating: str
    face_value: float
    coupon_rate: float
    maturity_years: float
    market_price: float = 100.0
    credit_spread: float = 0.0


DEFAULT_CREDIT_SPREADS = {
    "AAA": 0.0020,   #   20 bps
    "AA":  0.0040,   #   40 bps
    "A":   0.0065,   #   65 bps
    "BBB": 0.0150,   #  150 bps
    "BB":  0.0300,   #  300 bps
    "B":   0.0550,   #  550 bps
    "CCC": 0.1000,   # 1000 bps
}


def make_baseline_liability(
    tmr: float = 0.040,
    num_policies: int = 600,
    age: int = 45,
    elapsed_years: int = 10,
    remaining_term: int = 15,
    sum_assured: float = 600.0,
    lapse_rate: float = 0.030,
    surrender_rate: float = 0.85,
    annual_premium: Optional[float] = None,
) -> Liability:
    """Vytvoří reprezentativní kompozitní legacy kmen endowmentu s nastavitelnou TMR."""
    return Liability(
        name           = f"Composite Legacy Endowment ({tmr:.1%} TMR)",
        product        = "ENDOWMENT",
        num_policies   = num_policies,
        age            = age,
        elapsed_years  = elapsed_years,
        remaining_term = remaining_term,
        tmr            = tmr,
        sum_assured    = sum_assured,
        annual_premium = annual_premium,
        lapse_rate     = lapse_rate,
        surrender_rate = surrender_rate,
    )


# ---------------------------------------------------------------------------
# DEFINICE VÝCHOZÍHO PORTFOLIA
# ---------------------------------------------------------------------------
# POZNÁMKA [Reakce na připomínky vedoucího — měna a spread státních dluhopisů]:
#   - Veškeré peněžní částky jsou uvedeny v tisících CZK (KCZK).
#   - `LIABILITIES` je kompozitní legacy kmen používaný v celé práci.
#   - Seznam `ASSETS` níže slouží VÝHRADNĚ pro zpětné srovnání s 5dluhopisovou
#     ukázkou z pilotu `project_insight` (zahraniční emise reprezentují měnově
#     zajištěné CZK ekvivalenty; měnové riziko není součástí modelu).
#   - Všechny hlavní empirické analýzy práce (`evaluate_portfolio`, 3D plocha,
#     krizové scénáře i validace na 600 mikro-portfoliích) pracují s čistě
#     korunovým portfoliem přes `m2_valuation.build_composite_portfolio()`.
#   - `CZ Govt` má nulový spreadový SCR dle čl. 180 odst. 2 Nařízení (EU) 2015/35
#     a nulový oceňovací spread nad swapovou křivkou RFR (viz omezení v kap. 10.2).

LIABILITIES: List[Liability] = [
    make_baseline_liability(tmr=0.040),
]

ASSETS: List[Bond] = [
    Bond(
        name          = "CZ Govt 3.5 % 2034",
        issuer_type   = "GOVT",
        rating        = "AA",
        face_value    = 50_000.0,
        coupon_rate   = 0.0350,
        maturity_years= 8.0,
        market_price  = 100.0000,
        credit_spread = 0.0000,  # 0 % spread SCR dle čl. 180(2); oceňovací abstrakce nad RFR
    ),
    Bond(
        name          = "DE Govt 2.5 % 2032",
        issuer_type   = "GOVT",
        rating        = "AAA",
        face_value    = 30_000.0,
        coupon_rate   = 0.0250,
        maturity_years= 6.0,
        market_price  = 94.6714,
        credit_spread = 0.0000,
    ),
    Bond(
        name          = "Komerční Banka Covered 3.8 % 2031",
        issuer_type   = "COVERED",
        rating        = "AA",
        face_value    = 20_000.0,
        coupon_rate   = 0.0380,
        maturity_years= 5.0,
        market_price  = 100.2242,
        credit_spread = 0.0025,
    ),
    Bond(
        name          = "ČEZ Corp A 4.2 % 2038",
        issuer_type   = "CORP",
        rating        = "A",
        face_value    = 15_000.0,
        coupon_rate   = 0.0420,
        maturity_years= 12.0,
        market_price  = 101.4037,
        credit_spread = 0.0055,
    ),
    Bond(
        name          = "Slovak Telekom BBB 5.1 % 2030",
        issuer_type   = "CORP",
        rating        = "BBB",
        face_value    = 10_000.0,
        coupon_rate   = 0.0510,
        maturity_years= 4.0,
        market_price  = 100.0000,
        credit_spread = 0.0160,
    ),
]
