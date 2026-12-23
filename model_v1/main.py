"""
=============================================================================
MAIN — Hlavní spouštěcí skript modelu (`model_v1`)
=============================================================================
Bakalářská práce: Analýza citlivosti SCR – Ondřej Kříž, IES FSV UK 2026/27

CO TENTO SKRIPT DĚLÁ:
  1. Načte výchozí bezrizikovou křivku CZK (Smith–Wilson, LLP = 15 let) a
     vytiskne ukázkovou rozvahu a SCR na 5 korunových dluhopisech (`ASSETS`)
     jako přímé srovnání s původním pilotem `project_insight`.
  2. Spustí hlavní kompozitní ALM modely:
     - Paradox imunizace (H1, `evaluate_portfolio`, Bullet vs. Barbell),
     - 20letý ekonomický benchmark ECB + FRED (MLE Student-t i Block Bootstrap, H2),
     - 4 krizové scénáře a srovnání SII 2015 vs. Revize 2027 (H3–H4).
  3. Uloží všechny strukturované výstupy do `model_v1/outputs/*.csv`.

SPUŠTĚNÍ
--------
    python main.py

VÝSTUPY (outputs/)
------------------
  balance_sheet.csv, liability_detail.csv, asset_detail.csv,
  spread_detail.csv, scr_detail.csv, summary.csv, composite_alm_demo.csv
=============================================================================
"""

import os
import csv
import numpy as np

from m1_portfolio import LIABILITIES, ASSETS
from m2_valuation import (
    SmithWilsonCurve,
    czk_rfr_curve,
    LiabilityValuation,
    AssetValuation,
    compute_risk_margin,
    build_balance_sheet,
)
from m3_scr import (
    scr_interest_rate,
    scr_spread,
    aggregate_scr,
    solvency_ratio,
    get_ir_spread_correlation,
    evaluate_portfolio,
)
from m4_economic_benchmark import (
    BenchmarkConfig,
    EconomicBenchmark,
    compute_yield_curve_pca,
    run_crisis_replays,
)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# POMOCNÉ FUNKCE PRO FORMÁTOVÁNÍ A EXPORT CSV
# ─────────────────────────────────────────────────────────────────────────────

def _hr(char="─", width=78):
    print(char * width)


def _section(title, width=78):
    _hr("═", width)
    pad = max(0, (width - len(title) - 2) // 2)
    right = max(0, width - pad - len(title) - 2)
    print("║" + " " * pad + title + " " * right + "║")
    _hr("═", width)


def _kczk(v):
    """Formátuje částku v tisících CZK (KCZK) s oddělovačem tisíců."""
    return f"{v:>14,.1f} KCZK"


def _save_csv(rows: list, filename: str):
    """Uloží seznam slovníků do CSV souboru ve složce `outputs/`."""
    path = os.path.join(OUTPUT_DIR, filename)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"  ✓  Saved → outputs/{filename}")


# ─────────────────────────────────────────────────────────────────────────────
# KROK 0: SMITH-WILSON BEZRIZIKOVÁ VÝNOSOVÁ KŘIVKA (EIOPA RFR — CZK LLP=15Y)
# ─────────────────────────────────────────────────────────────────────────────

base_curve = czk_rfr_curve(llp=15)

_section("MODUL 2 | SMITH-WILSON BEZRIZIKOVÁ VÝNOSOVÁ KŘIVKA (CZK LLP=15Y)")
print(f"\n  Křivka    : {base_curve.label}")
print(f"  Parametry : LLP = {base_curve.llp:.0f} yr  |  UFR = {base_curve.ufr:.2%}  |  "
      f"alpha = {base_curve.alpha:.2f}  |  VA = {base_curve.va_bps:.1f} bps")
sample_tenors = [1, 5, 10, 15, 20, 30, 60]
spot_str = "  ".join(f"{t}Y={base_curve.spot_rate(t):.2%}" for t in sample_tenors)
print(f"  Spot sazby : {spot_str}")
print(f"  1Y forward : 20Y={base_curve.forward_rate(20):.4%}  |  "
      f"50Y={base_curve.forward_rate(50):.4%}  |  "
      f"80Y={base_curve.forward_rate(80):.4%}  (UFR = {base_curve.ufr:.4%})\n")


# ─────────────────────────────────────────────────────────────────────────────
# KROK 1: OCENĚNÍ KMENE PASIV (BEST ESTIMATE OF LIABILITIES – BEL)
# ─────────────────────────────────────────────────────────────────────────────

lv = LiabilityValuation(base_curve)

_section("MODUL 1 + 2 | PORTFOLIO PASIV A JEJICH OCENĚNÍ")
print(f"\n  {'Model Point':<38}  {'#Smluv':>6}  {'BEL':>19}  {'D_Mac':>7}  {'D_Mod':>7}")
_hr()

bel_total = 0.0
dv01_bel_total = 0.0
bel_runoff_list = []
liab_rows = []

for liab in LIABILITIES:
    res = lv.value(liab)
    bel_total += res["bel"]
    dv01_bel_total += res["dv01"]
    bel_runoff_list.append(res["bel_runoff"])

    print(f"  {liab.name:<38}  {liab.num_policies:>6}  "
          f"{_kczk(res['bel'])}  {res['duration']:>6.2f}y  {res['mod_duration']:>6.2f}y")
    print(f"    tarif: P_net = {res['annual_premium_net']:.3f}  "
          f"P_gross = {res['annual_premium_gross']:.3f} KCZK/rok/smlouva  |  "
          f"V_{liab.elapsed_years} = {res['initial_reserve_per_policy']:.2f} KCZK  |  "
          f"DV01_L = {res['dv01']:.2f} KCZK/bp")

    liab_rows.append({
        "name":                 liab.name,
        "product":              liab.product,
        "num_policies":         liab.num_policies,
        "age":                  liab.age,
        "elapsed_years":        liab.elapsed_years,
        "remaining_term":       liab.remaining_term,
        "tmr_pct":              f"{liab.tmr:.2%}",
        "sum_assured_kczk":     liab.sum_assured,
        "surrender_rate":       liab.surrender_rate,
        "premium_net_kczk":     round(res["annual_premium_net"], 4),
        "premium_gross_kczk":   round(res["annual_premium_gross"], 4),
        "initial_reserve_kczk": round(res["initial_reserve_per_policy"], 4),
        "bel_kczk":             round(res["bel"], 2),
        "duration_yr":          round(res["duration"], 2),
        "mod_duration_yr":      round(res["mod_duration"], 2),
        "dv01_kczk_per_bp":     round(res["dv01"], 4),
    })

max_len = max(ro.size for ro in bel_runoff_list)
bel_runoff_total = np.zeros(max_len, dtype=float)
for ro in bel_runoff_list:
    bel_runoff_total[: ro.size] += ro

mod_dur_l_total = (dv01_bel_total / (bel_total * 1e-4)) if abs(bel_total) > 1e-9 else 0.0

_hr()
print(f"  {'CELKOVÉ BEL (Best Estimate)':<46}  {_kczk(bel_total)}  "
      f"DV01_L = {dv01_bel_total:.2f} KCZK/bp")


# ─────────────────────────────────────────────────────────────────────────────
# KROK 2: OCENĚNÍ UKÁZKOVÉHO 5DLUHOPISOVÉHO PORTFOLIA AKTIV (ASSETS)
# (Kroky 2–5 ukazují rozvahu na 5 korunových dluhopisech navazujících na pilot;
#  hlavní kompozitní výsledky diplomky H1–H4 následují v Krocích 6–7.)
# ─────────────────────────────────────────────────────────────────────────────

_section("MODUL 2 | OCENĚNÍ PORTFOLIA AKTIV & DV01 GAP")
print(f"\n  {'Bond':<35} {'Rtg':<4} {'Face':>9} {'Price':>8} {'ModD':>6} {'MV (KCZK)':>19}")
_hr()

av = AssetValuation(base_curve)
asset_mv_total = 0.0
dv01_asset_total = 0.0
asset_rows = []

for bond in ASSETS:
    m = av.bond_metrics(bond)
    mv_model = m["mv"]
    dirty_price = m["dirty_price"]
    asset_mv_total += mv_model
    dv01_asset_total += m["dv01"]

    print(f"  {bond.name:<35} {bond.rating:<4} {bond.face_value:>9,.0f} "
          f"{dirty_price:>8.2f} {m['mod_duration']:>6.2f} {_kczk(mv_model)}")
    asset_rows.append({
        "name":              bond.name,
        "issuer_type":       bond.issuer_type,
        "rating":            bond.rating,
        "face_value_kczk":   bond.face_value,
        "coupon_pct":        f"{bond.coupon_rate:.2%}",
        "credit_spread_bps": round(bond.credit_spread * 10_000, 1),
        "maturity_yr":       bond.maturity_years,
        "market_price":      round(dirty_price, 4),
        "mod_duration_yr":   round(m["mod_duration"], 4),
        "dv01_kczk_per_bp":  round(m["dv01"], 4),
        "market_value_kczk": round(mv_model, 2),
        "model_value_kczk":  round(mv_model, 2),
    })

mod_dur_a_total = (dv01_asset_total / (asset_mv_total * 1e-4)) if asset_mv_total > 1e-9 else 0.0
dv01_gap_base = dv01_asset_total - dv01_bel_total
lev_dgap_base = mod_dur_a_total - (bel_total / asset_mv_total) * mod_dur_l_total

_hr()
print(f"  {'TOTAL ASSET MV':<49} {mod_dur_a_total:>6.2f} {_kczk(asset_mv_total)}")
print(f"  ALM DV01 Metriky: DV01_A = {dv01_asset_total:.2f}  |  DV01_L = {dv01_bel_total:.2f}  |  "
      f"DV01 Gap = {dv01_gap_base:+.2f} KCZK/bp  |  Lev-Adj DGap = {lev_dgap_base:+.2f} yr")


# ─────────────────────────────────────────────────────────────────────────────
# KROK 3: EKONOMICKÁ ROZVAHA & DYNAMICKÁ COST-OF-CAPITAL RISK MARGIN
# ─────────────────────────────────────────────────────────────────────────────

_section("MODUL 2 | EKONOMICKÁ ROZVAHA SOLVENCY II & CoC RISK MARGIN")

rm_current = compute_risk_margin(bel_runoff_total, base_curve, method="coc", rm_regime="sii_current")
rm_review = compute_risk_margin(bel_runoff_total, base_curve, method="coc", rm_regime="sii_review")
rm_flat = compute_risk_margin(bel_runoff_total, base_curve, method="flat")

bs = build_balance_sheet(asset_mv_total, bel_total, risk_margin=rm_current)

print(f"""
  ╔═══════════════════════════════════════════════════════════════════════╗
  ║                EKONOMICKÁ ROZVAHA SOLVENCY II (CoC RM)                ║
  ╠═══════════════════════════════════════════════════════════════════════╣
  ║  AKTIVA (Assets — Smith-Wilson DCF)             {_kczk(bs['asset_mv'])}     ║
  ╠═══════════════════════════════════════════════════════════════════════╣
  ║  PASIVA A ZÁVAZKY (Technical Provisions)                              ║
  ║    Nejlepší odhad závazků (BEL)                 {_kczk(bs['bel'])}     ║
  ║    Risk Margin — SII Current (6.00 %, λ=1.000)  {_kczk(bs['risk_margin'])}     ║
  ║    Celková pasiva (Technical Provisions)        {_kczk(bs['total_liabilities'])}     ║
  ╠═══════════════════════════════════════════════════════════════════════╣
  ║  VLASTNÍ ZDROJE (Own Funds = Assets - TP)       {_kczk(bs['own_funds'])}     ║
  ╚═══════════════════════════════════════════════════════════════════════╝

  Srovnání metodiky Risk Margin (Art. 37–39 vs. Solvency II Review 2025/2):
    • SII Current (CoC = 6.00 %, λ = 1.000) : {_kczk(rm_current)}  ({rm_current / bel_total:.2%} z BEL)
    • SII Review  (CoC = 4.75 %, λ = 0.975) : {_kczk(rm_review)}  ({rm_review / bel_total:.2%} z BEL, úspora {rm_current - rm_review:,.1f} KCZK)
    • Legacy Flat (3.00 % × |BEL|)          : {_kczk(rm_flat)}  ({rm_flat / bel_total:.2%} z BEL)
""")

bs_rows = [{
    "asset_mv":          round(bs["asset_mv"], 2),
    "bel":               round(bs["bel"], 2),
    "risk_margin":       round(bs["risk_margin"], 2),
    "risk_margin_sii_review": round(rm_review, 2),
    "total_liabilities": round(bs["total_liabilities"], 2),
    "own_funds":         round(bs["own_funds"], 2),
    "dv01_assets":       round(dv01_asset_total, 4),
    "dv01_bel":          round(dv01_bel_total, 4),
    "dv01_gap":          round(dv01_gap_base, 4),
    "leverage_adj_dgap": round(lev_dgap_base, 4),
}]


# ─────────────────────────────────────────────────────────────────────────────
# KROK 4: KAPITÁLOVÉ POŽADAVKY — PLNY STANDARDNÍ VZOREC EU 2015/35
# ─────────────────────────────────────────────────────────────────────────────

# --- 4A. ÚROKOVÉ RIZIKO (Art. 166–167 + Art. 83(1)(a) fixní RM) ---
_section("MODUL 3 | ÚROKOVÉ RIZIKO — EU 2015/35 ART. 166–167 (SCR_ir)")

ir = scr_interest_rate(
    base_curve, LIABILITIES, ASSETS,
    risk_margin=rm_current,
    shock_mode="eiopa",
)
c_up = base_curve.shock_eiopa_up()
c_dn = base_curve.shock_eiopa_down()

print(f"""
  Maturity-dependent EIOPA šoky (Art. 166–167; Risk Margin fixní dle Art. 83(1)(a)):
    ↑ UP   : 1Y={c_up.spot_rate(1):.2%}  5Y={c_up.spot_rate(5):.2%}  10Y={c_up.spot_rate(10):.2%}  15Y={c_up.spot_rate(15):.2%}  20Y={c_up.spot_rate(20):.2%}
    ↓ DOWN : 1Y={c_dn.spot_rate(1):.2%}  5Y={c_dn.spot_rate(5):.2%}  10Y={c_dn.spot_rate(10):.2%}  15Y={c_dn.spot_rate(15):.2%}  20Y={c_dn.spot_rate(20):.2%}

  {'Scénář':<22}  {'Vlastní Zdroje':>19}  {'Změna vs Base':>19}  {'Ztráta (Charge)':>19}
  {'-'*22}  {'-'*19}  {'-'*19}  {'-'*19}
  {'Základní (Base)':<22}  {_kczk(ir['of_base'])}  {'—':>19}  {'—':>19}
  {'Stresovaný UP':<22}  {_kczk(ir['of_up'])}  {_kczk(ir['of_up'] - ir['of_base'])}  {_kczk(ir['loss_up'])}
  {'Stresovaný DOWN':<22}  {_kczk(ir['of_down'])}  {_kczk(ir['of_down'] - ir['of_base'])}  {_kczk(ir['loss_down'])}

  ► Dominantní krizový scénář  : {ir['dominant_scenario']}
  ► Výsledné SCR_interest_rate : {_kczk(ir['scr_ir'])}
""")

# --- 4B. SPREADOVÉ RIZIKO (Art. 176(3) & Art. 180(1)–(2)) ---
_section("MODUL 3 | SPREADOVÉ RIZIKO — EU 2015/35 ART. 176 & 180 (SCR_spread)")

sp = scr_spread(ASSETS, base_curve)

print(f"\n  {'Dluhopis':<35} {'Rtg':<4} {'CQS':>3} {'ModD':>6} {'Faktor':>8} {'Kap. Zátěž (KCZK)':>19}")
_hr()

for r in sp["per_bond"]:
    print(f"  {r['bond']:<35} {r['rating']:<4} {str(r['cqs']):>3} "
          f"{r['mod_dur']:>6.2f} {r['factor']:>8.4f} {_kczk(r['charge_kczk'])}")

_hr()
print(f"  {'Celkové SCR_spread':<59} {_kczk(sp['scr_spread_total'])}\n")


# ─────────────────────────────────────────────────────────────────────────────
# KROK 5: AGREGACE TRŽNÍHO RIZIKA & SOLVENČNÍ POMĚR
# ─────────────────────────────────────────────────────────────────────────────

_section("MODUL 3 | AGREGACE TRŽNÍHO RIZIKA A SOLVENČNÍ POMĚR")

scr_ir_val = ir["scr_ir"]
scr_sp_val = sp["scr_spread_total"]
rho_val = get_ir_spread_correlation(ir["dominant_scenario"])
scr_mkt = aggregate_scr(scr_ir_val, scr_sp_val, rho=rho_val)
sr = solvency_ratio(bs["own_funds"], scr_mkt)
surplus = bs["own_funds"] - scr_mkt
status = "✅  COMPLIANT (Plní požadavky)" if sr >= 1.0 else "❌  NON-COMPLIANT (Kapitálový deficit)"

print(f"""
  Agregační vzorec (Art. 164(2), ρ = {rho_val:.2f}):
    SCR_market = √( {scr_ir_val:.1f}² + {scr_sp_val:.1f}² + 2·{rho_val:.2f}·{scr_ir_val:.1f}·{scr_sp_val:.1f} )

  ┌──────────────────────────────────────────────────────────────┐
  │  KOMPONENTA           │  HODNOTA                             │
  ├───────────────────────┼──────────────────────────────────────┤
  │  SCR_interest_rate    │  {_kczk(scr_ir_val)}                 │
  │  SCR_spread           │  {_kczk(scr_sp_val)}                 │
  │  SCR_market (celkem)  │  {_kczk(scr_mkt)}                 │
  ├───────────────────────┼──────────────────────────────────────┤
  │  Vlastní zdroje (OF)  │  {_kczk(bs['own_funds'])}                 │
  │  Kapitálový přebytek  │  {_kczk(surplus)}                 │
  │  Solvenční poměr (SR) │  {sr:>14.1%}                      │
  │  Stav regulace        │  {status:<35} │
  └──────────────────────────────────────────────────────────────┘
""")


# ─────────────────────────────────────────────────────────────────────────────
# KROK 6: KOMPOZITNÍ ALM DEMO — PARADOX IMUNIZACE (evaluate_portfolio)
# ─────────────────────────────────────────────────────────────────────────────

_section("KOMPOZITNÍ ALM DEMO | PARADOX IMUNIZACE (w_corp=50% BBB, FR=115%)")

probe = evaluate_portfolio(10.0, 0.50, 0.040, base_curve, funding_ratio=1.15, corp_rating="BBB")
d_imm = (probe["bel"] / probe["asset_mv"]) * probe["mod_dur_l"]
demo_durs = [6.0, 10.0, 13.5, d_imm, 18.0]
demo_rows = []

print(f"\n  Fixní kapitalizace: Funding Ratio = 115.0%  |  TMR = 4.0%  |  Imunizační D_A* = {d_imm:.2f} yr\n")
print(f"  {'D_A (yr)':>8}  {'LevDGap':>8}  {'DV01Gap':>8}  {'SCR_ir':>9}  {'SCR_sp':>9}  "
      f"{'SCR_mkt':>9}  {'SR':>7}  {'Dom':>4}")
_hr()

for d_a in demo_durs:
    e = evaluate_portfolio(d_a, 0.50, 0.040, base_curve, funding_ratio=1.15, corp_rating="BBB")
    tag = " *" if abs(d_a - d_imm) < 1e-6 else "  "
    print(f"  {e['mod_dur_a']:>8.2f}  {e['leverage_adjusted_dgap']:>+8.2f}  "
          f"{e['dv01_gap']:>+8.1f}  {e['scr_ir']:>9,.1f}  {e['scr_spread']:>9,.1f}  "
          f"{e['scr_market']:>9,.1f}  {e['solvency_ratio']:>6.1%}  {e['dominant_scenario']:<4}{tag}")
    demo_rows.append({
        "target_mod_dur_a":       round(e["mod_dur_a"], 4),
        "leverage_adjusted_dgap": round(e["leverage_adjusted_dgap"], 4),
        "dv01_gap":               round(e["dv01_gap"], 2),
        "own_funds_kczk":         round(e["own_funds"], 2),
        "scr_ir_kczk":            round(e["scr_ir"], 2),
        "scr_spread_kczk":        round(e["scr_spread"], 2),
        "scr_market_kczk":        round(e["scr_market"], 2),
        "solvency_ratio_pct":     f"{e['solvency_ratio']:.2%}",
        "dominant_scenario":      e["dominant_scenario"],
    })

print("\n  * Imunizační bod (DV01 Gap = 0): SCR_ir = 0, ale SCR_market je VYŠŠÍ než při")
print("    záporném duračním nesouladu (D_A = 6.0Y nebo 13.5Y) — Paradox imunizace!\n")


# ─────────────────────────────────────────────────────────────────────────────
# KROK 7: 4-FAKTOROVÝ EKONOMICKÝ BENCHMARK (20Y ECB+FRED MLE STUDENT-t & BOOTSTRAP)
# ─────────────────────────────────────────────────────────────────────────────

_section("MODUL 4 | EKONOMICKÝ VaR 99.5% BENCHMARK & KRIZOVÉ REPLAYE")

pca = compute_yield_curve_pca()
bench = EconomicBenchmark(
    base_curve, pca=pca,
    config=BenchmarkConfig(dependence_model="mle_student_t", calibration_mode="structural"),
)
bench_boot = EconomicBenchmark(
    base_curve, pca=pca,
    config=BenchmarkConfig(dependence_model="block_bootstrap", calibration_mode="structural"),
)
bench_emp = EconomicBenchmark(
    base_curve, pca=pca,
    config=BenchmarkConfig(dependence_model="mle_student_t", calibration_mode="empirical"),
)
diag = bench.calibration_diagnostics()

print(f"\n  ECB PCA ({pca['date_start']}–{pca['date_end']}, N={pca['n_months']}m): "
      f"PC1={pca['explained_variance_ratio'][0]:.1%}, "
      f"PC2={pca['explained_variance_ratio'][1]:.1%}, "
      f"PC3={pca['explained_variance_ratio'][2]:.1%}  "
      f"(Σ = {pca['explained_variance_cum3']:.2%})")
print(f"  4D MLE Student-t ({diag['n_1y_windows']} rolling 1Y windows): "
      f"ν̂ = {diag['mle_nu']:.2f}, ρ̂(ΔPC1, ΔBAA10Y) = {diag['empirical_pc1_spread_corr']:+.4f}")
print(f"  Structural mode: k_rates = {bench.k_rates:.4f} (10Y DN matched to Art. 167), "
      f"k_spread(BBB) = {bench.k_spread['BBB']:.4f} (5Y matched to Art. 176)\n")

print(f"  {'Bod (TMR=4%, BBB)':<28} {'SCR_mkt':>8} {'VaR(MLE)':>9} {'FR(MLE)':>8} {'FR(Boot)':>8} {'SF%BEL':>7}  {'Driver (MLE Structural)'}")
_hr()
for label, d_a, w_c, st in [
    ("Legacy 6Y (50% BBB, bullet)",    6.0,   0.50, "bullet"),
    ("Immunized (50% BBB, bullet)",    d_imm, 0.50, "bullet"),
    ("Immunized (50% BBB, barbell)",   d_imm, 0.50, "barbell"),
    ("Immunized (0% Corp, GOVT only)", d_imm, 0.00, "bullet"),
]:
    eb = bench.evaluate_economic_benchmark(d_a, w_c, 0.040, corp_rating="BBB", structure=st)
    et = bench_boot.evaluate_economic_benchmark(d_a, w_c, 0.040, corp_rating="BBB", structure=st)
    fr_m = "    ∞  " if not np.isfinite(eb["failure_ratio"]) else f"{eb['failure_ratio']:>7.2f}x"
    fr_b = "    ∞  " if not np.isfinite(et["failure_ratio"]) else f"{et['failure_ratio']:>7.2f}x"
    print(f"  {label:<28} {eb['scr_market']:>8,.1f} {eb['economic_var_995']:>9,.1f} "
          f"{fr_m} {fr_b} {eb['capital_shortfall_pct_bel']:>+6.2f}%  {eb['dominant_failure_driver']}")

cr_imm = run_crisis_replays(d_imm, 0.50, 0.040, base_curve, pca=pca, corp_rating="BBB", structure="bullet")
cr_leg = run_crisis_replays(6.0, 0.50, 0.040, base_curve, pca=pca, corp_rating="BBB", structure="bullet")
print(f"\n  Krizové replaye v imunizačním bodě (D_A*={d_imm:.2f}Y, 50% BBB, SCR_mkt={cr_imm['portfolio']['scr_market_base']:,.1f}):")
for cname in ("GFC_2008_FlightToQuality", "Inflation_2022_Stagflation", "PCA_Bear_Steepener_Twist"):
    cinfo = cr_imm[cname]
    ratio_str = "∞ (SCR=0)" if cinfo["loss_to_scr_ratio"] is None else f"{cinfo['loss_to_scr_ratio']:.2f}× SCR_mkt"
    extra = f" [{cinfo['worst_direction']}]" if "worst_direction" in cinfo else ""
    print(f"    • {cname:<28}: Loss = {cinfo['loss_kczk']:>9,.1f} KCZK  ({ratio_str}){extra}")
low_l = cr_leg["Low_Rate_Trap_2020"]
print(f"    • {'Low_Rate_Trap_2020 (6Y)':<28}: SCR_ir {low_l['scr_ir_base']:,.1f} → "
      f"{low_l['scr_ir_low_current']:,.1f} (2015) vs {low_l['scr_ir_low_review']:,.1f} (2027 Review); "
      f"RM +{low_l['rm_surge_pct']:.1f}% (Review relief {low_l['rm_review_relief_kczk']:,.1f})\n")


# ─────────────────────────────────────────────────────────────────────────────
# EXPORT VÝKAZŮ DO CSV
# ─────────────────────────────────────────────────────────────────────────────

summary_rows = [{
    "curve_model":           base_curve.label,
    "r_10y_pct":             f"{base_curve.spot_rate(10):.2%}",
    "ufr_pct":               f"{base_curve.ufr:.2%}",
    "bel_total_kczk":        round(bel_total, 2),
    "risk_margin_kczk":      round(rm_current, 2),
    "asset_mv_kczk":         round(asset_mv_total, 2),
    "own_funds_kczk":        round(bs["own_funds"], 2),
    "dv01_gap_kczk_per_bp":  round(dv01_gap_base, 2),
    "scr_ir_kczk":           round(scr_ir_val, 2),
    "scr_spread_kczk":       round(scr_sp_val, 2),
    "rho_ir_spread":         rho_val,
    "scr_market_kczk":       round(scr_mkt, 2),
    "solvency_ratio_pct":    f"{sr:.2%}",
    "status":                "COMPLIANT" if sr >= 1.0 else "NON-COMPLIANT",
}]

scr_rows = [
    {
        "component":    "SCR_interest_rate",
        "dominant":     ir["dominant_scenario"],
        "loss_up_kczk": round(ir["loss_up"], 2),
        "loss_dn_kczk": round(ir["loss_down"], 2),
        "scr_kczk":     round(scr_ir_val, 2),
    },
    {
        "component":    "SCR_spread",
        "dominant":     "N/A",
        "loss_up_kczk": "N/A",
        "loss_dn_kczk": "N/A",
        "scr_kczk":     round(scr_sp_val, 2),
    },
    {
        "component":    "SCR_market (aggregated)",
        "dominant":     f"rho={rho_val:.2f}",
        "loss_up_kczk": "N/A",
        "loss_dn_kczk": "N/A",
        "scr_kczk":     round(scr_mkt, 2),
    },
]

_section("MODELOVÉ VÝSTUPY (OUTPUT FILES)")
print()
_save_csv(liab_rows,       "liability_detail.csv")
_save_csv(asset_rows,      "asset_detail.csv")
_save_csv(bs_rows,         "balance_sheet.csv")
_save_csv(scr_rows,        "scr_detail.csv")
_save_csv(summary_rows,    "summary.csv")
_save_csv(sp["per_bond"],  "spread_detail.csv")
_save_csv(demo_rows,       "composite_alm_demo.csv")

print()
_hr("═")
print("  model_v1  —  výpočet úspěšně dokončen")
_hr("═")
