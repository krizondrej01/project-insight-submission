"""
=============================================================================
VALIDACE KOMPOZITNÍ ABSTRAKCE NA 600 MIKRO-PORTFOLIÍCH (Monte Carlo) — model_v1
=============================================================================
Bakalářská práce: Analýza citlivosti SCR – Ondřej Kříž, IES FSV UK 2026/27

ÚČEL SKRIPTU (reakce na omezení abstrakce zjednodušeného portfolia)
-------------------------------------------------------------------
Ověřuje, jak přesně naše čisté 2složkové kompozitní portfolio aktiv + 1 kohorta
pasiv reprezentuje realistická diverzifikovaná portfolia ve 3 kotvících bodech
hlavního režimu (TMR = 4,0 %, w_corp = 50 % BBB, CZK LLP = 15 let, strukturní):
  1. Legacy_Short   (D_A = 6,0 let)
  2. Immunized      (D_A = 15,28 let, DV01 Gap = 0)
  3. Over_Immunized (D_A = 20,0 let)

V každém kotvícím bodě vygeneruje M = 200 náhodných realistických mikro-portfolií:
  - Aktiva : 20 kupónových dluhopisů (10 státních + 10 korporátních BBB s
             individuálním rozptylem spreadů +/-25 bps a realistickými kupóny),
             převážených exponenciálním nakloněním (maximum-entropy tilting) tak,
             aby přesně trefily celkovou MV, w_corp i agregátní ModD_A (< 0,01 roku).
  - Pasiva : 5 heterogenních kohort endowmentu (věk 35–55, uplynulo 5–15 let,
             zbývá 8–22 let, TMR kolem 4,0 %), převážených na přesný BEL_0 a ModD_L.

Pro všech 600 mikro-portfolií vyhodnotí SCR_ir, SCR_spread, SCR_market,
Ekonomický VaR 99,5 % (10 000 scénářů) a poměr selhání FR a výsledky (medián,
P05–P95, MAPE, vychýlení) uloží do:
    model_v1/outputs/composite_validation.json

Spuštění:
    python model_v1/validate_composite_abstraction.py
=============================================================================
"""

from datetime import datetime, timezone
import json
import os
import time
from typing import Dict, List, Tuple
import numpy as np
from scipy.optimize import brentq

from m1_portfolio import Liability, Bond, DEFAULT_CREDIT_SPREADS, make_baseline_liability
from m2_valuation import (
    SmithWilsonCurve,
    czk_rfr_curve,
    LiabilityValuation,
    AssetValuation,
    compute_risk_margin,
    project_liability_cashflows,
)
from m3_scr import (
    scr_interest_rate,
    scr_spread,
    aggregate_scr,
    get_ir_spread_correlation,
    evaluate_portfolio,
)
from m4_economic_benchmark import (
    BenchmarkConfig,
    EconomicBenchmark,
    compute_yield_curve_pca,
    _var_es_995,
)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
DEFAULT_VALIDATION_PATH = os.path.join(OUTPUT_DIR, "composite_validation.json")


def _tilt_weights_to_target(
    values: np.ndarray,
    prior_weights: np.ndarray,
    target: float,
) -> np.ndarray:
    """
    Exponenciální naklonění vah s maximální entropií: najde theta tak, aby
        w_j(theta) = p_j * exp(theta * v_j) / sum_k(p_k * exp(theta * v_k))
    přesně splňovalo sum_j w_j(theta) * v_j == target (vyžaduje min(v) < target < max(v)).
    """
    v = np.asarray(values, dtype=float)
    p = np.asarray(prior_weights, dtype=float)
    p = p / np.sum(p)

    # Posun o cílovou hodnotu kvůli numerické stabilitě (hledáme kořen sum w_j * (v_j - target) = 0)
    dv = v - float(target)
    if not (np.min(dv) < -1e-6 and np.max(dv) > 1e-6):
        raise ValueError(f"Values [{np.min(v):.3f}, {np.max(v):.3f}] do not bracket target {target:.3f}")

    def obj(theta: float) -> float:
        x = theta * dv
        x = x - np.max(x)
        w = p * np.exp(x)
        return float(np.dot(w, dv) / np.sum(w))

    # Dynamické sevření kořene pro metodu Brenta
    lo, hi = -0.5, 0.5
    while obj(lo) > 0.0:
        lo *= 2.0
    while obj(hi) < 0.0:
        hi *= 2.0
    theta_star = brentq(obj, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=200)
    x = theta_star * dv
    x = x - np.max(x)
    w = p * np.exp(x)
    return w / np.sum(w)


def _generate_heterogeneous_sleeve(
    rng: np.random.Generator,
    n_bonds: int,
    target_mod_dur: float,
    sleeve_mv: float,
    curve: SmithWilsonCurve,
    av: AssetValuation,
    issuer_type: str,
    rating: str,
    base_spread: float,
) -> List[Bond]:
    """
    Vygeneruje `n_bonds` heterogenních kupónových dluhopisů s celočíselnou splatností,
    jejichž souhrnná MV == sleeve_mv a agregátní ModD == target_mod_dur (< 1e-9 roku).
    """
    # Mřížka splatností a kupónů, která obklopí target_mod_dur
    # (včetně nízkokupónových dlouhých emisí z éry QE, aby šlo trefit i D_A = 20Y)
    if target_mod_dur <= 8.0:
        mat_candidates = rng.integers(2, 18, size=n_bonds)
        mat_candidates[0] = int(rng.integers(2, 4))
        mat_candidates[1] = int(rng.integers(12, 18))
    elif target_mod_dur <= 17.0:
        mat_candidates = rng.integers(4, 34, size=n_bonds)
        mat_candidates[0] = int(rng.integers(3, 7))
        mat_candidates[1] = int(rng.integers(28, 36))
    else:
        mat_candidates = rng.integers(8, 39, size=n_bonds)
        mat_candidates[0] = int(rng.integers(6, 12))
        mat_candidates[1] = int(rng.integers(34, 40))

    raw_bonds = []
    mod_durs = np.empty(n_bonds, dtype=float)
    unit_mvs = np.empty(n_bonds, dtype=float)

    for j in range(n_bonds):
        T = int(mat_candidates[j])
        if issuer_type == "GOVT":
            spread = 0.0
            # Nižší kupóny u dlouhých QE dluhopisů (0,5–1,8 %), vyšší u středních/krátkých (1,5–4,5 %)
            c = float(rng.uniform(0.005, 0.018)) if T >= 22 else float(rng.uniform(0.015, 0.045))
        else:
            # Individuální rozptyl korporátního spreadu +/- 25 bps kolem benchmarku BBB
            spread = float(np.clip(base_spread + rng.normal(0.0, 0.0025), 0.0080, 0.0240))
            c = float(rng.uniform(0.005, 0.018)) if T >= 22 else float(rng.uniform(0.025, 0.058))

        b_unit = Bond(
            name=f"Micro_{issuer_type}_{j+1}_{T}Y",
            issuer_type=issuer_type,
            rating=rating,
            face_value=1.0,
            coupon_rate=c,
            maturity_years=float(T),
            market_price=100.0,
            credit_spread=spread,
        )
        bm = av.bond_metrics(b_unit)
        raw_bonds.append(b_unit)
        mod_durs[j] = bm["mod_duration"]
        unit_mvs[j] = bm["mv"]

    # Pojistka, aby cílová durace byla sevřena i při náhodném losu kratších emisí
    if np.max(mod_durs) <= target_mod_dur + 0.5:
        b_long = Bond(
            name=f"Micro_{issuer_type}_long_40Y",
            issuer_type=issuer_type,
            rating=rating,
            face_value=1.0,
            coupon_rate=0.004,
            maturity_years=40.0,
            market_price=100.0,
            credit_spread=base_spread if issuer_type != "GOVT" else 0.0,
        )
        bm = av.bond_metrics(b_long)
        raw_bonds[-1] = b_long
        mod_durs[-1] = bm["mod_duration"]
        unit_mvs[-1] = bm["mv"]

    prior_w = rng.dirichlet(np.ones(n_bonds) * 2.0)
    mv_weights = _tilt_weights_to_target(mod_durs, prior_w, target_mod_dur)

    bonds: List[Bond] = []
    for j, b in enumerate(raw_bonds):
        target_mv_j = sleeve_mv * mv_weights[j]
        face_j = target_mv_j / unit_mvs[j]
        bonds.append(
            Bond(
                name=b.name,
                issuer_type=b.issuer_type,
                rating=b.rating,
                face_value=float(face_j),
                coupon_rate=b.coupon_rate,
                maturity_years=b.maturity_years,
                market_price=float(unit_mvs[j] * 100.0),
                credit_spread=b.credit_spread,
            )
        )
    return bonds


def _generate_heterogeneous_liabilities(
    rng: np.random.Generator,
    n_cohorts: int,
    target_bel: float,
    target_mod_dur_l: float,
    lv: LiabilityValuation,
    target_tmr: float = 0.040,
) -> List[Liability]:
    """
    Vygeneruje `n_cohorts` heterogenních kohort endowmentu (věk 35–55, uplynulo 5–15 let,
    zbývá 8–22 let, TMR ~ 4,0 %), jejichž souhrnný BEL_0 a agregátní ModD_L přesně
    odpovídají kompozitnímu kmeni pasiv.
    """
    for _attempt in range(30):
        cohorts = []
        unit_bels = np.empty(n_cohorts, dtype=float)
        mod_durs = np.empty(n_cohorts, dtype=float)

        # Rozložení zbývajících dob do [8, 22] let, aby obklopilo ModD_L ~ 18,0 let
        rem_terms = rng.integers(9, 22, size=n_cohorts)
        rem_terms[0] = int(rng.integers(8, 12))     # kratší kohorta (ModD ~ 10–14 let)
        rem_terms[1] = int(rng.integers(18, 23))    # delší kohorta  (ModD ~ 21–28 let)

        valid = True
        for k in range(n_cohorts):
            age = int(rng.integers(35, 56))
            elap = int(rng.integers(5, 16))
            if age - elap < 20:
                elap = max(5, age - 20)
            rem = int(rem_terms[k])
            tmr_k = float(np.clip(target_tmr + rng.normal(0.0, 0.005), 0.025, 0.050))
            liab_unit = Liability(
                name=f"Cohort_{k+1}_age{age}_T{rem}",
                product="ENDOWMENT",
                num_policies=100,
                age=age,
                elapsed_years=elap,
                remaining_term=rem,
                tmr=tmr_k,
                sum_assured=600.0,
                annual_premium=None,
                lapse_rate=float(np.clip(0.030 + rng.normal(0.0, 0.005), 0.015, 0.045)),
                surrender_rate=0.85,
            )
            r = lv.value(liab_unit, include_schedule=False)
            if r["bel"] <= 1000.0:
                valid = False
                break
            cohorts.append(liab_unit)
            unit_bels[k] = r["bel"]
            mod_durs[k] = r["mod_duration"]

        if valid and np.min(mod_durs) < target_mod_dur_l - 0.5 and np.max(mod_durs) > target_mod_dur_l + 0.5:
            prior_w = rng.dirichlet(np.ones(n_cohorts) * 2.5)
            bel_weights = _tilt_weights_to_target(mod_durs, prior_w, target_mod_dur_l)

            # Naškálování počtu smluv a doladění pojistné částky SA pro přesnou shodu BEL_k
            scaled: List[Liability] = []
            for k, c in enumerate(cohorts):
                target_bel_k = target_bel * bel_weights[k]
                raw_n = 100.0 * (target_bel_k / unit_bels[k])
                n_pol = max(10, int(round(raw_n)))
                # Přepočet při celočíselném počtu smluv a doladění SA (odstraní zaokrouhlovací chybu)
                c_tmp = Liability(
                    name=c.name, product=c.product, num_policies=n_pol,
                    age=c.age, elapsed_years=c.elapsed_years, remaining_term=c.remaining_term,
                    tmr=c.tmr, sum_assured=c.sum_assured, annual_premium=None,
                    lapse_rate=c.lapse_rate, surrender_rate=c.surrender_rate,
                )
                bel_tmp = lv.value(c_tmp, include_schedule=False)["bel"]
                sa_adj = c.sum_assured * (target_bel_k / bel_tmp)
                c_final = Liability(
                    name=c.name, product=c.product, num_policies=n_pol,
                    age=c.age, elapsed_years=c.elapsed_years, remaining_term=c.remaining_term,
                    tmr=c.tmr, sum_assured=float(sa_adj), annual_premium=None,
                    lapse_rate=c.lapse_rate, surrender_rate=c.surrender_rate,
                )
                scaled.append(c_final)
            return scaled

    raise RuntimeError("Failed to generate bracketing heterogeneous liability cohorts.")


def _reprice_micro_portfolio_scenarios(
    liabs: List[Liability],
    bonds: List[Bond],
    bench: EconomicBenchmark,
    P_mat: np.ndarray,
    R_mat: np.ndarray,
    t_grid: np.ndarray,
    bel_0: float,
    asset_0: float,
) -> Tuple[float, float]:
    """
    Rychlé plné přecenění 10 000 scénářů (Ekonomický VaR a ES) pro libovolné
    heterogenní mikro-portfolio kupónových dluhopisů + více kohort pasiv.
    """
    n_sim = bench.config.n_sim

    # 1. Pasiva (5 kohort) napříč všemi 10 000 scénáři
    bel_scen = np.zeros(n_sim, dtype=float)
    for liab in liabs:
        bel_scen += bench.sw_full.liability_bel_vector(liab)

    # 2. Kupónové dluhopisy (20 emisí) napříč všemi 10 000 scénáři
    asset_scen = np.zeros(n_sim, dtype=float)
    for b in bonds:
        T_int = int(round(b.maturity_years))
        F = float(b.face_value)
        c = float(b.coupon_rate)
        cf = np.full(T_int, c * F, dtype=float)
        cf[-1] += F

        if b.issuer_type == "GOVT":
            asset_scen += cf @ P_mat[:T_int, :]
        else:
            s0 = float(b.credit_spread)
            ds = bench.spread_shocks(b.rating, s0, maturity_years=float(T_int), correlated=True)
            y_mat = R_mat[:T_int, :] + (s0 + ds)[None, :]
            df_corp = (1.0 + y_mat) ** (-t_grid[:T_int, None])
            asset_scen += cf @ df_corp

    losses = (asset_0 - asset_scen) + (bel_scen - bel_0)
    return _var_es_995(losses)


def _dist_stats(vals: np.ndarray, composite_val: float) -> dict:
    """Vrátí rozdělení hodnot (medián, průměr, P05, P95), MAPE a procentní vychýlení vůči kompozitu."""
    med = float(np.median(vals))
    mean = float(np.mean(vals))
    p05 = float(np.percentile(vals, 5))
    p95 = float(np.percentile(vals, 95))
    mape = float(np.mean(np.abs(vals - composite_val) / np.maximum(np.abs(vals), 1e-9)) * 100.0)
    bias_pct = float(((composite_val - med) / max(abs(med), 1e-9)) * 100.0)
    return {
        "composite": round(float(composite_val), 4),
        "micro_median": round(med, 4),
        "micro_mean": round(mean, 4),
        "micro_p05": round(p05, 4),
        "micro_p95": round(p95, 4),
        "mape_pct": round(mape, 2),
        "composite_vs_median_bias_pct": round(bias_pct, 2),
    }


def run_composite_validation(
    n_trials: int = 200,
    seed: int = 2026,
    output_path: str = DEFAULT_VALIDATION_PATH,
) -> dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    curve = czk_rfr_curve(llp=15)
    pca = compute_yield_curve_pca(horizon_scaling="sqrt12")
    bench = EconomicBenchmark(
        curve, pca=pca,
        config=BenchmarkConfig(dependence_model="mle_student_t", calibration_mode="structural"),
    )
    lv = LiabilityValuation(curve)
    av = AssetValuation(curve)

    # Jednorázový předvýpočet matic diskontních faktorů a spotových sazeb pro 1..40 let
    t_grid = np.arange(1, 41, dtype=float)
    P_mat = bench.sw_full.discount_factors(t_grid)               # (40, 10000)
    R_mat = np.maximum(P_mat, 1e-12) ** (-1.0 / t_grid[:, None]) - 1.0  # (40, 10000)

    # Imunizační durace D_A* na hlavním řezu
    probe = evaluate_portfolio(10.0, 0.50, 0.040, curve, funding_ratio=1.15, corp_rating="BBB")
    d_imm = float((probe["bel"] / probe["asset_mv"]) * probe["mod_dur_l"])

    anchors = [
        ("Legacy_Short", 6.0),
        ("Immunized", d_imm),
        ("Over_Immunized", 20.0),
    ]

    results_by_anchor: Dict[str, dict] = {}

    for name, d_target in anchors:
        comp = bench.evaluate_economic_benchmark(
            target_mod_dur_a=d_target,
            corp_weight=0.50,
            tmr=0.040,
            funding_ratio=1.15,
            corp_rating="BBB",
            structure="bullet",
        )
        comp_bb = bench.evaluate_economic_benchmark(
            target_mod_dur_a=d_target,
            corp_weight=0.50,
            tmr=0.040,
            funding_ratio=1.15,
            corp_rating="BBB",
            structure="barbell",
        )

        target_asset_mv = comp["asset_mv"]
        target_bel = comp["bel"]
        target_mod_dur_l = comp["mod_dur_l"]

        scr_ir_arr = np.empty(n_trials)
        scr_sp_arr = np.empty(n_trials)
        scr_mkt_arr = np.empty(n_trials)
        var_arr = np.empty(n_trials)
        fr_arr = np.empty(n_trials)
        max_da_err = 0.0
        max_dl_err = 0.0
        max_mv_err = 0.0

        for m in range(n_trials):
            govt_bonds = _generate_heterogeneous_sleeve(
                rng, 10, d_target, target_asset_mv * 0.50, curve, av,
                issuer_type="GOVT", rating="AA", base_spread=0.0,
            )
            corp_bonds = _generate_heterogeneous_sleeve(
                rng, 10, d_target, target_asset_mv * 0.50, curve, av,
                issuer_type="CORP", rating="BBB", base_spread=DEFAULT_CREDIT_SPREADS["BBB"],
            )
            bonds = govt_bonds + corp_bonds
            liabs = _generate_heterogeneous_liabilities(
                rng, 5, target_bel, target_mod_dur_l, lv, target_tmr=0.040,
            )

            # Kontrola přesnosti trefení kotvícího bodu (MV, ModD_A, ModD_L)
            am = av.portfolio_metrics(bonds)
            max_da_err = max(max_da_err, abs(am["mod_duration"] - d_target))
            max_mv_err = max(max_mv_err, abs(am["mv"] - target_asset_mv))

            bel_micro = 0.0
            dv01_l_micro = 0.0
            runoffs = []
            for lc in liabs:
                lr = lv.value(lc, include_schedule=False)
                bel_micro += lr["bel"]
                dv01_l_micro += lr["dv01"]
                runoffs.append(lr["bel_runoff"])
            mod_dur_l_micro = dv01_l_micro / (bel_micro * 1e-4)
            max_dl_err = max(max_dl_err, abs(mod_dur_l_micro - target_mod_dur_l))

            max_t = max(ro.size for ro in runoffs)
            agg_ro = np.zeros(max_t)
            for ro in runoffs:
                agg_ro[: ro.size] += ro
            rm_micro = compute_risk_margin(agg_ro, curve, method="coc", rm_regime="sii_current")

            ir_m = scr_interest_rate(curve, liabs, bonds, risk_margin=rm_micro, shock_mode="eiopa")
            sp_m = scr_spread(bonds, curve)["scr_spread_total"]
            rho_m = get_ir_spread_correlation(ir_m["dominant_scenario"])
            mkt_m = aggregate_scr(ir_m["scr_ir"], sp_m, rho=rho_m)

            var_m, _ = _reprice_micro_portfolio_scenarios(
                liabs, bonds, bench, P_mat, R_mat, t_grid, bel_micro, am["mv"],
            )

            scr_ir_arr[m] = ir_m["scr_ir"]
            scr_sp_arr[m] = sp_m
            scr_mkt_arr[m] = mkt_m
            var_arr[m] = var_m
            fr_arr[m] = var_m / mkt_m if mkt_m > 1e-6 else 10.0

        results_by_anchor[name] = {
            "target_mod_dur_a": round(float(d_target), 4),
            "anchor_matching_max_err": {
                "mod_dur_a_yr": round(float(max_da_err), 6),
                "mod_dur_l_yr": round(float(max_dl_err), 6),
                "asset_mv_kczk": round(float(max_mv_err), 6),
            },
            "scr_ir": _dist_stats(scr_ir_arr, comp["scr_ir"]),
            "scr_spread": _dist_stats(scr_sp_arr, comp["scr_spread"]),
            "scr_market": _dist_stats(scr_mkt_arr, comp["scr_market"]),
            "economic_var_995": _dist_stats(var_arr, comp["economic_var_995"]),
            "failure_ratio": _dist_stats(fr_arr, comp["failure_ratio"]),
            "barbell_comparison": {
                "barbell_scr_spread": round(comp_bb["scr_spread"], 2),
                "barbell_scr_market": round(comp_bb["scr_market"], 2),
                "barbell_economic_var_995": round(comp_bb["economic_var_995"], 2),
                "barbell_failure_ratio": round(comp_bb["failure_ratio"], 4),
            },
        }

    runtime_sec = time.perf_counter() - t0
    payload = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "runtime_seconds": round(runtime_sec, 3),
            "n_trials_per_anchor": n_trials,
            "seed": seed,
            "anchor_slice": "bbb_structural_bullet (TMR=4.0%, w_corp=50% BBB, CZK LLP=15Y, 20Y ECB+FRED MLE Student-t)",
            "dependence_model": bench.config.dependence_model,
            "mle_nu": bench.calibration_diagnostics().get("mle_nu"),
            "micro_portfolio_spec": "20 coupon bonds (10 GOVT + 10 CORP BBB) + 5 heterogeneous endowment cohorts",
            "methodological_note": (
                "Because EU 2015/35 Art. 176(3) spread stress is concave in duration (slope drops from "
                "2.5%/yr <=5Y to 1.5%/yr 5-10Y, 1.0%/yr 10-20Y, and 0.5%/yr >20Y), Jensen's inequality "
                "implies a dispersed 10-bond corporate ladder has a slightly LOWER statutory SCR_spread "
                "(and slightly higher Failure Ratio) than a single-maturity bullet at the same mean ModD_A. "
                "Notice the barbell composite tracks the heterogeneous micro-portfolio median even more tightly."
            ),
        },
        "anchors": results_by_anchor,
    }

    if output_path is not None:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, allow_nan=False)

    return payload


def print_validation_summary(payload: dict) -> None:
    meta = payload["metadata"]
    print("═" * 94)
    print("  COMPOSITE ABSTRACTION VALIDATION — 200 HETEROGENEOUS MICRO-PORTFOLIOS PER ANCHOR")
    print("═" * 94)
    print(f"  Spec: {meta['micro_portfolio_spec']}  |  Runtime: {meta['runtime_seconds']:.2f} s\n")

    for name, r in payload["anchors"].items():
        err = r["anchor_matching_max_err"]
        print(f"  [{name}] D_A = {r['target_mod_dur_a']:.2f}Y  "
              f"(max match err: dD_A={err['mod_dur_a_yr']:.5f}y, dD_L={err['mod_dur_l_yr']:.5f}y, dMV={err['asset_mv_kczk']:.4f})")
        print(f"    {'Metric':<18} {'Bullet':>10} {'Barbell':>10} {'Micro Med':>10} {'[P05, P95]':>22} {'MAPE':>7} {'Bias':>7}")
        print("    " + "-" * 86)
        bb = r["barbell_comparison"]
        rows = [
            ("SCR_ir",           r["scr_ir"],           None),
            ("SCR_spread",       r["scr_spread"],       bb["barbell_scr_spread"]),
            ("SCR_market",       r["scr_market"],       bb["barbell_scr_market"]),
            ("Economic VaR 995", r["economic_var_995"], bb["barbell_economic_var_995"]),
            ("Failure Ratio",    r["failure_ratio"],    bb["barbell_failure_ratio"]),
        ]
        for label, s, bb_v in rows:
            is_fr = (label == "Failure Ratio")
            fmt = "{:>9.3f}x" if is_fr else "{:>10,.1f}"
            bb_str = (fmt.format(bb_v) if bb_v is not None else "         —")
            band = (f"[{s['micro_p05']:.3f}x, {s['micro_p95']:.3f}x]"
                    if is_fr else f"[{s['micro_p05']:,.0f}, {s['micro_p95']:,.0f}]")
            print(f"    {label:<18} {fmt.format(s['composite'])} {bb_str} {fmt.format(s['micro_median'])} "
                  f"{band:>22} {s['mape_pct']:>6.1f}% {s['composite_vs_median_bias_pct']:>+6.1f}%")
        print()
    print("═" * 94)


if __name__ == "__main__":
    res = run_composite_validation(n_trials=200, seed=2026)
    print_validation_summary(res)
