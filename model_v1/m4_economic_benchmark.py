"""
=============================================================================
MODUL 4 — Empirický 20letý ekonomický benchmark ECB + FRED (model_v1)
=============================================================================
Bakalářská práce: Analýza citlivosti SCR – Ondřej Kříž, IES FSV UK 2026/27

ÚPLNĚ NOVÝ MODUL OPROTI PILOTU (`project_insight`):
  V pilotu byl pouze Standardní vzorec Solvency II bez nezávislého měřítka.
  Tento modul vytváří objektivní datový benchmark skutečného 1ročního rizika
  (Ekonomický VaR 99,5 % a Expected Shortfall), proti kterému v hypotézách
  H2–H4 testujeme selhávání Standardního vzorce napříč celou 3D plochou.

TŘI HLAVNÍ ČÁSTI MODULU
-----------------------
A. Načtení 20letých společných dat ECB + FRED (2005–2024) a SVD PCA:
   - Měsíční bezkupónové výnosy ECB EUR AAA (1Y–20Y, 240 měsíců) spárované s
     kreditními spready Moody's z databáze FRED (`BAA10Y`, `AAA10Y`), uložené
     lokálně v `model_v1/data/ecb_fred_joint_cache.json` pro 100% offline běh.
   - Rozklad PCA (Litterman & Scheinkman, 1991) extrahuje 3 ortogonální faktory:
     PC1 (úroveň, 84,6 %), PC2 (sklon/Twist, 12,5 %), PC3 (zakřivení, 2,2 %);
     dohromady vysvětlují 99,23 % historického rozptylu křivky.

B. Předřešený 10 000scénářový 4faktorový ekonomický benchmark (`EconomicBenchmark`):
   - Společný 1roční vektor šoků z = (dPC1, dPC2, dPC3, dS_corp) bez ručně
     vymyšlených krizových korelací:
       1. Hlavní model (`mle_student_t`): 4D mnohorozměrné Studentovo t-rozdělení
          odhadnuté metodou MLE (ECME, Liu & Rubin 1995) na 228 klouzavých
          ročních oknech (nu_hat = 3,33 -> těžké chvosty a závislost v extrémech).
       2. Robustnost (`block_bootstrap`): neparametrický 12měsíční cyklický blokový
          bootstrap přímo z historických změn bez jakýchkoli distribučních předpokladů.
       3. Citlivost (`regime_mixture`): volitelný 3režimový stresový model pro srovnání.
   - Dva režimy kalibrace:
       * `structural` (hlavní režim práce): srovná okrajové 99,5% šoky 10Y sazby
         a 5Y korporátního spreadu přesně na úroveň EU 2015/35, takže izoluje čistě
         strukturální selhání vzorce (neparalelní twisty + krizové korelace).
       * `empirical`: ponechává plnou neškálovanou 20letou volatilitu 2005–2024.
   - Využívá přesnou linearitu vah Smith–Wilson Z = W^{-1}(P_liq - mu) pro plné
     nelineární přecenění všech 10 000 scénářů pod 1 ms na bod.

C. Přehrání 4 konkrétních krizových scénářů (`run_crisis_replays`):
   - `GFC_2008_FlightToQuality` (pád sazeb + exploze spreadů),
   - `Inflation_2022_Stagflation` (prudký růst sazeb + rozšíření spreadů),
   - `PCA_Bear_Steepener_Twist` (čistý 3-sigma empirický twist PC2 bez spread šoku),
   - `Low_Rate_Trap_2020` (sazby 0,50 %: kolaps čl. 167(2) + nárůst CoC Risk Margin).
=============================================================================
"""

from dataclasses import dataclass, field, asdict, replace
import io
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

from m1_portfolio import Liability, Bond, DEFAULT_CREDIT_SPREADS, make_baseline_liability
from m2_valuation import (
    SmithWilsonCurve,
    czk_rfr_curve,
    LiabilityValuation,
    AssetValuation,
    DEFAULT_CZK_LIQUID_TENORS,
    DEFAULT_SCR_NH_RATIO,
    project_liability_cashflows,
    compute_risk_margin,
    build_composite_portfolio,
    _solve_zero_maturity,
)
from m3_scr import (
    evaluate_portfolio,
    scr_interest_rate,
    scr_spread,
    aggregate_scr,
    get_ir_spread_correlation,
    solvency_ratio,
    spread_stress_factor,
)


ECB_TENORS = (1, 2, 3, 5, 7, 10, 15, 20)
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DEFAULT_ECB_CACHE_PATH = os.path.join(DATA_DIR, "ecb_yields_cache.json")
DEFAULT_JOINT_CACHE_PATH = os.path.join(DATA_DIR, "ecb_fred_joint_cache.json")

# Ověřené záložní offline statistiky z 20leté řady ECB EUR AAA Svensson
# (2005-01 až 2024-12, N = 240 měsíců, 1Y–20Y) pro případ, že by chyběla
# lokální cache i připojení k internetu.
_FALLBACK_PCA = {
    "source": "offline_fallback_ecb_2005_2024",
    "tenors": list(ECB_TENORS),
    "n_months": 240,
    "date_start": "2005-01",
    "date_end": "2024-12",
    "explained_variance_ratio": [0.84610, 0.12460, 0.02160],
    "loadings": [
        [+0.2575, -0.4868, +0.6401],
        [+0.3274, -0.4681, +0.0500],
        [+0.3584, -0.3450, -0.2546],
        [+0.3811, -0.0873, -0.4171],
        [+0.3841, +0.0999, -0.3375],
        [+0.3783, +0.2671, -0.0971],
        [+0.3664, +0.3876, +0.2451],
        [+0.3577, +0.4309, +0.4069],
    ],
    "std_1y_sqrt12": [0.01700, 0.00652, 0.00272],
    "std_1y_empirical_12m": [0.02215, 0.00929, 0.00364],
}


# ---------------------------------------------------------------------------
# A. NAČÍTÁNÍ HISTORICKÝCH DAT ECB + FRED A SVD PCA
# ---------------------------------------------------------------------------

def _orthonormalize_pca_loadings(L: np.ndarray) -> np.ndarray:
    """Zajistí přesnou ortonormalitu a standardní znaménka dle Littermana & Scheinkmana (1991)."""
    Q, _ = np.linalg.qr(L)
    Q = Q[:, :3].copy()
    if Q[:, 0].mean() < 0.0:
        Q[:, 0] *= -1.0
    if (Q[-1, 1] - Q[0, 1]) < 0.0:
        Q[:, 1] *= -1.0
    # Zakřivení (PC3): křídla (1Y a 20Y) mínus střed (5Y, index 3) > 0
    belly_idx = min(3, Q.shape[0] - 1)
    if (0.5 * (Q[0, 2] + Q[-1, 2]) - Q[belly_idx, 2]) < 0.0:
        Q[:, 2] *= -1.0
    return Q


def fetch_ecb_yields(
    start_period: str = "2015-01-01",
    end_period: str = "2024-12-31",
    tenors: Sequence[int] = ECB_TENORS,
    cache_path: str = DEFAULT_ECB_CACHE_PATH,
    force_refresh: bool = False,
    timeout: int = 60,
) -> dict:
    """
    Stáhne měsíční (konec měsíce) spotové sazby EUR AAA z ECB Data Portal SDMX API
    a uloží je do lokální JSON cache. V offline režimu načítá cache nebo záložní data.
    """
    if (not force_refresh) and os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("tenors") == list(tenors) and len(cached.get("rates", [])) >= 60:
            return cached

    try:
        import time as _time
        import requests
        import pandas as pd

        series_str = "+".join(f"SR_{int(t)}Y" for t in tenors)
        url = f"https://data-api.ecb.europa.eu/service/data/YC/B.U2.EUR.4F.G_N_A.SV_C_YM.{series_str}"
        resp = None
        last_exc = None
        for attempt in range(4):
            try:
                resp = requests.get(
                    url,
                    params={"startPeriod": start_period, "endPeriod": end_period, "detail": "dataonly"},
                    headers={"Accept": "text/csv"},
                    timeout=timeout,
                )
                if resp.status_code == 200 and "OBS_VALUE" in resp.text[:200]:
                    break
                last_exc = RuntimeError(f"HTTP {resp.status_code}")
            except Exception as exc:
                last_exc = exc
            _time.sleep(2.0 * (attempt + 1))
        if resp is None or resp.status_code != 200 or "OBS_VALUE" not in resp.text[:200]:
            raise last_exc or RuntimeError("ECB SDMX fetch failed")

        df = pd.read_csv(io.StringIO(resp.text), usecols=["DATA_TYPE_FM", "TIME_PERIOD", "OBS_VALUE"])
        df["TIME_PERIOD"] = pd.to_datetime(df["TIME_PERIOD"])
        piv = df.pivot(index="TIME_PERIOD", columns="DATA_TYPE_FM", values="OBS_VALUE").sort_index()
        cols = [f"SR_{int(t)}Y" for t in tenors]
        piv = piv[cols].dropna()

        # Převzorkování na konec měsíce a převod z % na desetinné číslo
        monthly = piv.resample("ME").last().dropna() / 100.0
        payload = {
            "source": "ECB Data Portal SDMX (YC/B.U2.EUR.4F.G_N_A.SV_C_YM)",
            "start_period": start_period,
            "end_period": end_period,
            "tenors": [int(t) for t in tenors],
            "dates": [d.strftime("%Y-%m") for d in monthly.index],
            "rates": [[round(float(v), 6) for v in row] for row in monthly.to_numpy()],
        }

        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return payload

    except Exception as exc:
        if os.path.exists(cache_path):
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {
            "source": f"offline_fallback ({type(exc).__name__})",
            "tenors": [int(t) for t in tenors],
            "dates": [],
            "rates": [],
        }


def fetch_ecb_fred_joint_data(
    start_period: str = "2005-01-01",
    end_period: str = "2024-12-31",
    tenors: Sequence[int] = ECB_TENORS,
    cache_path: str = DEFAULT_JOINT_CACHE_PATH,
    force_refresh: bool = False,
    timeout: int = 25,
) -> dict:
    """
    Načte (z lokální cache, případně stáhne přes API) spárovaný 20letý měsíční dataset:
      - ECB EUR AAA bezkupónové spotové sazby (1Y–20Y, konec měsíce, desetinně),
      - FRED Moody's Seasoned Baa a Aaa korporátní spready nad 10Y Treasury
        (`BAA10Y`, `AAA10Y`, konec měsíce, desetinně).

    Archivováno v `model_v1/data/ecb_fred_joint_cache.json` pro 100% offline reprodukovatelnost.
    """
    if (not force_refresh) and os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if (
            cached.get("tenors") == list(tenors)
            and len(cached.get("ecb_rates", [])) >= 200
            and len(cached.get("fred_baa10y", [])) == len(cached.get("ecb_rates", []))
        ):
            return cached

    try:
        import time as _time
        import requests
        import pandas as pd

        # 1. Stažení denních spreadů FRED BAA10Y a AAA10Y a převzorkování na konec měsíce
        fred_series = {}
        for sid in ("BAA10Y", "AAA10Y"):
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd=2004-09-01"
            r = requests.get(url, timeout=timeout)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
            df.columns = ["DATE", sid]
            df["DATE"] = pd.to_datetime(df["DATE"])
            df[sid] = pd.to_numeric(df[sid], errors="coerce") / 100.0
            m = df.set_index("DATE")[sid].dropna().resample("ME").last()
            m.index = m.index.strftime("%Y-%m")
            fred_series[sid] = m

        # 2. Stažení 20leté křivky ECB EUR AAA po 4letých blocích kvůli stabilitě API
        series_str = "+".join(f"SR_{int(t)}Y" for t in tenors)
        cols = [f"SR_{int(t)}Y" for t in tenors]
        chunks = [
            (start_period, "2008-12-31"),
            ("2009-01-01", "2012-12-31"),
            ("2013-01-01", "2016-12-31"),
            ("2017-01-01", "2020-12-31"),
            ("2021-01-01", end_period),
        ]
        ecb_parts = []
        for s_per, e_per in chunks:
            url = f"https://data-api.ecb.europa.eu/service/data/YC/B.U2.EUR.4F.G_N_A.SV_C_YM.{series_str}"
            resp = None
            last_exc = None
            for attempt in range(4):
                try:
                    resp = requests.get(
                        url,
                        params={"startPeriod": s_per, "endPeriod": e_per, "detail": "dataonly"},
                        headers={"Accept": "text/csv"},
                        timeout=timeout,
                    )
                    if resp.status_code == 200 and "OBS_VALUE" in resp.text[:300]:
                        break
                    last_exc = RuntimeError(f"HTTP {resp.status_code}")
                except Exception as exc:
                    last_exc = exc
                _time.sleep(1.5 * (attempt + 1))
            if resp is None or resp.status_code != 200 or "OBS_VALUE" not in resp.text[:300]:
                raise last_exc or RuntimeError(f"ECB SDMX fetch failed for {s_per}..{e_per}")

            df = pd.read_csv(io.StringIO(resp.text), usecols=["DATA_TYPE_FM", "TIME_PERIOD", "OBS_VALUE"])
            df["TIME_PERIOD"] = pd.to_datetime(df["TIME_PERIOD"])
            df["OBS_VALUE"] = pd.to_numeric(df["OBS_VALUE"], errors="coerce")
            piv = df.pivot(index="TIME_PERIOD", columns="DATA_TYPE_FM", values="OBS_VALUE").sort_index()
            monthly = piv[cols].dropna().resample("ME").last().dropna() / 100.0
            monthly.index = monthly.index.strftime("%Y-%m")
            ecb_parts.append(monthly)

        ecb_df = pd.concat(ecb_parts).sort_index()
        ecb_df = ecb_df[~ecb_df.index.duplicated(keep="last")]
        joint = ecb_df.join(pd.DataFrame(fred_series), how="inner").dropna().sort_index()

        payload = {
            "source": "ECB Data Portal SDMX (YC/B.U2.EUR.4F.G_N_A.SV_C_YM) + FRED (BAA10Y, AAA10Y)",
            "date_start": str(joint.index[0]),
            "date_end": str(joint.index[-1]),
            "n_months": int(len(joint)),
            "tenors": [int(t) for t in tenors],
            "dates": [str(d) for d in joint.index],
            "ecb_rates": [[round(float(v), 6) for v in row] for row in joint[cols].to_numpy()],
            "fred_baa10y": [round(float(v), 6) for v in joint["BAA10Y"].to_numpy()],
            "fred_aaa10y": [round(float(v), 6) for v in joint["AAA10Y"].to_numpy()],
        }

        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return payload

    except Exception as exc:
        if os.path.exists(cache_path):
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {
            "source": f"offline_fallback ({type(exc).__name__})",
            "tenors": [int(t) for t in tenors],
            "dates": [],
            "ecb_rates": [],
            "fred_baa10y": [],
            "fred_aaa10y": [],
        }


def compute_yield_curve_pca(
    ecb_data: Optional[dict] = None,
    cache_path: str = DEFAULT_JOINT_CACHE_PATH,
    horizon_scaling: str = "sqrt12",
) -> dict:
    """
    Spočítá rozklad hlavních komponent (PCA dle Littermana & Scheinkmana, 1991)
    metodou SVD na centrovaných měsíčních změnách bezkupónových sazeb EUR AAA
    (výchozí 20letá historie `2005-01` až `2024-12`, 240 měsíců).

    Vrací obě roční směrodatné odchylky:
      - `std_1y_sqrt12`        : měsíční std * sqrt(12) (i.i.d. základ),
      - `std_1y_empirical_12m` : empirická std klouzavých 12měsíčních změn.
    """
    if ecb_data is None:
        if cache_path == DEFAULT_JOINT_CACHE_PATH or os.path.basename(cache_path) == "ecb_fred_joint_cache.json":
            ecb_data = fetch_ecb_fred_joint_data(cache_path=cache_path)
        else:
            ecb_data = fetch_ecb_yields(cache_path=cache_path)

    raw_rates = ecb_data.get("ecb_rates", ecb_data.get("rates", []))
    rates = np.asarray(raw_rates, dtype=float)
    tenors = np.asarray(ecb_data.get("tenors", ECB_TENORS), dtype=float)

    if rates.ndim == 2 and rates.shape[0] >= 24:
        dR = np.diff(rates, axis=0)
        dR_c = dR - dR.mean(axis=0, keepdims=True)
        _, S, Vt = np.linalg.svd(dR_c, full_matrices=False)
        var_exp = (S ** 2) / np.sum(S ** 2)

        L = _orthonormalize_pca_loadings(Vt[:3].T)
        scores_m = dR_c @ L
        std_1y_sqrt12 = scores_m.std(axis=0, ddof=1) * np.sqrt(12.0)

        # Empirické 12měsíční změny promítnuté na stejné ortogonální vlastní vektory L
        dR_12 = rates[12:] - rates[:-12]
        dR_12_c = dR_12 - dR_12.mean(axis=0, keepdims=True)
        scores_12 = dR_12_c @ L
        std_1y_emp = scores_12.std(axis=0, ddof=1)

        dates = ecb_data.get("dates", [])
        date_start = dates[0] if dates else "2005-01"
        date_end = dates[-1] if dates else "2024-12"
        n_months = int(rates.shape[0])
        source = ecb_data.get("source", "ECB SDMX + FRED")
    else:
        L = _orthonormalize_pca_loadings(np.asarray(_FALLBACK_PCA["loadings"], dtype=float))
        var_exp = np.asarray(_FALLBACK_PCA["explained_variance_ratio"], dtype=float)
        std_1y_sqrt12 = np.asarray(_FALLBACK_PCA["std_1y_sqrt12"], dtype=float)
        std_1y_emp = np.asarray(_FALLBACK_PCA["std_1y_empirical_12m"], dtype=float)
        date_start = _FALLBACK_PCA["date_start"]
        date_end = _FALLBACK_PCA["date_end"]
        n_months = _FALLBACK_PCA["n_months"]
        source = _FALLBACK_PCA["source"]

    active_std = std_1y_sqrt12 if horizon_scaling == "sqrt12" else std_1y_emp

    return {
        "source": source,
        "date_start": date_start,
        "date_end": date_end,
        "n_months": n_months,
        "tenors": tenors,
        "loadings": L,                                  # shape (M, 3): columns PC1, PC2, PC3
        "explained_variance_ratio": var_exp[:3],        # top 3 PCs
        "explained_variance_cum3": float(np.sum(var_exp[:3])),
        "std_1y_sqrt12": std_1y_sqrt12,                 # shape (3,) in decimal
        "std_1y_empirical_12m": std_1y_emp,             # shape (3,) in decimal
        "active_scaling": horizon_scaling,
        "active_std_1y": active_std,
    }


def fit_multivariate_student_t_mle(
    Y: np.ndarray,
    nu_bounds: Tuple[float, float] = (2.5, 50.0),
    max_iter: int = 150,
    tol: float = 1e-10,
) -> dict:
    """
    Odhad maximální věrohodnosti (algoritmus ECME, Liu & Rubin 1995) pro centrované
    p-rozměrné mnohorozměrné Studentovo t-rozdělení t_p(0, Sigma, nu) na pozorovaných
    ročních změnách rizikových faktorů Y o rozměru (n, p).

    Nulový drift mu = 0 odpovídá standardní praxi 1ročního VaR v Solvency II;
    pozitivně definitní rozptylová matice Sigma i stupně volnosti nu (tloušťka chvostů)
    se odhadují přímo z dat bez ručně nastavovaných krizových parametrů.
    """
    X = np.asarray(Y, dtype=float)
    if X.ndim != 2 or X.shape[0] < X.shape[1] + 2:
        raise ValueError(f"Expected 2D matrix with n > p + 1, got shape {X.shape}")
    n, p = X.shape

    Sigma = (X.T @ X) / float(n) + 1e-12 * np.eye(p)
    nu = 6.0
    converged = False
    ll_final = -np.inf
    n_iter = 0

    for it in range(1, max_iter + 1):
        n_iter = it
        inv_S = np.linalg.inv(Sigma)
        delta = np.einsum("ij,jk,ik->i", X, inv_S, X)

        # E-krok (váhy) a M-krok (aktualizace rozptylové matice Sigma)
        w = (nu + p) / (nu + delta)
        Sigma_new = ((X.T * w) @ X) / float(n) + 1e-12 * np.eye(p)
        Sigma_new = 0.5 * (Sigma_new + Sigma_new.T)

        # CM-krok: přesná maximalizace log-věrohodnosti Studentova t-rozdělení pro nu
        inv_Sn = np.linalg.inv(Sigma_new)
        delta_n = np.einsum("ij,jk,ik->i", X, inv_Sn, X)
        _, logdet = np.linalg.slogdet(Sigma_new)

        def _neg_loglik(v: float) -> float:
            const = (
                gammaln(0.5 * (v + p))
                - gammaln(0.5 * v)
                - 0.5 * p * np.log(v * np.pi)
                - 0.5 * logdet
            )
            return -float(n * const - 0.5 * (v + p) * np.sum(np.log1p(delta_n / v)))

        opt = minimize_scalar(_neg_loglik, bounds=nu_bounds, method="bounded")
        nu_new = float(opt.x)
        ll_final = float(-opt.fun)

        if np.max(np.abs(Sigma_new - Sigma)) < tol and abs(nu_new - nu) < 1e-7:
            Sigma, nu = Sigma_new, nu_new
            converged = True
            break
        Sigma, nu = Sigma_new, nu_new

    scale_std = np.sqrt(np.diag(Sigma))
    corr = Sigma / np.outer(scale_std, scale_std)
    corr = np.clip(0.5 * (corr + corr.T), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    return {
        "sigma": Sigma,
        "corr": corr,
        "scale_std": scale_std,
        "nu": float(nu),
        "loglik": float(ll_final),
        "n_obs": int(n),
        "converged": bool(converged),
        "n_iter": int(n_iter),
    }


# ---------------------------------------------------------------------------
# B. 4FAKTOROVÝ EKONOMICKÝ BENCHMARK KAPITÁLU (10 000 SCÉNÁŘŮ)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BenchmarkConfig:
    """
    Konfigurace 1ročního 4faktorového ekonomického benchmarku:
    z = (dPC1, dPC2, dPC3, dS_corp).

    - Výchozí model závislosti: `"mle_student_t"` (odhad přímo z 20letých dat ECB+FRED).
    - Robustnostní kontrola: `"block_bootstrap"` (neparametrické 12měsíční bloky).
    - Volitelný citlivostní model `"regime_mixture"` používá parametry níže jen při
      explicitním zapnutí; v hlavních výsledcích (MLE Student-t a Bootstrap) se nepoužívají.
    """
    n_sim: int = 10_000
    seed: int = 42
    horizon_scaling: str = "sqrt12"
    dependence_model: str = "mle_student_t"   # "mle_student_t" (hlavní) | "block_bootstrap" | "regime_mixture"
    calibration_mode: str = "empirical"       # "empirical" (plná 20Y data) | "structural" (okraje na EU 2015/35)
    nu_bounds: Tuple[float, float] = (2.5, 50.0)

    # Parametry volitelného 3režimového stresového modelu (použity POUZE při dependence_model == "regime_mixture")
    w_normal: float = 0.80
    w_ftq_crisis: float = 0.12      # Flight-to-Quality (GFC 2008 / COVID 2020)
    w_stagflation: float = 0.08     # Stagflace / inflační šok (2022)

    # Násobky volatility vůči celovzorkové sqrt(12) ECB PCA směrodatné odchylce
    normal_pc1_vol_mult: float = 0.70
    normal_twist_vol_mult: float = 0.80

    ftq_pc1_vol_mult: float = 1.25
    ftq_twist_vol_mult: float = 1.25
    ftq_pc1_drift_sigma: float = -0.50   # pokles sazeb v recesi

    stag_pc1_vol_mult: float = 1.35
    stag_twist_vol_mult: float = 1.35
    stag_pc1_drift_sigma: float = +0.85  # skok sazeb při inflačním šoku

    # Korelace sazby-spready rho(dPC1, dS_corp) pro volitelný 3režimový model
    rho_normal: float = -0.15
    rho_ftq_crisis: float = -0.75   # sazby padají A spready explodují (rozbíjí čl. 164 rho=0,50)
    rho_stagflation: float = +0.60  # sazby rostou A spready se rozšiřují (rozbíjí čl. 164 rho=0,00)

    # Roční směrodatná odchylka 5Y korporátního spreadu pro volitelný 3režimový model
    spread_vol_normal: Dict[str, float] = field(default_factory=lambda: {
        "AAA": 0.0012,   #  12 bps
        "AA":  0.0019,   #  19 bps
        "A":   0.0030,   #  30 bps
        "BBB": 0.0055,   #  55 bps
        "BB":  0.0110,   # 110 bps
        "B":   0.0200,
        "CCC": 0.0350,
    })

    # Empirické tlumení volatility spreadu pro splatnosti T > 5Y: min(1.0, (5/T)^gamma)
    # Odráží návrat dlouhodobých spreadů k průměru (konzistentní s konkávním čl. 176(3))
    spread_maturity_atten_gamma: float = 0.30

    # Krizový drift a násobky volatility spreadu (jen pro volitelný 3režimový model)
    ftq_spread_drift_mult: float = 1.40
    ftq_spread_vol_mult: float = 2.00
    stag_spread_drift_mult: float = 1.00
    stag_spread_vol_mult: float = 1.50

    def to_dict(self) -> dict:
        return asdict(self)


def _var_es_995(losses: np.ndarray) -> Tuple[float, float]:
    """
    Rychlý výpočet 99,5% Value-at-Risk (51. nejhorší rok z 10 000) a Expected Shortfall
    pomocí `np.partition` v čase O(N). Výstup je zdola omezen nulou.
    """
    n = losses.size
    k = int(np.ceil(0.995 * n)) - 1
    k = min(max(k, 0), n - 1)
    part = np.partition(losses, k)
    var_995 = float(part[k])
    tail = part[k:]
    es_995 = float(np.mean(tail))
    return max(0.0, var_995), max(0.0, es_995)


class _PreSolvedSmithWilsonScenarios:
    """
    Uchovává předřešené maticové váhy Smith–Wilson přes všech N_sim scénářů
    pro zadanou základní křivku a matici změn likvidních sazeb `dR_liq` (N_sim x M).

    Využívá přesnou linearitu Smith–Wilson:
        Z = W_uu^{-1} @ (P_liq - mu)    [rozměr (M, N_sim)]
    takže výpočet diskontních faktorů P^{(m)}(t) pro K splatností je jediné maticové násobení.
    """

    def __init__(self, base_curve: SmithWilsonCurve, dR_liq: np.ndarray):
        self.base_curve = base_curve
        self.n_sim = int(dR_liq.shape[0])
        u = base_curve.liquid_tenors
        omega = base_curve.omega

        # Likvidní nulové sazby ve scénářích (pojistné dno -2,5 % pro platné diskontní faktory)
        r_liq_scen = np.maximum(
            base_curve.liquid_rates[None, :] + base_curve.va + dR_liq,
            -0.025,
        )  # (N_sim, M)
        P_liq = (1.0 + r_liq_scen.T) ** (-u[:, None])   # (M, N_sim)
        mu = np.exp(-omega * u)[:, None]                # (M, 1)

        W_uu = base_curve._wilson_matrix(u)
        Z = np.linalg.solve(W_uu, P_liq - mu)           # (M, N_sim)

        # Přednásobené váhy pro rychlé vyhodnocení: E_Z = exp(-omega * u) * Z
        self._exp_neg_wu_Z = np.exp(-omega * u)[:, None] * Z
        self._liab_df_cache: Dict[int, np.ndarray] = {}

    def discount_factors(self, tenors: np.ndarray) -> np.ndarray:
        """
        Vrátí přesné diskontní faktory Smith–Wilson napříč všemi N_sim scénáři.
        Vstup `tenors`: 1D pole (K,). Výstup: matice (K, N_sim).
        """
        t_arr = np.asarray(tenors, dtype=float)
        u = self.base_curve.liquid_tenors
        alpha = self.base_curve.alpha
        omega = self.base_curve.omega

        t_col = t_arr[:, None]
        u_row = u[None, :]
        t_min = np.minimum(t_col, u_row)
        heart = alpha * t_min - 0.5 * (
            np.exp(-alpha * np.abs(t_col - u_row)) - np.exp(-alpha * (t_col + u_row))
        )  # (K, M)

        return np.exp(-omega * t_col) * (1.0 + heart @ self._exp_neg_wu_Z)

    def spot_rates_single_tenor(self, T: float) -> np.ndarray:
        """Vrátí přesné spotové sazby r_f^{(m)}(T) o délce N_sim pro spojitou splatnost T."""
        p = self.discount_factors(np.array([float(T)], dtype=float))[0]
        return np.maximum(p, 1e-12) ** (-1.0 / float(T)) - 1.0

    def liability_bel_vector(self, liab: Liability) -> np.ndarray:
        """Spočítá přesné stresované BEL^{(m)} přes všech N_sim scénářů jediným BLAS součinem."""
        proj = project_liability_cashflows(liab)
        T = int(proj["t_end"].size)
        P_end = self._liab_df_cache.get(T)
        if P_end is None:
            P_end = self.discount_factors(proj["t_end"])  # (T, N_sim)
            self._liab_df_cache[T] = P_end

        cf_start = proj["cf_start"]
        cf_end = proj["cf_end"]
        bel_scen = cf_start[0] + cf_end @ P_end
        if T > 1:
            bel_scen = bel_scen + cf_start[1:] @ P_end[:-1, :]
        return bel_scen


class EconomicBenchmark:
    """
    Předřešený 10 000scénářový 4faktorový benchmark ekonomického kapitálu.

    Podporuje tři modely závislosti (všechny z 20letých dat ECB + FRED 2005–2024):
      - `"mle_student_t"`   (HLAVNÍ): centrované 4D Studentovo t-rozdělení odhadnuté
                            metodou MLE (ECME) na klouzavých ročních změnách
                            (dPC1, dPC2, dPC3, dBAA10Y). Žádné ručně tipované váhy.
      - `"block_bootstrap"`: neparametrický cyklický 12měsíční blokový bootstrap přímo
                            z historických měsíčních změn ECB + FRED.
      - `"regime_mixture"` : volitelný 3režimový stresový model pro srovnání citlivosti.

    Při inicializaci jednou předpočítá 3 vrstvy scénářů (Common Random Numbers) pro
    rozklad příčin selhání Standardního vzorce:
      1. `full`               : PC1 + PC2 + PC3 + společně závislý spread (plné riziko),
      2. `nonparallel_nocorr` : PC1 + PC2 + PC3 + nezávislý spread (efekt twistů),
      3. `parallel_only`      : pouze PC1 + nezávislý spread (paralelní základ).
    """

    def __init__(
        self,
        base_curve: SmithWilsonCurve,
        pca: Optional[dict] = None,
        config: Optional[BenchmarkConfig] = None,
        cache_path: str = DEFAULT_JOINT_CACHE_PATH,
        joint_data: Optional[dict] = None,
    ):
        self.base_curve = base_curve
        self.config = config if config is not None else BenchmarkConfig()
        self.joint_data = (
            joint_data
            if joint_data is not None
            else fetch_ecb_fred_joint_data(cache_path=DEFAULT_JOINT_CACHE_PATH)
        )
        self.pca = pca if pca is not None else compute_yield_curve_pca(
            ecb_data=self.joint_data if cache_path == DEFAULT_JOINT_CACHE_PATH else None,
            cache_path=cache_path,
            horizon_scaling=self.config.horizon_scaling,
        )

        # Přemapování 8splatnostních ECB PCA vah na `base_curve.liquid_tenors` (přesně nebo lineární interpolací)
        L_ecb = np.asarray(self.pca["loadings"], dtype=float)
        t_ecb = np.asarray(self.pca["tenors"], dtype=float)
        t_curve = base_curve.liquid_tenors
        if t_curve.shape == t_ecb.shape and np.allclose(t_curve, t_ecb):
            self.loadings_curve = L_ecb.copy()
        else:
            L_interp = np.column_stack([np.interp(t_curve, t_ecb, L_ecb[:, k]) for k in range(3)])
            self.loadings_curve = L_interp

        self.std_pc = np.asarray(self.pca["active_std_1y"], dtype=float)  # (3,)
        self._prepare_joint_history()
        self._generate_and_presolve()

        # Cache pro bleskové vyhodnocení 3D mřížky (~0,3 ms na bod)
        self._bel_cache: Dict[tuple, Tuple[np.ndarray, np.ndarray]] = {}
        self._asset_ret_cache: Dict[tuple, dict] = {}

    def _prepare_joint_history(self) -> None:
        """Sestaví 1měsíční a klouzavé 12měsíční společné řady (dPC1, dPC2, dPC3, dBAA10Y)."""
        L_ecb = np.asarray(self.pca["loadings"], dtype=float)
        rates = np.asarray(self.joint_data.get("ecb_rates", []), dtype=float)
        baa = np.asarray(self.joint_data.get("fred_baa10y", []), dtype=float)
        aaa = np.asarray(self.joint_data.get("fred_aaa10y", []), dtype=float)

        if rates.ndim != 2 or rates.shape[0] < 36 or baa.size != rates.shape[0]:
            raise RuntimeError(
                "Aligned 20-year ECB + FRED joint dataset is missing or too short "
                f"(expected >= 36 months in {DEFAULT_JOINT_CACHE_PATH})."
            )

        self.n_months_joint = int(rates.shape[0])
        self.date_start_joint = str(self.joint_data.get("date_start", "2005-01"))
        self.date_end_joint = str(self.joint_data.get("date_end", "2024-12"))

        # 1měsíční změny pro cyklický 12měsíční blokový bootstrap
        dR_1m = np.diff(rates, axis=0)
        self._dpc_1m = dR_1m @ L_ecb               # (T-1, 3)
        self._dbaa_1m = np.diff(baa)               # (T-1,)

        # Klouzavé 12měsíční společné změny pro 4D MLE Studentovo t-rozdělení
        dR_12 = rates[12:] - rates[:-12]
        dPC_12 = dR_12 @ L_ecb                     # (T-12, 3)
        dBAA_12 = baa[12:] - baa[:-12]             # (T-12,)
        dAAA_12 = aaa[12:] - aaa[:-12] if aaa.size == rates.shape[0] else 0.45 * dBAA_12

        self._Y_12 = np.column_stack([dPC_12, dBAA_12])  # (T-12, 4)
        self.n_1y_windows = int(self._Y_12.shape[0])
        self.empirical_aaa_to_baa_ratio = float(
            np.std(dAAA_12, ddof=1) / max(np.std(dBAA_12, ddof=1), 1e-9)
        )
        self.empirical_sample_corr = np.corrcoef(self._Y_12, rowvar=False)

    def _generate_and_presolve(self) -> None:
        """Vygeneruje reprodukovatelné CRN scénáře a jednorázově předřeší Smith–Wilson matice."""
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)
        n = cfg.n_sim
        dep = cfg.dependence_model

        self.regimes: Optional[np.ndarray] = None
        self.mle_fit: Optional[dict] = None

        if dep == "mle_student_t":
            fit = fit_multivariate_student_t_mle(self._Y_12, nu_bounds=cfg.nu_bounds)
            self.mle_fit = fit
            Sigma = fit["sigma"]
            nu = fit["nu"]
            L_chol = np.linalg.cholesky(Sigma)

            # Společné tahy ze 4D Studentova t-rozdělení: X = (G @ L^T) * sqrt(nu / U)
            G_joint = rng.standard_normal((n, 4))
            U_joint = rng.chisquare(df=nu, size=n)
            scale_joint = np.sqrt(nu / U_joint)
            X_full = (G_joint @ L_chol.T) * scale_joint[:, None]

            pc_shocks_raw = X_full[:, :3]
            self._spread_base_full = X_full[:, 3]

            # Shodné okrajové t(nu) rozdělení spreadu, ale nezávislé na úrokových sazbách (pro rozklad)
            G_sp_ind = rng.standard_normal(n)
            U_sp_ind = rng.chisquare(df=nu, size=n)
            self._spread_base_nocorr = np.sqrt(Sigma[3, 3]) * G_sp_ind * np.sqrt(nu / U_sp_ind)

            aaa_r = self.empirical_aaa_to_baa_ratio
            self._spread_rel_scale = {
                "AAA": aaa_r,
                "AA":  0.5 * (aaa_r + 0.62),
                "A":   0.62,
                "BBB": 1.00,
                "BB":  1.80,
                "B":   3.00,
                "CCC": 4.50,
            }

        elif dep == "block_bootstrap":
            T_m = int(self._dpc_1m.shape[0])
            offsets = np.arange(12)[None, :]
            starts_joint = rng.integers(0, T_m, size=n)
            idx_joint = (starts_joint[:, None] + offsets) % T_m

            pc_shocks_raw = self._dpc_1m[idx_joint].sum(axis=1)     # (n, 3)
            self._spread_base_full = self._dbaa_1m[idx_joint].sum(axis=1)

            # Nezávislý cyklický 12měsíční blok spreadů (shodný okraj, nulová korelace se sazbami)
            starts_ind = rng.integers(0, T_m, size=n)
            idx_ind = (starts_ind[:, None] + offsets) % T_m
            self._spread_base_nocorr = self._dbaa_1m[idx_ind].sum(axis=1)

            aaa_r = self.empirical_aaa_to_baa_ratio
            self._spread_rel_scale = {
                "AAA": aaa_r,
                "AA":  0.5 * (aaa_r + 0.62),
                "A":   0.62,
                "BBB": 1.00,
                "BB":  1.80,
                "B":   3.00,
                "CCC": 4.50,
            }

        elif dep == "regime_mixture":
            # Volitelný 3režimový stresový model ponechaný pro srovnání citlivosti
            probs = np.array([cfg.w_normal, cfg.w_ftq_crisis, cfg.w_stagflation], dtype=float)
            probs = probs / np.sum(probs)
            regimes = rng.choice(3, size=n, p=probs)
            self.regimes = regimes

            z1 = rng.standard_normal(n)
            z2 = rng.standard_normal(n)
            z3 = rng.standard_normal(n)
            z_s_indep = rng.standard_normal(n)

            pc1_vol_mult = np.where(
                regimes == 1, cfg.ftq_pc1_vol_mult,
                np.where(regimes == 2, cfg.stag_pc1_vol_mult, cfg.normal_pc1_vol_mult),
            )
            twist_vol_mult = np.where(
                regimes == 1, cfg.ftq_twist_vol_mult,
                np.where(regimes == 2, cfg.stag_twist_vol_mult, cfg.normal_twist_vol_mult),
            )
            pc1_drift = np.where(
                regimes == 1, cfg.ftq_pc1_drift_sigma * self.std_pc[0],
                np.where(regimes == 2, cfg.stag_pc1_drift_sigma * self.std_pc[0], 0.0),
            )

            dpc1_raw = pc1_drift + pc1_vol_mult * self.std_pc[0] * z1
            dpc2_raw = twist_vol_mult * self.std_pc[1] * z2
            dpc3_raw = twist_vol_mult * self.std_pc[2] * z3
            pc_shocks_raw = np.column_stack([dpc1_raw, dpc2_raw, dpc3_raw])

            rho_full = np.where(
                regimes == 1, cfg.rho_ftq_crisis,
                np.where(regimes == 2, cfg.rho_stagflation, cfg.rho_normal),
            )
            sp_drift_mult = np.where(
                regimes == 1, cfg.ftq_spread_drift_mult,
                np.where(regimes == 2, cfg.stag_spread_drift_mult, 0.0),
            )
            sp_vol_mult = np.where(
                regimes == 1, cfg.ftq_spread_vol_mult,
                np.where(regimes == 2, cfg.stag_spread_vol_mult, 1.0),
            )

            eps_s_full = rho_full * z1 + np.sqrt(1.0 - rho_full ** 2) * z_s_indep
            eps_s_nocorr = cfg.rho_normal * z1 + np.sqrt(1.0 - cfg.rho_normal ** 2) * z_s_indep

            self._spread_base_full = sp_drift_mult + sp_vol_mult * eps_s_full
            self._spread_base_nocorr = sp_drift_mult + sp_vol_mult * eps_s_nocorr
            self._spread_rel_scale = dict(cfg.spread_vol_normal)

        else:
            raise ValueError(
                f"Unknown dependence_model={dep!r}; expected 'mle_student_t', 'block_bootstrap', or 'regime_mixture'."
            )

        # Režim kalibrace: "empirical" (plná 20Y data) vs. "structural" (okraje srovnané na EU 2015/35)
        if cfg.calibration_mode == "empirical":
            self.k_rates = 1.0
            self.k_spread = {rtg: 1.0 for rtg in self._spread_rel_scale}
            self.pc_shocks_full = pc_shocks_raw
        elif cfg.calibration_mode == "structural":
            # 1. Jednotné přeškálování všech 3 PCA faktorů tak, aby 99,5% pokles 10Y sazby
            #    přesně odpovídal zákonnému šoku DOWN z čl. 167 odst. 1 (srovnání férového základu)
            idx_10 = int(np.argmin(np.abs(self.base_curve.liquid_tenors - 10.0)))
            dR_10_raw = pc_shocks_raw @ self.loadings_curve[idx_10]
            sim_10y_dn = float(-np.quantile(dR_10_raw, 0.005))
            r10_base = float(self.base_curve.spot_rate(10.0))
            r10_dn_stat = float(self.base_curve.shock_eiopa_down(ir_regime="sii_current").spot_rate(10.0))
            stat_10y_dn = max(1e-6, r10_base - r10_dn_stat)
            self.k_rates = float(stat_10y_dn / sim_10y_dn)
            self.pc_shocks_full = self.k_rates * pc_shocks_raw

            # 2. Přeškálování spreadových šoků každého ratingu tak, aby samostatný 5Y korporátní
            #    dluhopis měl 99,5% ztrátu přesně shodnou s čl. 176 odst. 3 (`5 * b_i`)
            self.k_spread = {}
            gamma = float(cfg.spread_maturity_atten_gamma)
            for rtg, rel_s in self._spread_rel_scale.items():
                stress_5y = spread_stress_factor("CORP", rtg, 5.0)
                s0 = float(DEFAULT_CREDIT_SPREADS.get(rtg, 0.0065))
                T_5 = _solve_zero_maturity(5.0, self.base_curve, s0)
                y0 = float(self.base_curve.spot_rate(T_5)) + s0
                ds_target = (1.0 + y0) * ((1.0 - stress_5y) ** (-1.0 / T_5) - 1.0)
                atten_5 = min(1.0, (5.0 / max(T_5, 1e-6)) ** gamma) if gamma > 0.0 else 1.0
                q995_raw = float(np.quantile(float(rel_s) * atten_5 * self._spread_base_full, 0.995))
                self.k_spread[rtg] = float(ds_target / q995_raw) if q995_raw > 1e-12 else 1.0
        else:
            raise ValueError(
                f"Unknown calibration_mode={cfg.calibration_mode!r}; expected 'empirical' or 'structural'."
            )

        # Matice změn likvidních sazeb (N_sim, M): plné 3 faktory vs. jen paralelní PC1
        dR_full = self.pc_shocks_full @ self.loadings_curve.T
        dR_parallel = np.outer(self.pc_shocks_full[:, 0], self.loadings_curve[:, 0])
        self.dR_liq_full = dR_full

        # Jednorázové předřešení Smith–Wilson matic pro všech 10 000 scénářů
        self.sw_full = _PreSolvedSmithWilsonScenarios(self.base_curve, dR_full)
        self.sw_parallel = _PreSolvedSmithWilsonScenarios(self.base_curve, dR_parallel)

    def spread_shocks(
        self,
        rating: str,
        credit_spread_0: float,
        maturity_years: float = 5.0,
        correlated: bool = True,
    ) -> np.ndarray:
        """
        Vrátí vektor 1ročních změn kreditního spreadu dS (desetinně, délka N_sim) pro
        zadaný `rating` a splatnost `maturity_years`, s empirickým tlumením pro T > 5 let
        `min(1.0, (5 / T)^gamma)` a omezením celkového spreadu s_0 + dS >= 0.
        """
        rtg = rating.upper()
        rel_s = float(self._spread_rel_scale.get(rtg, 1.0))
        k_sp = float(self.k_spread.get(rtg, 1.0))
        gamma = float(self.config.spread_maturity_atten_gamma)
        atten = min(1.0, (5.0 / max(float(maturity_years), 1e-6)) ** gamma) if gamma > 0.0 else 1.0
        base = self._spread_base_full if correlated else self._spread_base_nocorr
        return np.maximum(-float(credit_spread_0), rel_s * k_sp * atten * base)

    def calibration_diagnostics(self) -> dict:
        """Vrátí diagnostiku 1ročních kvantilů, odhadů MLE a srovnání se zákonnými šoky."""
        idx_10 = int(np.argmin(np.abs(self.base_curve.liquid_tenors - 10.0)))
        dr10_bps = self.dR_liq_full[:, idx_10] * 10_000.0
        dslope_bps = (self.dR_liq_full[:, -1] - self.dR_liq_full[:, 0]) * 10_000.0

        r10_base = float(self.base_curve.spot_rate(10.0))
        stat_10y_up_bps = (float(self.base_curve.shock_eiopa_up(ir_regime="sii_current").spot_rate(10.0)) - r10_base) * 10_000.0
        stat_10y_dn_bps = (float(self.base_curve.shock_eiopa_down(ir_regime="sii_current").spot_rate(10.0)) - r10_base) * 10_000.0

        sp_diag = {}
        for rtg in ("AAA", "AA", "A", "BBB", "BB"):
            s0 = DEFAULT_CREDIT_SPREADS[rtg]
            T_5 = _solve_zero_maturity(5.0, self.base_curve, s0)
            y0 = float(self.base_curve.spot_rate(T_5)) + s0
            ds_5y = self.spread_shocks(rtg, s0, maturity_years=T_5, correlated=True)
            loss_5y = 1.0 - ((1.0 + y0) / (1.0 + y0 + ds_5y)) ** T_5
            sp_diag[rtg] = {
                "k_spread": round(float(self.k_spread.get(rtg, 1.0)), 4),
                "std_5y_bps": round(float(np.std(ds_5y) * 10_000.0), 1),
                "q995_widening_5y_bps": round(float(np.quantile(ds_5y, 0.995) * 10_000.0), 1),
                "standalone_5y_loss_pct": round(float(np.quantile(loss_5y, 0.995) * 100.0), 3),
                "statutory_5y_loss_pct": round(float(spread_stress_factor("CORP", rtg, 5.0) * 100.0), 3),
            }

        ds_bbb = self.spread_shocks("BBB", DEFAULT_CREDIT_SPREADS["BBB"], maturity_years=5.0, correlated=True)
        overall_corr = round(float(np.corrcoef(self.pc_shocks_full[:, 0], ds_bbb)[0, 1]), 4)

        if self.regimes is not None:
            corr_info = {"overall": overall_corr}
            for reg_id, name in ((0, "normal"), (1, "ftq_crisis"), (2, "stagflation")):
                mask = self.regimes == reg_id
                corr_info[name] = round(float(np.corrcoef(self.pc_shocks_full[mask, 0], ds_bbb[mask])[0, 1]), 3)
        else:
            # Diagnostika podmíněných korelací v chvostech pro datově odhadnuté modely
            q10 = float(np.quantile(self.pc_shocks_full[:, 0], 0.10))
            q90 = float(np.quantile(self.pc_shocks_full[:, 0], 0.90))
            m_dn = self.pc_shocks_full[:, 0] <= q10
            m_up = self.pc_shocks_full[:, 0] >= q90
            corr_info = {
                "overall": overall_corr,
                "rates_down_tail_q10": round(float(np.corrcoef(self.pc_shocks_full[m_dn, 0], ds_bbb[m_dn])[0, 1]), 3),
                "rates_up_tail_q90": round(float(np.corrcoef(self.pc_shocks_full[m_up, 0], ds_bbb[m_up])[0, 1]), 3),
            }

        mle_nu = round(float(self.mle_fit["nu"]), 4) if self.mle_fit is not None else None
        mle_corr_mat = (
            [[round(float(v), 4) for v in row] for row in self.mle_fit["corr"]]
            if self.mle_fit is not None
            else [[round(float(v), 4) for v in row] for row in self.empirical_sample_corr]
        )
        emp_rho = (
            round(float(self.mle_fit["corr"][0, 3]), 4)
            if self.mle_fit is not None
            else round(float(self.empirical_sample_corr[0, 3]), 4)
        )

        return {
            "dependence_model": self.config.dependence_model,
            "calibration_mode": self.config.calibration_mode,
            "sample_period": f"{self.date_start_joint} to {self.date_end_joint}",
            "n_months": self.n_months_joint,
            "n_1y_windows": self.n_1y_windows,
            "n_sim": self.config.n_sim,
            "mle_nu": mle_nu,
            "mle_corr_matrix": mle_corr_mat,
            "empirical_pc1_spread_corr": emp_rho,
            "empirical_aaa_to_baa_ratio": round(self.empirical_aaa_to_baa_ratio, 4),
            "k_rates": round(float(self.k_rates), 5),
            "k_spread": {k: round(float(v), 5) for k, v in self.k_spread.items() if k in ("AAA", "AA", "A", "BBB", "BB")},
            "pc1_std_unconditional_bps": round(float(np.std(self.pc_shocks_full[:, 0]) * 10_000.0), 1),
            "r10y_std_bps": round(float(np.std(dr10_bps)), 1),
            "r10y_q005_down_bps": round(float(np.quantile(dr10_bps, 0.005)), 2),
            "statutory_10y_down_bps": round(float(stat_10y_dn_bps), 2),
            "r10y_q995_up_bps": round(float(np.quantile(dr10_bps, 0.995)), 2),
            "statutory_10y_up_bps": round(float(stat_10y_up_bps), 2),
            "slope_20y_1y_q005_bps": round(float(np.quantile(dslope_bps, 0.005)), 1),
            "slope_20y_1y_q995_bps": round(float(np.quantile(dslope_bps, 0.995)), 1),
            "spread_standalone": sp_diag,
            "realized_pc1_spread_corr": corr_info,
        }

    def _get_bel_scenarios(self, liab: Liability) -> Tuple[np.ndarray, np.ndarray]:
        """Cachovaná dvojice vektorů (bel_full, bel_parallel) o délce N_sim pro kmen `liab`."""
        key = (
            liab.age, liab.elapsed_years, liab.remaining_term,
            round(float(liab.tmr), 8), float(liab.sum_assured),
            float(liab.lapse_rate), float(liab.surrender_rate),
            int(liab.num_policies),
            None if liab.annual_premium is None else float(liab.annual_premium),
        )
        cached = self._bel_cache.get(key)
        if cached is not None:
            return cached
        bel_full = self.sw_full.liability_bel_vector(liab)
        bel_par = self.sw_parallel.liability_bel_vector(liab)
        self._bel_cache[key] = (bel_full, bel_par)
        return bel_full, bel_par

    def _get_sleeve_returns(
        self,
        target_mod_dur_a: float,
        corp_rating: str,
        corp_spread: Optional[float],
        structure: str,
    ) -> dict:
        """
        Cachované vektory relativních hodnot MV^{(m)} / MV_0 pro státní (GOVT) a korporátní
        (CORP) složku v bodě `(target_mod_dur_a, corp_rating, corp_spread, structure)`.
        Nezávisí na `corp_weight` ani `tmr`, což umožňuje rychlost ~0,3 ms na bod 3D mřížky.
        """
        s_corp = (
            float(corp_spread)
            if corp_spread is not None
            else float(DEFAULT_CREDIT_SPREADS.get(corp_rating, 0.0065))
        )
        key = (round(float(target_mod_dur_a), 8), corp_rating.upper(), round(s_corp, 8), structure)
        cached = self._asset_ret_cache.get(key)
        if cached is not None:
            return cached

        # Jednotkové složky (MV = 1,0) pro GOVT a CORP
        govt_bonds = build_composite_portfolio(
            target_mod_dur=target_mod_dur_a, corp_weight=0.0, target_total_mv=1.0,
            curve=self.base_curve, corp_rating=corp_rating, corp_spread=s_corp,
            structure=structure,
        )
        corp_bonds = build_composite_portfolio(
            target_mod_dur=target_mod_dur_a, corp_weight=1.0, target_total_mv=1.0,
            curve=self.base_curve, corp_rating=corp_rating, corp_spread=s_corp,
            structure=structure,
        )

        ret_govt_full = np.zeros(self.config.n_sim, dtype=float)
        ret_govt_par = np.zeros(self.config.n_sim, dtype=float)
        for b in govt_bonds:
            T = float(b.maturity_years)
            F = float(b.face_value)
            rf_f = self.sw_full.spot_rates_single_tenor(T)
            rf_p = self.sw_parallel.spot_rates_single_tenor(T)
            ret_govt_full += F * (1.0 + rf_f) ** (-T)
            ret_govt_par += F * (1.0 + rf_p) ** (-T)

        ret_corp_full = np.zeros(self.config.n_sim, dtype=float)
        ret_corp_nocorr = np.zeros(self.config.n_sim, dtype=float)
        ret_corp_par = np.zeros(self.config.n_sim, dtype=float)
        for b in corp_bonds:
            T = float(b.maturity_years)
            F = float(b.face_value)
            ds_full = self.spread_shocks(corp_rating, s_corp, maturity_years=T, correlated=True)
            ds_nocorr = self.spread_shocks(corp_rating, s_corp, maturity_years=T, correlated=False)
            rf_f = self.sw_full.spot_rates_single_tenor(T)
            rf_p = self.sw_parallel.spot_rates_single_tenor(T)
            ret_corp_full += F * (1.0 + rf_f + s_corp + ds_full) ** (-T)
            ret_corp_nocorr += F * (1.0 + rf_f + s_corp + ds_nocorr) ** (-T)
            ret_corp_par += F * (1.0 + rf_p + s_corp + ds_nocorr) ** (-T)

        out = {
            "govt_full": ret_govt_full,
            "govt_par": ret_govt_par,
            "corp_full": ret_corp_full,
            "corp_nocorr": ret_corp_nocorr,
            "corp_par": ret_corp_par,
        }
        self._asset_ret_cache[key] = out
        return out

    def evaluate_economic_benchmark(
        self,
        target_mod_dur_a: float,
        corp_weight: float,
        tmr: float,
        funding_ratio: float = 1.15,
        rm_regime: str = "sii_current",
        rm_method: str = "coc",
        corp_rating: str = "BBB",
        corp_spread: Optional[float] = None,
        structure: str = "bullet",
        liab_template: Optional[Liability] = None,
        sf_result: Optional[dict] = None,
        ir_regime: str = "sii_current",
    ) -> dict:
        """
        Vyhodnotí ZÁROVEŇ zákonný Standardní vzorec (`evaluate_portfolio`) A 10 000scénářový
        4faktorový ekonomický benchmark v bodě `(target_mod_dur_a, corp_weight, tmr)`.

        Vrací sloučený slovník obsahující `economic_var_995`, `economic_es_995`,
        `failure_ratio`, `capital_shortfall_pct_bel`, `solvency_ratio_econ`,
        3vrstvý rozklad VaR a hlavní příčinu selhání (`dominant_failure_driver`).
        """
        sf = sf_result if sf_result is not None else evaluate_portfolio(
            target_mod_dur_a=target_mod_dur_a,
            corp_weight=corp_weight,
            tmr=tmr,
            curve=self.base_curve,
            funding_ratio=funding_ratio,
            rm_regime=rm_regime,
            rm_method=rm_method,
            corp_rating=corp_rating,
            corp_spread=corp_spread,
            structure=structure,
            liab_template=liab_template,
            ir_regime=ir_regime,
        )

        liab = (
            make_baseline_liability(tmr=tmr)
            if liab_template is None
            else replace(liab_template, tmr=float(tmr))
        )

        bel_0 = sf["bel"]
        asset_0 = sf["asset_mv"]
        of_0 = sf["own_funds"]
        scr_mkt = sf["scr_market"]
        w_c = float(corp_weight)
        w_g = 1.0 - w_c

        bel_full, bel_par = self._get_bel_scenarios(liab)
        sl = self._get_sleeve_returns(target_mod_dur_a, corp_rating, corp_spread, structure)

        # Ztráta vlastních zdrojů L^(m) = OF_0 - OF^(m) = (A_0 - A^(m)) + (BEL^(m) - BEL_0)
        # (Risk Margin zůstává fixní dle čl. 83(1)(a) pro férové srovnání s SCR_market)
        d_bel_full = bel_full - bel_0
        d_bel_par = bel_par - bel_0

        loss_full = asset_0 * (1.0 - (w_g * sl["govt_full"] + w_c * sl["corp_full"])) + d_bel_full
        loss_nonpar = asset_0 * (1.0 - (w_g * sl["govt_full"] + w_c * sl["corp_nocorr"])) + d_bel_full
        loss_par = asset_0 * (1.0 - (w_g * sl["govt_par"] + w_c * sl["corp_par"])) + d_bel_par

        var_full, es_full = _var_es_995(loss_full)
        var_nonpar, _ = _var_es_995(loss_nonpar)
        var_par, _ = _var_es_995(loss_par)

        failure_ratio = float(var_full / scr_mkt) if scr_mkt > 1e-9 else float("inf")
        capital_shortfall_kczk = float(var_full - scr_mkt)
        capital_shortfall_pct_bel = float((var_full - scr_mkt) / bel_0 * 100.0) if abs(bel_0) > 1e-9 else 0.0
        sr_econ = solvency_ratio(of_0, var_full)

        # Rozklad hlavní příčiny selhání (neparalelní twist vs. krizová korelace)
        if failure_ratio <= 1.0:
            driver = "Compliant / Conservative"
        else:
            d_np = max(0.0, var_nonpar - var_par)
            d_cc = max(0.0, var_full - var_nonpar)
            tot_inc = d_np + d_cc
            if tot_inc > 1e-9 and (d_np / tot_inc) > 0.25 and (d_cc / tot_inc) > 0.25:
                driver = "Combined Twist + Correlation"
            elif d_np >= d_cc and d_np > 0.02 * var_full:
                driver = "Non-Parallel Twist/Butterfly"
            elif d_cc > d_np and d_cc > 0.02 * var_full:
                driver = "Crisis Correlation Breakdown"
            else:
                # Pokud jsou oba přírůstky malé, přiřadí dominantní z obou složek
                driver = "Non-Parallel Twist/Butterfly" if d_np >= d_cc else "Crisis Correlation Breakdown"

        out = dict(sf)
        out.update({
            "economic_var_995":          float(var_full),
            "economic_es_995":           float(es_full),
            "var_parallel_only":         float(var_par),
            "var_with_nonparallel":      float(var_nonpar),
            "var_full":                  float(var_full),
            "failure_ratio":             float(failure_ratio),
            "capital_shortfall_kczk":    capital_shortfall_kczk,
            "capital_shortfall_pct_bel": capital_shortfall_pct_bel,
            "solvency_ratio_sf":         float(sf["solvency_ratio"]),
            "solvency_ratio_econ":       float(sr_econ),
            "dominant_failure_driver":   driver,
        })
        return out


# Alias pro zpětnou kompatibilitu
EconomicCapitalBenchmark = EconomicBenchmark


# ---------------------------------------------------------------------------
# C. PŘEHRÁNÍ 4 HISTORICKÝCH A KANONICKÝCH KRIZOVÝCH SCÉNÁŘŮ
# ---------------------------------------------------------------------------

def _reprice_under_scenario(
    liab: Liability,
    bonds: Sequence[Bond],
    base_curve: SmithWilsonCurve,
    shocked_curve: SmithWilsonCurve,
    corp_spread_shock: float,
    of_base: float,
    rm_fixed: float,
) -> dict:
    """Deterministicky přecení aktiva a pasiva pod pojmenovaným šokem křivky a spreadu."""
    bel_sh = LiabilityValuation(shocked_curve).value(liab, include_schedule=False)["bel"]
    shocked_bonds = [
        replace(b, credit_spread=max(0.0, b.credit_spread + (corp_spread_shock if b.issuer_type != "GOVT" else 0.0)))
        for b in bonds
    ]
    asset_sh = AssetValuation(shocked_curve).portfolio_value(shocked_bonds)
    of_sh = asset_sh - (bel_sh + rm_fixed)
    loss = max(0.0, of_base - of_sh)
    return {
        "bel_stressed": float(bel_sh),
        "asset_stressed": float(asset_sh),
        "of_stressed": float(of_sh),
        "loss_kczk": float(loss),
    }


def run_crisis_replays(
    target_mod_dur_a: float,
    corp_weight: float,
    tmr: float,
    base_curve: SmithWilsonCurve,
    pca: Optional[dict] = None,
    funding_ratio: float = 1.15,
    corp_rating: str = "BBB",
    corp_spread: Optional[float] = None,
    structure: str = "bullet",
    liab_template: Optional[Liability] = None,
) -> dict:
    """
    Deterministicky přehraje 4 klíčové krizové scénáře přes přesnou křivku Smith–Wilson
    (`shift_liquid_rates`) a šok kreditních spreadů pro libovolné kompozitní portfolio:
      1. GFC_2008_FlightToQuality  (pád sazeb -150/-80 bps + rozšíření BBB spreadu +450 bps)
      2. Inflation_2022_Stagflation (růst sazeb +300/+200 bps + rozšíření BBB spreadu +200 bps)
      3. PCA_Bear_Steepener_Twist   (čistý 3-sigma empirický twist PC2, nulový šok spreadu)
      4. Low_Rate_Trap_2020         (sazby 0,50 %: kolaps čl. 167(2) + nárůst CoC RM)
    """
    if pca is None:
        pca = compute_yield_curve_pca()

    sf = evaluate_portfolio(
        target_mod_dur_a=target_mod_dur_a,
        corp_weight=corp_weight,
        tmr=tmr,
        curve=base_curve,
        funding_ratio=funding_ratio,
        corp_rating=corp_rating,
        corp_spread=corp_spread,
        structure=structure,
        liab_template=liab_template,
    )
    liab = (
        make_baseline_liability(tmr=tmr)
        if liab_template is None
        else replace(liab_template, tmr=float(tmr))
    )
    bonds = build_composite_portfolio(
        target_mod_dur=target_mod_dur_a,
        corp_weight=corp_weight,
        target_total_mv=sf["asset_mv"],
        curve=base_curve,
        corp_rating=corp_rating,
        corp_spread=corp_spread,
        structure=structure,
    )

    u = base_curve.liquid_tenors
    of_base = sf["own_funds"]
    rm_base = sf["risk_margin"]
    scr_mkt = sf["scr_market"]

    # Krizové šoky korporátního spreadu podle ratingu (desetinně)
    gfc_spread_map = {"AAA": 0.0080, "AA": 0.0150, "A": 0.0250, "BBB": 0.0450, "BB": 0.0800}
    inf_spread_map = {"AAA": 0.0040, "AA": 0.0070, "A": 0.0120, "BBB": 0.0200, "BB": 0.0350}
    s_gfc = gfc_spread_map.get(corp_rating.upper(), 0.0250)
    s_inf = inf_spread_map.get(corp_rating.upper(), 0.0120)

    # 1. Krize 2008 (Flight-to-Quality): pokles sazeb -150 bps (1–5Y) po -80 bps (15–20Y) + spready NAHORU
    gfc_bps = np.interp(u, [1, 5, 15, 20], [-150.0, -150.0, -80.0, -80.0])
    c_gfc = base_curve.shift_liquid_rates(gfc_bps, label="GFC 2008 Flight-to-Quality")
    r_gfc = _reprice_under_scenario(liab, bonds, base_curve, c_gfc, s_gfc, of_base, rm_base)
    r_gfc["loss_to_scr_ratio"] = round(r_gfc["loss_kczk"] / scr_mkt, 4) if scr_mkt > 1e-6 else None
    r_gfc["rate_shock_1y_20y_bps"] = [round(float(gfc_bps[0]), 1), round(float(gfc_bps[-1]), 1)]
    r_gfc["corp_spread_shock_bps"] = round(s_gfc * 10_000.0, 1)

    # 2. Inflace 2022 (Stagflace): skok sazeb +300 bps (1–5Y) po +200 bps (15–20Y) + spready NAHORU
    inf_bps = np.interp(u, [1, 5, 15, 20], [+300.0, +300.0, +200.0, +200.0])
    c_inf = base_curve.shift_liquid_rates(inf_bps, label="Inflation 2022 Stagflation")
    r_inf = _reprice_under_scenario(liab, bonds, base_curve, c_inf, s_inf, of_base, rm_base)
    r_inf["loss_to_scr_ratio"] = round(r_inf["loss_kczk"] / scr_mkt, 4) if scr_mkt > 1e-6 else None
    r_inf["rate_shock_1y_20y_bps"] = [round(float(inf_bps[0]), 1), round(float(inf_bps[-1]), 1)]
    r_inf["corp_spread_shock_bps"] = round(s_inf * 10_000.0, 1)

    # 3. Čistý 3-sigma empirický PCA Twist (jen faktor PC2, nulový spreadový šok):
    #    Testuje OBA směry — Bear Steepener (+3σ PC2) i Bull Flattener (-3σ PC2) — a vrací horší ztrátu.
    L_ecb = np.asarray(pca["loadings"], dtype=float)
    t_ecb = np.asarray(pca["tenors"], dtype=float)
    pc2_load = np.interp(u, t_ecb, L_ecb[:, 1])
    pc2_std = float(pca["active_std_1y"][1])
    bear_bps = (3.0 * pc2_std * pc2_load) * 10_000.0
    bull_bps = -bear_bps
    c_bear = base_curve.shift_liquid_rates(bear_bps, label="PCA +3σ Bear Steepener")
    c_bull = base_curve.shift_liquid_rates(bull_bps, label="PCA -3σ Bull Flattener")
    r_bear = _reprice_under_scenario(liab, bonds, base_curve, c_bear, 0.0, of_base, rm_base)
    r_bull = _reprice_under_scenario(liab, bonds, base_curve, c_bull, 0.0, of_base, rm_base)
    worst_is_bull = r_bull["loss_kczk"] > r_bear["loss_kczk"]
    r_tw = dict(r_bull if worst_is_bull else r_bear)
    r_tw["worst_direction"] = "Bull Flattener (-3σ PC2)" if worst_is_bull else "Bear Steepener (+3σ PC2)"
    r_tw["bear_steepener_loss_kczk"] = round(r_bear["loss_kczk"], 2)
    r_tw["bull_flattener_loss_kczk"] = round(r_bull["loss_kczk"], 2)
    r_tw["loss_to_scr_ratio"] = round(r_tw["loss_kczk"] / scr_mkt, 4) if scr_mkt > 1e-6 else None
    r_tw["loss_to_scr_ir_ratio"] = (
        round(r_tw["loss_kczk"] / sf["scr_ir"], 4) if sf["scr_ir"] > 1e-6 else None
    )
    r_tw["rate_shock_1y_20y_bps"] = (
        [round(float(bull_bps[0]), 1), round(float(bull_bps[-1]), 1)]
        if worst_is_bull
        else [round(float(bear_bps[0]), 1), round(float(bear_bps[-1]), 1)]
    )
    r_tw["corp_spread_shock_bps"] = 0.0

    # 4. Past nízkých sazeb 2020 (likvidní sazby 0,50 %): porovnává OBA regulatorní režimy:
    #    - `sii_current`: 6,00 % CoC (lam=1,0) + relativní šoky 2015 s nulovým dnem
    #    - `sii_review` : 4,75 % CoC (lam=0,975) + posunuté šoky Revize 2027 (s=125 bps)
    low_rates = np.full_like(base_curve.liquid_rates, 0.0050)
    c_low = SmithWilsonCurve(
        liquid_tenors=base_curve.liquid_tenors,
        liquid_rates=low_rates,
        ufr=base_curve.ufr,
        alpha=base_curve.alpha,
        va_bps=base_curve.va_bps,
        label="Low-Rate Trap 2020 (0.50% liq)",
    )
    liab_low = LiabilityValuation(c_low).value(liab, include_schedule=False)
    rm_low_cur = compute_risk_margin(liab_low["bel_runoff"], c_low, method="coc", rm_regime="sii_current")
    rm_low_rev = compute_risk_margin(liab_low["bel_runoff"], c_low, method="coc", rm_regime="sii_review")
    asset_low = AssetValuation(c_low).portfolio_value(bonds)
    of_low_cur = asset_low - (liab_low["bel"] + rm_low_cur)
    of_low_rev = asset_low - (liab_low["bel"] + rm_low_rev)

    ir_low_cur = scr_interest_rate(c_low, [liab], bonds, risk_margin=rm_low_cur, shock_mode="eiopa", ir_regime="sii_current")
    ir_low_rev = scr_interest_rate(c_low, [liab], bonds, risk_margin=rm_low_rev, shock_mode="eiopa", ir_regime="sii_review")
    sp_low = scr_spread(bonds, c_low)["scr_spread_total"]
    scr_mkt_low_cur = aggregate_scr(ir_low_cur["scr_ir"], sp_low, rho=get_ir_spread_correlation(ir_low_cur["dominant_scenario"]))
    scr_mkt_low_rev = aggregate_scr(ir_low_rev["scr_ir"], sp_low, rho=get_ir_spread_correlation(ir_low_rev["dominant_scenario"]))

    r_low = {
        "bel_base": round(sf["bel"], 2),
        "bel_low_rate": round(liab_low["bel"], 2),
        "rm_base_current": round(rm_base, 2),
        "rm_low_current": round(rm_low_cur, 2),
        "rm_low_review": round(rm_low_rev, 2),
        "rm_surge_pct": round((rm_low_cur / rm_base - 1.0) * 100.0, 2) if rm_base > 0 else 0.0,
        "rm_review_relief_kczk": round(rm_low_cur - rm_low_rev, 2),
        "of_low_current": round(of_low_cur, 2),
        "of_low_review": round(of_low_rev, 2),
        "loss_kczk": round(max(0.0, of_base - of_low_cur), 2),
        "scr_ir_base": round(sf["scr_ir"], 2),
        "scr_ir_low_rate": round(ir_low_cur["scr_ir"], 2),
        "scr_ir_low_current": round(ir_low_cur["scr_ir"], 2),
        "scr_ir_low_review": round(ir_low_rev["scr_ir"], 2),
        "scr_market_low_rate": round(scr_mkt_low_cur, 2),
        "scr_market_low_current": round(scr_mkt_low_cur, 2),
        "scr_market_low_review": round(scr_mkt_low_rev, 2),
        "sr_low_current": round(solvency_ratio(of_low_cur, scr_mkt_low_cur), 4) if np.isfinite(solvency_ratio(of_low_cur, scr_mkt_low_cur)) else None,
        "sr_low_review": round(solvency_ratio(of_low_rev, scr_mkt_low_rev), 4) if np.isfinite(solvency_ratio(of_low_rev, scr_mkt_low_rev)) else None,
    }

    return {
        "portfolio": {
            "target_mod_dur_a": round(float(target_mod_dur_a), 4),
            "corp_weight": round(float(corp_weight), 4),
            "corp_rating": corp_rating,
            "tmr": round(float(tmr), 4),
            "structure": structure,
            "own_funds_base": round(of_base, 2),
            "scr_ir_base": round(sf["scr_ir"], 2),
            "scr_spread_base": round(sf["scr_spread"], 2),
            "scr_market_base": round(scr_mkt, 2),
            "solvency_ratio_base": round(sf["solvency_ratio"], 4) if np.isfinite(sf["solvency_ratio"]) else None,
        },
        "GFC_2008_FlightToQuality": r_gfc,
        "Inflation_2022_Stagflation": r_inf,
        "PCA_Bear_Steepener_Twist": r_tw,
        "Low_Rate_Trap_2020": r_low,
    }


if __name__ == "__main__":
    sw = SmithWilsonCurve()
    pca = compute_yield_curve_pca()
    bench = EconomicBenchmark(sw, pca=pca)
    diag = bench.calibration_diagnostics()
    print("=== ECB PCA (2005–2024) ===")
    print("Source:", pca["source"], "| Months:", pca["n_months"])
    print("Explained variance:", [round(x * 100, 2) for x in pca["explained_variance_ratio"]],
          "Cum3:", round(pca["explained_variance_cum3"] * 100, 2), "%")
    print("1Y std sqrt12 (bps):", np.round(pca["std_1y_sqrt12"] * 10_000, 1))
    print("1Y std emp12m (bps):", np.round(pca["std_1y_empirical_12m"] * 10_000, 1))
    print("\n=== Calibration Diagnostics (10,000 Scenarios) ===")
    print(json.dumps(diag, indent=2))
