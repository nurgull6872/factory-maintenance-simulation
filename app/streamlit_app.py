"""Streamlit dashboard: run the factory simulation and compare repair policies."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import yaml  # noqa: E402

import json  # noqa: E402

import charts  # noqa: E402
from factorysim import FactoryConfig, config_from_dict, run_simulation  # noqa: E402
from factorysim.config import STRATEGIES  # noqa: E402
from factorysim.economics import (  # noqa: E402
    Prices, crew_costs, deployment_table, investment_case, payback_grid, recost, replacement_table,
)
from factorysim.experiments import (  # noqa: E402
    paired_difference, run_replications, run_variants, summarize, sweep_technicians,
)

BASELINE, TREATMENT = "FIFO", "Kritiklik"
POLICY_ORDER = [BASELINE, TREATMENT]

st.set_page_config(page_title="Fabrika Bakım Simülasyonu", page_icon="🏭", layout="wide")


MAINT_KEYS = ("strategy", "pm_interval_factor", "health_threshold", "prediction_error", "pm_duration_factor")
RESULTS = ROOT / "results"      # one folder per scenario: results/<config name>/


# ---- data access (cached) -------------------------------------------------------------
def build_config(yaml_text: str, technicians: int, days: int, maint: tuple | None = None) -> FactoryConfig:
    cfg = config_from_dict(yaml.safe_load(yaml_text)).with_overrides(technicians=technicians, horizon_days=days)
    return cfg.with_maintenance(**dict(zip(MAINT_KEYS, maint))) if maint else cfg


@st.cache_data(show_spinner=False)
def cached_replications(yaml_text: str, technicians: int, days: int, reps: int, seed: int, maint: tuple) -> pd.DataFrame:
    return run_replications(build_config(yaml_text, technicians, days, maint), POLICY_ORDER, reps, seed, workers=1)


@st.cache_data(show_spinner=False)
def cached_single(yaml_text: str, technicians: int, days: int, policy: str, seed: int, maint: tuple):
    return run_simulation(build_config(yaml_text, technicians, days, maint), policy, seed)


@st.cache_data(show_spinner=False)
def cached_sweep(yaml_text: str, days: int, counts: tuple[int, ...], reps: int, seed: int, maint: tuple) -> pd.DataFrame:
    return sweep_technicians(build_config(yaml_text, 1, days, maint), POLICY_ORDER, counts, reps, seed, workers=1)


@st.cache_data(show_spinner=False)
def cached_strategy_vs_reactive(yaml_text: str, technicians: int, days: int, reps: int, seed: int,
                                maint: tuple) -> pd.DataFrame:
    base = build_config(yaml_text, technicians, days)
    chosen = build_config(yaml_text, technicians, days, maint)
    return run_variants({"reactive": base, "chosen": chosen}, [TREATMENT], reps, seed, workers=1)


def _load_pair(scenario: str, name: str) -> tuple[pd.DataFrame, dict] | None:
    base = RESULTS / scenario / name
    if not base.with_suffix(".csv").exists():
        return None
    return pd.read_csv(base.with_suffix(".csv")), json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_study(scenario: str) -> tuple[pd.DataFrame, dict] | None:
    return _load_pair(scenario, "maintenance_study")


@st.cache_data(show_spinner=False)
def load_fleet_study(scenario: str) -> tuple[pd.DataFrame, dict] | None:
    pair = _load_pair(scenario, "fleet_study")
    if pair is None:
        return None
    return pair[0].fillna({"station_id": "", "machine": "", "model": ""}), pair[1]


@st.cache_data(show_spinner=False)
def load_crew_study(scenario: str) -> tuple[pd.DataFrame, dict] | None:
    return _load_pair(scenario, "crew_study")


@st.cache_data(show_spinner=False)
def load_deployment(scenario: str) -> pd.DataFrame | None:
    path = RESULTS / scenario / "sensor_deployment.csv"
    if not path.exists():
        return None
    return pd.read_csv(path).fillna({"stations": ""})


@st.cache_data(show_spinner=False)
def cached_deployment(yaml_text: str, technicians: int, days: int, reps: int, seed: int,
                      baseline: tuple, sensor: tuple, stations: tuple[str, ...]) -> pd.DataFrame:
    base = build_config(yaml_text, technicians, days).with_maintenance(**dict(baseline), **dict(sensor))
    chosen = base.with_maintenance(station_strategies=tuple((sid, "predictive") for sid in stations))
    return run_variants({"baseline": base, "chosen": chosen}, [TREATMENT], reps, seed, workers=1)


def fmt_months(m: float) -> str:
    if m == float("inf"):
        return "kazanç yok"
    return f"{fmt_num(m * 30)} gün" if m < 1 else f"{fmt_num(m, 1)} ay"


def fmt_money(x: float, currency: str) -> str:
    return f"{x:,.0f} {currency}".replace(",", ".")


def fmt_num(x: float, digits: int = 0) -> str:
    s = f"{x:,.{digits}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def signed(x: float, digits: int = 1) -> str:
    return ("+" if x >= 0 else "-") + fmt_num(abs(x), digits)


def fmt_pct(x: float, digits: int = 2) -> str:
    """Turkish style signed percent with the sign first: +%1,14 / -%0,50."""
    sign = "+" if x >= 0 else "-"
    return f"{sign}%{fmt_num(abs(x), digits)}"


# ---- sidebar -------------------------------------------------------------------------------
scenario_files = sorted((ROOT / "configs").glob("*.yaml"))
scenario_texts = {p.stem: p.read_text(encoding="utf-8") for p in scenario_files}
scenario_names = {k: yaml.safe_load(v).get("name", k) for k, v in scenario_texts.items()}

with st.sidebar:
    st.header("Senaryo")
    keys = list(scenario_texts)
    key = st.selectbox("Fabrika", keys, index=keys.index("textile") if "textile" in keys else 0,
                       format_func=lambda k: scenario_names[k])
    ideal_yaml_text = yaml_text = scenario_texts[key]
    base_cfg = config_from_dict(yaml.safe_load(yaml_text))
    crew_on = fleet_on = False
    if base_cfg.crew.shifts:
        roster = " / ".join(f"{sh.name.lower()} {len(sh.technicians)}" for sh in base_cfg.crew.shifts)
        crew_on = st.toggle("Gerçekçi bakım ekibi", value=base_cfg.crew.enabled,
                            help=f"Açıkken: vardiyalar ({roster} kişi), mekanik/elektrik uzmanlığı ve makineye "
                                 "yürüme süresi. Kapalıyken: 7/24 nöbetçi, her işi yapan ve anında ulaşan ekip.")
    if any(s.units for s in base_cfg.stations):
        fleet_on = st.toggle("Makine yaşı ve modeli", value=base_cfg.fleet.enabled,
                             help="Açıkken: her makinenin kendi modeli ve yaşı var; eski makine daha sık arızalanır, "
                                  "tamiri uzun sürer. Kapalıyken: istasyondaki tüm makineler aynı.")
    if crew_on != base_cfg.crew.enabled or fleet_on != base_cfg.fleet.enabled:
        d = yaml.safe_load(yaml_text)
        if "crew" in d:
            d["crew"]["enabled"] = crew_on
        if "fleet" in d:
            d["fleet"]["enabled"] = fleet_on
        yaml_text = yaml.safe_dump(d, allow_unicode=True, sort_keys=False)

    technicians = st.slider("Teknisyen sayısı", 1, 6, base_cfg.technicians, disabled=crew_on,
                            help="Gerçekçi ekip açıkken kadro vardiya planından gelir." if crew_on else None)
    days = st.slider("Simülasyon süresi (gün)", 7, 90, int(base_cfg.horizon_days), step=1)
    reps = st.slider("Monte Carlo tekrar sayısı", 5, 50, 30, step=5,
                     help="Her kural aynı rastgele arıza senaryolarıyla bu kadar kez çalıştırılır.")
    seed = st.number_input("Başlangıç seed", 0, 10_000, 0, step=1)
    st.caption(
        "Aynı seed, iki kural için de aynı arıza zamanlarını üretir. "
        "Fark yalnızca bakım önceliklendirmesinden gelir."
    )

    st.header("Bakım stratejisi")
    m0 = base_cfg.maintenance
    strategy = st.radio(
        "Strateji", STRATEGIES, index=STRATEGIES.index(m0.strategy),
        format_func={"reactive": "Reaktif (yalnızca arıza sonrası tamir)",
                     "preventive": "Periyodik (her X çalışma saatinde)",
                     "predictive": "Kestirimci (sensöre göre)"}.get,
    )
    k, thr, err = m0.pm_interval_factor, m0.health_threshold, m0.prediction_error
    if strategy == "preventive":
        k = st.select_slider("Bakım aralığı (× MTBF)", [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5], value=0.8,
                             help="0,8 = makine ortalama arıza süresinin %80'i kadar çalışınca bakıma alınır.")
    elif strategy == "predictive":
        thr = st.select_slider("Bakım eşiği (tahmini kalan ömür)", [0.1, 0.2, 0.3], value=0.2,
                               format_func=lambda v: f"%{v * 100:.0f}")
        err = st.select_slider("Sensör tahmin hatası (±)", [0.0, 0.1, 0.2, 0.3, 0.4], value=0.2,
                               format_func=lambda v: f"%{v * 100:.0f}")
    pm_dur = m0.pm_duration_factor
    if strategy != "reactive":
        pm_dur = st.select_slider("Planlı bakım süresi (tamir süresine göre)", [0.2, 0.3, 0.4, 0.5, 0.7, 1.0],
                                  value=m0.pm_duration_factor, format_func=lambda v: f"%{v * 100:.0f}",
                                  help="Planlı bakımda parça ve plan hazır olduğu için genelde tamirden kısa sürer.")
    maint = (strategy, k, thr, err, pm_dur)

cfg = build_config(yaml_text, technicians, days, maint)
if cfg.crew.enabled:
    crew_text = "vardiyalı ekip (" + " / ".join(
        f"{sh.name.lower()} {len(sh.technicians)}" for sh in cfg.crew.shifts) + " teknisyen)"
else:
    crew_text = f"{cfg.technicians} teknisyen"
unit = cfg.unit_name
station_names = [s.name for s in cfg.stations]

# ---- header -------------------------------------------------------------------------------------
st.title("🏭 Fabrika Bakım Önceliklendirme Simülasyonu")
st.markdown(
    f"**{cfg.name}**: {len(cfg.stations)} istasyon, {cfg.total_machines} makine, "
    f"**{crew_text}**, {'**model ve yaşa göre farklı makineler**, ' if cfg.fleet.enabled else ''}{days} gün, **{charts.STRATEGY_LABELS[strategy].lower()} bakım**. "
    "Aynı anda birden fazla makine arızalandığında bakım ekibi önce hangisine gitmeli? "
    f"**{BASELINE}** (ilk bozulan önce) ile **{TREATMENT} skoru** (o anki hat etkisine göre) karşılaştırılıyor."
)

with st.spinner(f"{reps} tekrar × 2 kural simüle ediliyor..."):
    df = cached_replications(yaml_text, technicians, days, reps, int(seed), maint)

tab_results, tab_maint, tab_invest, tab_crew, tab_fleet, tab_line, tab_run, tab_whatif, tab_method = st.tabs(
    ["📊 Sonuçlar", "🛠️ Bakım stratejisi", "💰 Sensör yatırımı", "🧰 Ekip ve eğitim", "🔧 Makine yenileme", "🏭 Hat yapısı", "🔍 Tek koşu detayı",
     "👷 Teknisyen sayısı", "ℹ️ Yöntem"]
)

# ---- results ---------------------------------------------------------------------------------------
with tab_results:
    tp = paired_difference(df, "throughput", TREATMENT, BASELINE)
    dc = paired_difference(df, "downtime_cost", TREATMENT, BASELINE, higher_is_better=False)
    bw = paired_difference(df, "bottleneck_mean_wait_h", TREATMENT, BASELINE, higher_is_better=False)
    mw = paired_difference(df, "mean_wait_h", TREATMENT, BASELINE, higher_is_better=False)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Üretim ({days} gün, {unit}), {TREATMENT}", fmt_num(tp["treatment_mean"]),
              f"{signed(tp['diff_mean'])} {unit} ({fmt_pct(tp['diff_pct'])}) vs {BASELINE}")
    c2.metric(f"Duruş maliyeti, {TREATMENT}", fmt_money(dc["treatment_mean"], cfg.currency),
              f"{fmt_pct(dc['diff_pct'])} vs {BASELINE}", delta_color="inverse")
    c3.metric("Darboğazda teknisyen bekleme", f"{bw['treatment_mean'] * 60:.0f} dk",
              f"{bw['diff_mean'] * 60:+.0f} dk vs {BASELINE}", delta_color="inverse")
    c4.metric("Tüm arızalarda ort. bekleme", f"{mw['treatment_mean'] * 60:.0f} dk",
              f"{mw['diff_mean'] * 60:+.0f} dk vs {BASELINE}", delta_color="inverse")

    significant = tp["diff_ci_low"] > 0 or tp["diff_ci_high"] < 0
    verdict = "istatistiksel olarak anlamlı" if significant else "istatistiksel olarak anlamlı değil"
    st.info(
        f"**{TREATMENT}** kuralı {tp['n']} tekrarın **%{tp['treatment_better_share'] * 100:.0f}**'inde "
        f"{BASELINE}'dan daha fazla üretti. Ortalama fark **{signed(tp['diff_mean'])} {unit}**, "
        f"%95 güven aralığı [{signed(tp['diff_ci_low'])}; {signed(tp['diff_ci_high'])}]: {verdict}. "
        "Ortalama bekleme süresi artabilir: kural, hattı durduran makineleri öne alırken "
        "paralel eşi çalışan makineleri bekletir. Kazanç bu bilinçli ödünleşimden geliyor."
    )

    left, right = st.columns(2)
    left.plotly_chart(charts.paired_gain(df, "throughput", f"Üretim ({unit})", TREATMENT, BASELINE),
                      width="stretch")
    right.plotly_chart(charts.policy_distribution(df, "throughput", f"Üretim ({unit})", POLICY_ORDER),
                       width="stretch")
    st.plotly_chart(charts.wait_by_station(df, [(s.id, s.name) for s in cfg.stations], POLICY_ORDER),
                    width="stretch")

    with st.expander("Tüm metrikler (ortalama ± %95 GA) ve ham veriler"):
        metrics = {
            "throughput": f"Üretim ({unit})",
            "line_efficiency": "Hat verimi",
            "failures": "Arıza sayısı",
            "mean_wait_h": "Ort. bekleme (sa)",
            "p90_wait_h": "P90 bekleme (sa)",
            "bottleneck_mean_wait_h": "Darboğaz bekleme (sa)",
            "technician_utilization": "Teknisyen doluluğu",
            "mean_availability": "Ort. kullanılabilirlik",
            "downtime_cost": f"Duruş maliyeti ({cfg.currency})",
            "total_cost": f"Toplam maliyet ({cfg.currency})",
        }
        summ = summarize(df, metrics.keys()).set_index("policy")
        rows = []
        for m, label in metrics.items():
            row = {"Metrik": label}
            for p in POLICY_ORDER:
                row[p] = f"{summ.loc[p, m + '_mean']:,.3f} ± {summ.loc[p, m + '_ci95']:,.3f}"
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.dataframe(df, hide_index=True, width="stretch")

# ---- maintenance strategy -------------------------------------------------------------------------
with tab_maint:
    st.markdown(
        "**Arızayı beklemek mi, önceden bakım yapmak mı?** Analiz, reaktif bakımı, farklı aralıklarla "
        "periyodik bakımı ve farklı sensör kalitelerinde kestirimci bakımı karşılaştırıyor. Planlı bakım "
        "makineyi yeniler; teknisyenler planlı bakıma yalnızca bekleyen arıza yokken gider."
    )
    study = load_study(key)
    if study is None:
        st.warning(f"Bu senaryo için hazır analiz yok. `uv run python scripts/maintenance_study.py configs/{key}.yaml` çalıştırın.")
    else:
        sdf, meta = study
        st.caption(
            f"Hazır analiz: {meta['scenario']}, {meta['technicians']} teknisyen, {meta['horizon_days']:g} gün, "
            f"{meta['replications']} tekrar × 2 kural, tüm stratejiler aynı arıza senaryolarıyla ({meta['generated']}). "
            "Kenar çubuğundaki ayarlardan bağımsızdır; kendi ayarınızı sayfanın altında canlı deneyebilirsiniz."
        )
        c1, c2, c3 = st.columns(3)
        study_policy = c1.radio("Öncelik kuralı", POLICY_ORDER, index=1, horizontal=True, key="study_policy")
        err_sel = c2.select_slider("Kestirimci: sensör hatası", [0.0, 0.1, 0.2, 0.3, 0.4], value=0.2,
                                   format_func=lambda v: f"±%{v * 100:.0f}", key="study_err")
        metric_sel = c3.radio("Grafiklerde", ["total_cost", "throughput"], horizontal=True, key="study_metric",
                              format_func={"total_cost": "Toplam maliyet", "throughput": "Üretim"}.get)

        base = sdf[(sdf["policy"] == study_policy) & (sdf["pm_duration_factor"] == 0.4)]
        mets = ["throughput", "total_cost", "failures", "unplanned_downtime_h", "planned_downtime_h",
                "technician_utilization"]
        summ = summarize(base, mets, by="variant").set_index("variant").join(
            base.drop_duplicates("variant").set_index("variant")[
                ["strategy", "pm_interval_factor", "health_threshold", "prediction_error"]])
        reactive = summ.loc["reactive"]
        prev = summ[summ["strategy"] == "preventive"]
        best_prev = prev["total_cost_mean"].idxmin()
        pred = summ[summ["strategy"] == "predictive"]
        best_pred_by_err = pred.loc[pred.groupby("prediction_error")["total_cost_mean"].idxmin()]
        best_pred = best_pred_by_err[best_pred_by_err["prediction_error"] == err_sel].index[0]

        picks = [
            ("Reaktif", "reactive", "Yalnızca arıza sonrası tamir"),
            ("Periyodik", best_prev, f"En iyi aralık: {summ.loc[best_prev, 'pm_interval_factor']:g} × MTBF"),
            ("Kestirimci", best_pred, f"Sensör hatası ±%{err_sel * 100:.0f}, "
                                      f"en iyi eşik %{summ.loc[best_pred, 'health_threshold'] * 100:.0f}"),
        ]
        for col, (name, v, note) in zip(st.columns(3), picks):
            r = summ.loc[v]
            col.markdown(f"#### {name}")
            col.caption(note)
            first = v == "reactive"
            ref = dict(delta="referans", delta_color="off", delta_arrow="off")
            col.metric(f"Üretim ({unit})", fmt_num(r["throughput_mean"]),
                       **(ref if first else dict(delta=f"{fmt_pct(100 * (r['throughput_mean'] / reactive['throughput_mean'] - 1))} vs reaktif")))
            col.metric("Toplam maliyet", fmt_money(r["total_cost_mean"], cfg.currency),
                       **(ref if first else dict(delta=f"{fmt_pct(100 * (r['total_cost_mean'] / reactive['total_cost_mean'] - 1))} vs reaktif",
                                                 delta_color="inverse")))
            col.metric("Arıza sayısı", fmt_num(r["failures_mean"]),
                       **(ref if first else dict(delta=f"{fmt_pct(100 * (r['failures_mean'] / reactive['failures_mean'] - 1), 0)} vs reaktif",
                                                 delta_color="inverse")))

        dp = paired_difference(base, "total_cost", best_pred, "reactive", higher_is_better=False, col="variant")
        st.info(
            f"Kestirimci bakım (±%{err_sel * 100:.0f} sensör hatasıyla) toplam maliyeti tekrarların "
            f"**%{dp['treatment_better_share'] * 100:.0f}**'inde reaktif bakımın altına indirdi. "
            "Periyodik bakımda aralığı doğru seçmek kritik: çok sık bakım, makineleri gereksiz durdurup ekibi "
            "meşgul ederek reaktif bakımdan bile pahalıya gelir."
        )

        label = {"total_cost": f"Toplam maliyet ({cfg.currency})", "throughput": f"Üretim ({unit})"}[metric_sel]
        left, right = st.columns(2)
        left.plotly_chart(charts.interval_curve(prev.reset_index(), metric_sel, label, reactive[f"{metric_sel}_mean"],
                                                summ.loc[best_prev, "pm_interval_factor"]), width="stretch")
        right.plotly_chart(charts.sensor_curve(best_pred_by_err.reset_index(), metric_sel, label,
                                               reactive[f"{metric_sel}_mean"], summ.loc[best_prev, f"{metric_sel}_mean"]),
                           width="stretch")

        left, right = st.columns(2)
        left.plotly_chart(charts.downtime_breakdown([
            {"name": name, "unplanned": summ.loc[v, "unplanned_downtime_h_mean"],
             "planned": summ.loc[v, "planned_downtime_h_mean"]} for name, v, _ in picks]), width="stretch")
        gains = []
        for name, v, _ in picks:
            d = paired_difference(sdf[sdf["variant"] == v], "throughput", TREATMENT, BASELINE)
            gains.append({"name": name, "strategy": summ.loc[v, "strategy"], "diff": d["diff_mean"],
                          "lo": d["diff_ci_low"], "hi": d["diff_ci_high"],
                          "util": summ.loc[v, "technician_utilization_mean"]})
        right.plotly_chart(charts.policy_gain_by_strategy(gains, unit), width="stretch")
        st.caption(
            "Sağdaki grafik: kestirimci bakım arızaları azalttıkça ekip sıkışmıyor ve hangi makineye önce "
            "gidileceği sorusu önemini yitiriyor. Önceliklendirme, ekibin kıt olduğu durumlarda değerli."
        )

        st.markdown("##### Varsayım kontrolü: planlı bakım ne kadar sürüyor?")
        chk = sdf[(sdf["policy"] == study_policy) & (
            ((sdf["strategy"] == "preventive") & (sdf["pm_interval_factor"] == 0.8)) |
            ((sdf["strategy"] == "predictive") & (sdf["health_threshold"] == 0.2) & (sdf["prediction_error"] == 0.2))
        )]
        piv = chk.groupby(["strategy", "pm_duration_factor"])["total_cost"].mean().unstack("pm_duration_factor")
        table = pd.DataFrame({
            "Strateji": ["Periyodik (0,8 × MTBF)", "Kestirimci (eşik %20, hata ±%20)"],
            **{f"Bakım = tamirin %{int(f * 100)}'i": [fmt_money(piv.loc["preventive", f], cfg.currency),
                                                      fmt_money(piv.loc["predictive", f], cfg.currency)]
               for f in piv.columns},
        })
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption(
            f"Karşılaştırma: reaktif bakımın toplam maliyeti {fmt_money(reactive['total_cost_mean'], cfg.currency)}. "
            "Planlı bakım, arıza tamiri kadar uzun sürüyorsa avantajı kaybolur. Kazanç; parçanın, planın ve "
            "ekibin önceden hazır olmasından geliyor."
        )

    st.divider()
    st.subheader("Kendi ayarınızı deneyin")
    if strategy == "reactive":
        st.info("Kenar çubuğundaki **Bakım stratejisi** bölümünden periyodik veya kestirimci bakımı seçin; "
                "seçiminiz, kenar çubuğundaki diğer ayarlarla birlikte reaktif bakıma karşı çalıştırılır.")
    elif st.button("Seçili stratejiyi reaktif bakımla karşılaştır", type="primary"):
        with st.spinner("Simüle ediliyor..."):
            live = cached_strategy_vs_reactive(yaml_text, technicians, days, reps, int(seed), maint)
        lt = paired_difference(live, "throughput", "chosen", "reactive", col="variant")
        lc = paired_difference(live, "total_cost", "chosen", "reactive", higher_is_better=False, col="variant")
        lf = paired_difference(live, "failures", "chosen", "reactive", higher_is_better=False, col="variant")
        c1, c2, c3 = st.columns(3)
        c1.metric(f"Üretim ({unit})", fmt_num(lt["treatment_mean"]), f"{fmt_pct(lt['diff_pct'])} vs reaktif")
        c2.metric("Toplam maliyet", fmt_money(lc["treatment_mean"], cfg.currency),
                  f"{fmt_pct(lc['diff_pct'])} vs reaktif", delta_color="inverse")
        c3.metric("Arıza sayısı", fmt_num(lf["treatment_mean"]), f"{fmt_pct(lf['diff_pct'], 0)} vs reaktif",
                  delta_color="inverse")
        st.caption(f"{technicians} teknisyen, {days} gün, {reps} tekrar, {TREATMENT} kuralı.")

# ---- sensor investment -----------------------------------------------------------------------------------
with tab_invest:
    st.markdown(
        "**Sensör yatırımı kendini ne zaman öder, önce hangi istasyona takılmalı?** Kestirimci bakım, "
        "sensörsüz en iyi alternatifle, yani **en iyi aralıkla yapılan periyodik bakımla** karşılaştırılıyor. "
        "Böylece tasarrufun yalnızca sensörden gelen kısmı ölçülüyor. Fiyatları değiştirdiğinizde "
        "simülasyon yeniden koşmaz: her koşunun maliyet kalemleri ayrı saklandığı için sonuç anında güncellenir."
    )
    study = load_study(key)
    dep = load_deployment(key)
    if study is None or dep is None:
        st.warning(f"Bu senaryo için hazır analiz yok. `uv run python scripts/maintenance_study.py configs/{key}.yaml` çalıştırın.")
    else:
        sdf, meta = study
        cur = cfg.currency
        c = st.columns(5)
        fx = c[0].number_input(f"1 USD = ? {cur}", 1.0, 1000.0, 51.0, step=0.5,
                               help="TCMB gösterge kuru, Aralık 2026: ≈ 51")
        capex_usd = c[1].number_input("Sensör yatırımı (USD/makine)", 0, 50_000,
                                      int(round(meta["sensor_capex_per_machine"] / 51 / 50) * 50), step=100,
                                      help="Donanım, ağ geçidi payı ve kurulum. Piyasa: 115–580 USD/sensör; "
                                           "makine başına 1–3 sensör.")
        opex_usd = c[2].number_input("İşletme (USD/makine/ay)", 0, 2_000,
                                     int(round(meta["sensor_opex_per_machine_month"] / 51)), step=5,
                                     help="Abonelik, yazılım, bağlantı, pil. Piyasa: 4–10 USD/sensör/ay + yazılım.")
        pm_parts = c[3].slider("Planlı bakım parçası (tamir parçasına göre)", 0.0, 1.5,
                               float(meta["pm_parts_factor"]), 0.1, format="%.1f",
                               help="0,5 = planlı bakımda bir tamirin yarısı kadar parça değişir.")
        parts_scale = c[4].slider("Yedek parça fiyat çarpanı", 0.5, 3.0, 1.0, 0.25,
                                  help="Tüm parça maliyetlerini birlikte ölçekler (kur, enflasyon).")
        prices = Prices(capex_usd * fx, opex_usd * fx, pm_parts, parts_scale, meta["horizon_days"])

        kr = sdf[(sdf["policy"] == TREATMENT) & (sdf["pm_duration_factor"] == 0.4)]
        costed = recost(kr, prices)
        means = costed.groupby("variant")["total_cost"].mean()
        prev_names = costed.loc[costed["strategy"] == "preventive", "variant"].unique()
        best_prev = means[prev_names].idxmin()
        sens = meta["deployment_sensor"]
        all_pred = f"predictive thr={sens['health_threshold']} err={sens['prediction_error']}"
        case = investment_case(costed[costed["variant"] == best_prev], costed[costed["variant"] == all_pred], prices)

        st.markdown(f"##### Tüm hatta sensör (eşik %{sens['health_threshold'] * 100:.0f}, "
                    f"tahmin hatası ±%{sens['prediction_error'] * 100:.0f})")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Amorti süresi", fmt_months(case["payback_months"]))
        k2.metric("Yatırım", fmt_money(case["capex"], cur), f"{case['sensor_machines']:.0f} makine",
                  delta_color="off", delta_arrow="off")
        k3.metric("Aylık net tasarruf", fmt_money(case["monthly_saving"], cur),
                  help="İşletme gideri düşülmüş; karşılaştırma: en iyi periyodik bakım.")
        k4.metric("İlk yıl net kazanç", fmt_money(case["first_year_net"], cur))
        st.caption(f"Karşılaştırma: sensörsüz en iyi alternatif, periyodik bakım "
                   f"({fmt_num(float(best_prev.split('=')[1]), 1)} × MTBF). {TREATMENT} kuralı, "
                   f"{meta['technicians']} teknisyen, {meta['replications']} tekrar.")

        rows = []
        for name, v in [("Reaktif", "reactive"), ("Periyodik (en iyi)", best_prev), ("Kestirimci (tüm hat)", all_pred)]:
            g = costed[costed["variant"] == v].mean(numeric_only=True)
            rows.append({"Strateji": name, "Duruş": g["downtime_cost"], "Teknisyen işçiliği": g["labor_cost"],
                         "Tamir parçası": g["repair_parts_cost"], "Planlı bakım parçası": g["pm_parts_cost"],
                         "Sensör işletme": g["sensor_opex"], "Toplam": g["total_cost"]})
        ct = pd.DataFrame(rows)
        with st.expander(f"Aylık maliyet kalemleri ({cur})"):
            st.dataframe(ct.set_index("Strateji").map(lambda x: fmt_num(x)), width="stretch")
            st.caption("Kestirimci bakım daha çok planlı bakım parçası harcar ama arızaları, dolayısıyla duruşu ve "
                       "tamir parçasını azaltır. Sensör yatırımı bu tabloya dahil değildir (tek seferlik).")

        capex_steps_usd = [250, 500, 1000, 2000, 5000, 10000, 20000]
        grid = payback_grid(sdf[sdf["pm_duration_factor"] == 0.4], prices,
                            [u * fx for u in capex_steps_usd], best_prev)
        labels = {u * fx: f"{fmt_num(u)} $" for u in capex_steps_usd}
        st.plotly_chart(charts.payback_heatmap(grid, labels), width="stretch")
        st.caption(
            "Her sensör kalitesi için en düşük maliyetli bakım eşiği kullanıldı. Ucuz ama gürültülü bir sensör, "
            "pahalı ama isabetli bir sensörden daha geç amorti edebilir: tahmin hatası arttıkça bakım ya erken "
            "yapılır ya da makine bakımdan önce bozulur."
        )

        st.markdown("##### Sensör önce hangi istasyona?")
        names = {s.id: s.name for s in cfg.stations}
        tbl = deployment_table(dep, prices)
        single = tbl[tbl["stage"] == "single"].sort_values("payback_months").reset_index(drop=True)
        single["rank"] = range(1, len(single) + 1)   # re-rank with current prices
        cum = tbl[tbl["stage"] == "cumulative"]
        left, right = st.columns(2)
        left.plotly_chart(charts.deployment_payback(single, names), width="stretch")
        right.plotly_chart(charts.deployment_curve(cum, names, cur), width="stretch")
        top = single.iloc[0]
        st.info(
            f"Mevcut fiyatlarla en hızlı geri dönen istasyon **{names[top['stations']]}**: "
            f"{top['sensor_machines']:.0f} makine için {fmt_money(top['capex'], cur)} yatırım, "
            f"amorti {fmt_months(top['payback_months'])}. Sağdaki eğri, istasyonlar bu sırayla eklendikçe "
            "her yeni istasyonun daha az ek tasarruf getirdiğini gösteriyor."
        )
        st.caption(
            f"Analiz: önce her istasyona tek başına sensör takıldı ({len(single)} senaryo), istasyonlar amorti "
            f"süresine göre sıralandı ({', '.join(names[s] for s in meta['deployment_order'])}), sonra bu sırayla "
            "birer birer eklendi. Diğer istasyonlar periyodik bakımda kalır. Sıralama simülasyon fiyatlarıyla "
            "yapıldı; soldaki grafik güncel fiyatlarla yeniden sıralanır."
        )

        st.divider()
        st.subheader("Kendi yerleşiminizi deneyin")
        chosen = st.multiselect("Sensör takılacak istasyonlar", [s.id for s in cfg.stations],
                                default=meta["deployment_order"][:2], format_func=names.get)
        if st.button("Seçili istasyonlarla simüle et", type="primary", disabled=not chosen):
            with st.spinner("Simüle ediliyor..."):
                live = cached_deployment(yaml_text, technicians, days, reps, int(seed),
                                         tuple(meta["deployment_baseline"].items()), tuple(sens.items()),
                                         tuple(chosen))
            lp = Prices(prices.sensor_capex_per_machine, prices.sensor_opex_per_machine_month,
                        pm_parts, parts_scale, days)
            live = recost(live, lp)
            lc = investment_case(live[live["variant"] == "baseline"], live[live["variant"] == "chosen"], lp)
            c1, c2, c3 = st.columns(3)
            c1.metric("Amorti süresi", fmt_months(lc["payback_months"]))
            c2.metric("Aylık net tasarruf", fmt_money(lc["monthly_saving"], cur))
            c3.metric(f"Üretim farkı ({unit})", signed(lc["throughput_gain"]))
            st.caption(f"Yatırım {fmt_money(lc['capex'], cur)} ({lc['sensor_machines']:.0f} makine). "
                       f"Karşılaştırma: tüm hatta periyodik bakım. {technicians} teknisyen, {days} gün, {reps} tekrar.")

# ---- crew and cross-training ----------------------------------------------------------------------------
with tab_crew:
    st.markdown(
        "**Gerçek bir bakım ekibi 7/24 nöbette her işi yapan kişilerden oluşmaz.** Vardiyalar var, kadro vardiyaya göre değişiyor, "
        "mekanikçi elektrik arızasına bakamıyor ve teknisyen makineye yürümek zorunda. Bu sekme, gerçekçi ekibin "
        "üretime maliyetini ve bunu kapatmanın iki yolunu karşılaştırıyor: **mevcut teknisyenlere ikinci beceri "
        "öğretmek** (çapraz eğitim) ya da **yeni teknisyen almak**."
    )
    crew_study = load_crew_study(key)
    if crew_study is None:
        st.warning(f"Bu senaryo için hazır analiz yok. `uv run python scripts/crew_study.py configs/{key}.yaml` çalıştırın.")
    else:
        cdf, cmeta = crew_study
        skill_tr = {"mech": "mekanikçi", "elec": "elektrikçi", "both": "çift beceri"}
        skill_short = {"mech": "M", "elec": "E"}
        roster = pd.DataFrame([{
            "Vardiya": f"{sh['name']} ({int(sh['start_hour']):02d}:00–{int((sh['start_hour'] + sh['hours']) % 24):02d}:00)",
            "Teknisyenler": ", ".join(skill_tr[t] for t in sh["technicians"]),
        } for sh in cmeta["shifts"]])
        left, right = st.columns([2, 3])
        with left:
            st.markdown("##### Gerçekçi ekip")
            st.dataframe(roster, hide_index=True, width="stretch")
            st.caption(
                f"Bakım stratejisi: {charts.STRATEGY_LABELS[cmeta['maintenance_strategy']].lower()}. "
                f"{TREATMENT} kuralı, {cmeta['replications']} tekrar, {cmeta['horizon_days']:g} gün. "
                f"Elektrik arızası payı istasyona göre %{min(s.electrical_share for s in cfg.stations) * 100:.0f}–"
                f"{max(s.electrical_share for s in cfg.stations) * 100:.0f}."
            )
        kc = cdf[cdf["policy"] == TREATMENT]
        cs = summarize(kc, ["throughput", "elec_mean_wait_h", "mech_mean_wait_h", "overtime_h"],
                       by="variant").set_index("variant")
        n_ideal = cmeta["ideal_technicians"]
        heads = "/".join(str(len(sh["technicians"])) for sh in cmeta["shifts"])
        steps = [(f"İdeal: 7/24 {n_ideal} kişi, her işi yapar", "ideal"),
                 (f"+ vardiya ve yürüme ({n_ideal} kişi/vardiya)", "+travel"),
                 (f"+ gerçek kadro ({heads} kişi)", "+night 1"),
                 ("+ mekanik/elektrik uzmanlığı", "realistic")]
        with right:
            st.plotly_chart(charts.realism_steps(
                [{"name": n, "mean": cs.loc[v, "throughput_mean"], "ci95": cs.loc[v, "throughput_ci95"]}
                 for n, v in steps], unit), width="stretch")
        st.caption(
            "Vardiya değişiminde çıkan teknisyen işini fazla mesaiyle bitirirken gelen teknisyen yeni işe başlıyor "
            f"(ayda ~{fmt_num(cs.loc['+travel', 'overtime_h_mean'])} saat fazla mesai); bu, yürüme süresini büyük ölçüde "
            f"telafi ediyor. Uzmanlık ise elektrik arızalarını bekletiyor: gerçekçi ekipte elektrik arızası ortalama "
            f"{fmt_num(cs.loc['realistic', 'elec_mean_wait_h_mean'], 1)} sa, mekanik arıza "
            f"{fmt_num(cs.loc['realistic', 'mech_mean_wait_h_mean'], 1)} sa bekliyor."
        )

        st.markdown("##### Kimi eğitmeli, kaç kişiyi?")
        c1, c2, c3 = st.columns(3)
        train_cost = c1.number_input(f"Eğitim maliyeti (kişi başı, {cfg.currency})", 0, 1_000_000, 75_000,
                                     step=5_000, help="Kurs, belgelendirme ve gözetimli çalışma süresi. Tahmin.")
        premium = c2.slider("Çift beceri ücret farkı", 0.0, 0.5, 0.10, 0.05, format="%.2f",
                            help="Eğitilen teknisyenin saat ücretine eklenen pay (0,10 = %10). Tahmin.")
        rate = c3.number_input(f"Teknisyen saat maliyeti ({cfg.currency})", 0, 5_000,
                               int(cmeta["technician_hourly_cost"]), step=25,
                               help="İşverene tam maliyet (brüt ücret + SGK). Yeni teknisyenin bordrosu da buradan.")
        costed = crew_costs(cdf[cdf["policy"] == TREATMENT], rate, premium, cmeta["overtime_premium"])
        by = costed.groupby("variant")
        mean = by[["throughput", "crew_total_cost"]].mean()
        ci = by[["throughput", "crew_total_cost"]].sem() * 1.96

        order = cmeta["train_order"]
        who = [""] + [f"{o['shift']} {skill_short[o['skill']]}" for o in order]
        names = ["realistic"] + [f"train {k}" for k in range(1, len(order))] + ["+night 1"]
        metric = st.radio("Grafikte", ["crew_total_cost", "throughput"], horizontal=True, key="crew_metric",
                          format_func={"crew_total_cost": "Aylık toplam maliyet (bordro dahil)",
                                       "throughput": "Üretim"}.get)
        pts = pd.DataFrame({"trained": range(len(names)), "who": who,
                            "mean": [mean.loc[v, metric] for v in names], "ci95": [ci.loc[v, metric] for v in names]})
        label = {"crew_total_cost": f"Aylık toplam maliyet ({cfg.currency})", "throughput": f"Üretim ({unit})"}[metric]
        left, right = st.columns([3, 2])
        left.plotly_chart(charts.cross_training_curve(pts, metric, label, mean.loc["hire", metric], "mevcut ekip"),
                          width="stretch")
        right.plotly_chart(charts.skill_waits([
            {"name": n, "elec": cs.loc[v, "elec_mean_wait_h_mean"], "mech": cs.loc[v, "mech_mean_wait_h_mean"]}
            for n, v in [("Mevcut", "realistic"), (f"+{who[1]}", "train 1"),
                         (f"3 kişi eğitildi", "train 3" if len(order) > 3 else "+night 1"),
                         ("İşe alım", "hire")]]), width="stretch")
        st.caption(
            "Eğitim sırası simülasyonla seçildi: her adımda tüm adaylar denendi, maliyeti en çok düşüren eğitildi. "
            "Etiketler eğitilen kişiyi gösterir (M = mekanikçiye elektrik, E = elektrikçiye mekanik öğretildi). "
            + ("İlk eğitimden sonra elektrik beklemesi düşüyor ama mekanik işler birikiyor; sıranın devamı bu "
               "dengeyi gözetiyor." if cs.loc["train 1", "mech_mean_wait_h_mean"] > cs.loc["realistic", "mech_mean_wait_h_mean"]
               else "")
        )

        base_cost = mean.loc["realistic", "crew_total_cost"]
        options = [("Mevcut ekip", "realistic", 0)] + [
            (f"{k} kişi eğit ({', '.join(who[1:k + 1])})", f"train {k}" if k < len(order) else "+night 1", k)
            for k in sorted({1, min(3, len(order)), len(order)})] + [
            (f"{cmeta['hire']['shift']} vardiyasına {skill_tr[cmeta['hire']['skill']]} al", "hire", 0)]
        rows = []
        for name, v, k in options:
            saving = base_cost - mean.loc[v, "crew_total_cost"]
            one_off = k * train_cost
            rows.append({
                "Seçenek": name,
                f"Üretim ({unit})": fmt_num(mean.loc[v, "throughput"]),
                "Aylık maliyet": fmt_money(mean.loc[v, "crew_total_cost"], cfg.currency),
                "Aylık tasarruf": "–" if v == "realistic" else fmt_money(saving, cfg.currency),
                "Tek seferlik": "–" if not one_off else fmt_money(one_off, cfg.currency),
                "İlk yıl net": "–" if v == "realistic" else fmt_money(12 * saving - one_off, cfg.currency),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        def year_net(k: int) -> float:
            v = f"train {k}" if k < len(order) else "+night 1"
            return 12 * (base_cost - mean.loc[v, "crew_total_cost"]) - k * train_cost

        hire_net = 12 * (base_cost - mean.loc["hire", "crew_total_cost"])
        ks = range(1, len(order) + 1)
        best_k = max(ks, key=year_net)
        beats = [k for k in ks if year_net(k) > hire_net]
        hire_pay = rate * next(sh["hours"] for sh in cmeta["shifts"]
                               if sh["name"] == cmeta["hire"]["shift"]) * cmeta["horizon_days"]
        st.info(
            f"Aylık maliyet bordroyu içerir: işe alım ayda {fmt_money(hire_pay, cfg.currency)} ek maaş, eğitim ise "
            f"kişi başı ücret farkı ve tek seferlik maliyet demek. Bu fiyatlarla ilk yılda en çok kazandıran seçenek "
            f"**{best_k} kişiyi eğitmek** ({fmt_money(year_net(best_k), cfg.currency)}; işe alım: "
            f"{fmt_money(hire_net, cfg.currency)}). "
            + (f"İlk yıl net kazançta {beats[0]} kişiyi eğitmek bile işe alımı geçiyor." if beats else
               "Bu fiyatlarla işe alım, eğitimden daha çok kazandırıyor.")
        )

        g = {v: paired_difference(cdf[cdf["variant"] == v], "throughput", TREATMENT, BASELINE)
             for v in ("ideal", "realistic")}
        st.caption(
            f"Önceliklendirme gerçekçi ekipte daha da değerli: {TREATMENT} kuralının FIFO'ya göre ek üretimi ideal "
            f"ekipte {signed(g['ideal']['diff_mean'], 0)}, gerçekçi ekipte {signed(g['realistic']['diff_mean'], 0)} "
            f"{unit} (%95 GA {signed(g['realistic']['diff_ci_low'], 0)} … {signed(g['realistic']['diff_ci_high'], 0)})."
        )

# ---- fleet renewal ---------------------------------------------------------------------------------------
with tab_fleet:
    st.markdown(
        "**Hangi makine yenilenmeli, hangi sırayla?** Makine parkında her makinenin bir modeli ve yaşı var; eski "
        "makineler daha sık arızalanıyor ve tamirleri uzun sürüyor. Analiz her makineyi sırayla yeni bir makineyle "
        "değiştiriyor (aynı arıza senaryolarıyla) ve yatırımın kaç ayda geri döndüğünü hesaplıyor."
    )
    fleet_study = load_fleet_study(key)
    if fleet_study is None:
        st.warning(f"Bu senaryo için hazır analiz yok. `uv run python scripts/fleet_study.py configs/{key}.yaml` çalıştırın.")
    else:
        fdf, fmeta = fleet_study
        fcfg = config_from_dict(yaml.safe_load(ideal_yaml_text))
        c1, c2, c3 = st.columns(3)
        price_scale = c1.slider("Makine fiyat çarpanı", 0.5, 2.0, 1.0, 0.1,
                                help="Yeni makine fiyatları yayımlanmıyor (teklif usulü); senaryodaki fiyatlar kaba "
                                     "tahmin. Çarpan hepsini birlikte ölçekler.")
        margin = c2.number_input(f"Birim katkı payı ({cfg.currency}/{unit})", 0, 1_000_000,
                                 int(fmeta["unit_margin"]), step=100,
                                 help="Ek üretimin değeri. Varsayılan, darboğaz duruş maliyetiyle tutarlı seçildi.")
        limit = c3.slider("Kabul edilebilir amorti (ay)", 3, 48, 12, 3)
        rt = replacement_table(fdf, margin, price_scale, fmeta["horizon_days"])
        single = rt[rt["stage"] == "single"].sort_values("payback_months").reset_index(drop=True)
        cum = rt[rt["stage"] == "cumulative"]
        names = {s.id: s.name for s in fcfg.stations}
        model_name = lambda m: fcfg.fleet.model(m).name if m else "–"  # noqa: E731
        tr_id = lambda m: f"{names[m.rsplit('-', 1)[0]]} {m.rsplit('-', 1)[1]}"  # noqa: E731
        single["label"] = [f"{tr_id(r.machine)} · {model_name(r.model)}, {r.age:.0f} yaş" for r in single.itertuples()]
        cum = cum.assign(machine=cum["machine"].map(tr_id))

        ok = single[single["payback_months"] <= limit]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(f"{limit} ayda dönen makine", f"{len(ok)} / {len(single)}")
        k2.metric("Bunların yatırımı", fmt_money(ok["price"].sum(), cfg.currency))
        k3.metric("Aylık fayda (tek tek toplam)", fmt_money(ok["benefit_month"].sum(), cfg.currency),
                  help="Tek tek yenilemelerin toplamı; birlikte yenilenince fayda biraz daha az olur (sağdaki eğri).")
        top = single.iloc[0]
        k4.metric("İlk sıradaki", tr_id(top["machine"]), fmt_months(top["payback_months"]), delta_color="off",
                  delta_arrow="off")

        left, right = st.columns([3, 2])
        left.plotly_chart(charts.replacement_payback(single.head(15), limit), width="stretch")
        right.plotly_chart(charts.replacement_curve(cum, cfg.currency), width="stretch")
        st.caption(
            "Fayda = maliyet tasarrufu (duruş, işçilik, yedek parça) + ek üretim × katkı payı. Tasarrufun bir kısmı "
            "dolaylı: daha az arıza, ekibin diğer makinelere daha hızlı ulaşması demek. Paralel eşleri arızayı "
            "karşılayan makinelerde yenilemenin getirisi düşük kalıyor. Sağdaki eğri, ilk "
            f"{len(cum)} makinenin bu sırayla birlikte yenilenmesini gösteriyor."
        )
        with st.expander("Tüm makineler"):
            st.dataframe(pd.DataFrame({
                "Makine": single["machine"].map(tr_id), "İstasyon": single["station_id"].map(names),
                "Model": single["model"].map(model_name), "Yaş": single["age"],
                "Fiyat": single["price"].map(lambda x: fmt_money(x, cfg.currency)),
                "Aylık tasarruf": single["cost_saving_month"].map(lambda x: fmt_money(x, cfg.currency)),
                f"Ek üretim ({unit}/ay)": single["extra_output_month"].map(lambda x: fmt_num(x, 1)),
                "Amorti": single["payback_months"].map(fmt_months),
            }), hide_index=True, width="stretch")
        st.caption(f"{fmeta['policy']} kuralı, ideal ekip, {charts.STRATEGY_LABELS[fmeta['maintenance_strategy']].lower()} "
                   f"bakım, {fmeta['replications']} tekrar. Eski makinenin satış değeri ve finansman maliyeti dahil değil.")

# ---- line structure -----------------------------------------------------------------------------------
with tab_line:
    st.plotly_chart(charts.station_capacity(cfg.stations, [cfg.station_capacity(s) * 60 for s in cfg.stations],
                                            cfg.bottleneck_station.id, unit), width="stretch")
    st.dataframe(
        pd.DataFrame([{
            "İstasyon": s.name,
            "Makine": s.machines,
            "İşlem süresi (dk)": s.process_time_min,
            f"Kapasite ({unit}/sa)": round(cfg.station_capacity(s) * 60, 2),
            "MTBF (sa)": s.mtbf_hours,
            "MTTR (sa)": s.mttr_hours,
            "Weibull şekli": s.weibull_shape,
            f"Duruş maliyeti ({cfg.currency}/sa)": s.downtime_cost_per_hour,
            "Sonraki ara stok": s.buffer_after if s.buffer_after else "–",
        } for s in cfg.stations]),
        hide_index=True, width="stretch",
    )
    if cfg.fleet.enabled:
        st.markdown("##### Makine parkı")
        st.dataframe(pd.DataFrame([{
            "Makine": f"{s.id}-{k + 1}", "İstasyon": s.name,
            "Model": cfg.fleet.model(mp.model).name if mp.model else "–", "Yaş": mp.age,
            "MTBF (sa)": round(mp.mtbf_hours, 1), "MTTR (sa)": round(mp.mttr_hours, 2),
            "İşlem süresi (dk)": round(mp.process_time_min, 2),
        } for s in cfg.stations for k in range(s.machines) for mp in [cfg.machine_params(s, k)]]),
            hide_index=True, width="stretch")
        st.caption("MTBF ve MTTR, istasyon değerlerine model katsayısı ve yaş etkisi uygulanarak hesaplanır.")
    pol = st.radio("Durum dağılımı için kural", POLICY_ORDER, index=1, horizontal=True, key="state_policy")
    run = cached_single(yaml_text, technicians, days, pol, int(seed), maint)
    st.plotly_chart(charts.machine_states(run.machines, station_names), width="stretch")

# ---- single run ---------------------------------------------------------------------------------------
with tab_run:
    c1, c2 = st.columns([1, 3])
    with c1:
        run_seed = st.number_input("Seed", 0, 10_000, int(seed), step=1, key="run_seed")
        gantt_policy = st.radio("Gantt için kural", POLICY_ORDER, index=1, key="gantt_policy")
        window = st.slider("Gösterilecek saat aralığı", 0, days * 24, (0, min(72, days * 24)), step=6)
    runs = {p: cached_single(yaml_text, technicians, days, p, int(run_seed), maint) for p in POLICY_ORDER}
    with c2:
        st.plotly_chart(charts.cumulative_gap({p: r.output for p, r in runs.items()}, TREATMENT, BASELINE, unit),
                        width="stretch")

    rep = runs[gantt_policy].repairs
    shown = rep[(rep["end_h"] >= window[0]) & (rep["start_h"] <= window[1])]
    pm_all = runs[gantt_policy].pms
    pm_shown = pm_all[(pm_all["end_h"] >= window[0]) & (pm_all["start_h"] <= window[1])] if len(pm_all) else pm_all
    fig = charts.repair_gantt(shown, station_names, runs[gantt_policy].technician_labels, pm_shown)
    fig.update_xaxes(range=list(window))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Bakım kayıtları")
    cols = {"machine": "Makine", "station": "İstasyon", "technician_label": "Teknisyen", "requested_h": "Arıza (sa)",
            "start_h": "Başlangıç (sa)", "wait_h": "Bekleme (sa)", "repair_h": "Tamir (sa)"}
    if gantt_policy == TREATMENT:
        cols |= {"dispatch_score": "Skor", "dispatch_impact": "Hat etkisi", "dispatch_urgency": "Aciliyet"}
    log = shown[list(cols)].rename(columns=cols).copy()
    st.dataframe(log.round(2), hide_index=True, width="stretch")

# ---- what-if ------------------------------------------------------------------------------------------------
with tab_whatif:
    st.markdown(
        "Teknisyen eklemek mi, önceliklendirmeyi iyileştirmek mi? "
        "Her teknisyen sayısı için iki kural da aynı seed'lerle çalıştırılır."
    )
    c1, c2 = st.columns(2)
    max_tech = c1.slider("En fazla teknisyen", 2, 6, 4)
    sweep_reps = c2.slider("Tekrar sayısı (her nokta)", 5, 30, 10, step=5)
    if st.button("Analizi çalıştır", type="primary"):
        st.session_state["sweep_args"] = (ideal_yaml_text, days, tuple(range(1, max_tech + 1)), sweep_reps, int(seed), maint)
    if "sweep_args" in st.session_state:
        with st.spinner("Teknisyen senaryoları simüle ediliyor..."):
            sweep = cached_sweep(*st.session_state["sweep_args"])
        summ = summarize(sweep, ["throughput", "total_cost", "technician_utilization"], by=["policy", "technicians"])
        left, right = st.columns(2)
        left.plotly_chart(charts.sweep_line(summ, "throughput", f"Üretim ({unit})", POLICY_ORDER),
                          width="stretch")
        right.plotly_chart(charts.sweep_line(summ, "total_cost", f"Toplam maliyet ({cfg.currency})",
                                             POLICY_ORDER), width="stretch")
        st.caption("Noktalar ortalama, çubuklar %95 güven aralığı. Toplam maliyet = makine duruşu + teknisyen "
                   "işçiliği (yalnızca iş süresi) + yedek parça. Bu analiz ideal ekiple çalışır"
                   + ("; vardiya ve uzmanlık etkisi için **🧰 Ekip ve eğitim** sekmesine bakın." if crew_on else "."))

# ---- method ------------------------------------------------------------------------------------------------------
with tab_method:
    st.markdown("""
### Model
- **Ayrık olay simülasyonu** (SimPy). Seri bir hat: her istasyonda paralel eş makineler, istasyonlar arasında sınırlı ara stoklar.
- Makineler yalnızca **çalışırken yaşlanır**. Arızalar arası süre **Weibull** dağılımlı (şekil > 1: aşınmaya bağlı artan arıza riski).
- Tamir süresi **lognormal** dağılımlı. Teknisyenler ortak bir kuyruktan iş alır.
- Her makinenin arıza, tamir ve işlem için ayrı rastgele sayı akışı var (**ortak rastgele sayılar**).
  Böylece iki kural aynı arıza senaryosu üzerinde karşılaştırılır ve fark *eşleştirilmiş* olarak test edilir.

### Kritiklik skoru
Bir teknisyen boşa çıktığı anda bekleyen her arızalı makine için yeniden hesaplanır:
""")
    st.latex(r"\text{skor} = \frac{\text{duruş maliyeti/sa} \times \text{hat etkisi} \times \text{aciliyet}}{\text{beklenen tamir süresi}}")
    st.markdown(f"""
- **Hat etkisi** ({cfg.criticality.impact_floor}–1): istasyonun kalan kapasitesi hattın darboğaz kapasitesinin
  altına düşüyor mu? Paralel eşler kaybı karşılayabiliyorsa düşük, istasyon tamamen durduysa 1.
- **Aciliyet** ({cfg.criticality.urgency_floor}–1): arızanın hatta yayılma riski. Sonraki ara stok boşalmak üzereyse
  (aşağı akış aç kalır) ya da önceki ara stok dolmak üzereyse (yukarı akış bloke olur) yükselir.
- **Beklenen tamir süresine bölmek** WSPT (ağırlıklı en kısa işlem süresi) kuralıdır: tamir saati başına
  kurtarılan kaybı maksimize eder.

### Veri ve kalibrasyon
- Weibull şekil parametresi (**β = 2,17**, %95 GA 2,06–2,28), Microsoft Azure Predictive Maintenance verisindeki
  2.897 bileşen ömründen **sansürlü maksimum olabilirlik** yöntemiyle tahmin edildi. Ömürlerin %80'i sansürlü
  (parça bozulmadan değiştirilmiş). Sansürü yok saymak ortalama ömrü %38–60 eksik tahmin ettirirdi.
- Kritiklik kuralının kazancı β = 1 … 3 aralığında korunuyor; sonuç kalibrasyona bağlı değil.
- Ayrıntılar: `notebooks/01_failure_calibration.ipynb`

### Bakım stratejileri
- **Reaktif:** makine yalnızca arızalandığında tamir edilir.
- **Periyodik:** makine, MTBF'nin belirli bir katı kadar çalıştıktan sonra durumuna bakılmadan bakıma alınır.
- **Kestirimci:** bir sensör makinenin kalan ömür payını tahmin eder; tahmin eşiğin altına düşünce bakım istenir.
  Tahmin, her ömür için ± hata kadar sapar: hata büyükse bakım ya erken yapılır ya da makine bakımdan önce bozulur.
- Planlı bakım makineyi tamir gibi yeniler ve tamir süresinin ayarlanabilir bir oranı kadar sürer (varsayılan %40).
  Bakım talebi gelince makine çalışmaya devam eder; teknisyen gelince durur. Teknisyenler planlı bakıma
  yalnızca bekleyen arıza yokken gider.

### Maliyet ve yatırım
- Toplam maliyet = duruş + teknisyen işçiliği + tamir parçası + planlı bakım parçası + sensör işletme gideri.
- Planlı bakım parçası, istasyonun tamir parçası maliyetinin bir oranıdır (varsayılan %50: arıza, çevre
  parçalara zarar vermediği için planlı değişim daha ucuzdur).
- **Amorti süresi** = sensör yatırımı ÷ aylık net tasarruf. Tasarruf, sensörsüz en iyi alternatif olan
  periyodik bakıma göre ölçülür; reaktif bakıma göre ölçülse sensör, periyodik bakımın da sağlayabileceği
  kazancı kendine yazmış olurdu.

### Bakım ekibi
- **İdeal ekip** (varsayılan): belirtilen sayıda teknisyen 7/24 görevde, her arızayı tamir edebiliyor ve makineye anında ulaşıyor.
- **Gerçekçi ekip:** 8 saatlik 3 vardiya, her teknisyen mekanikçi, elektrikçi ya da çift becerili. Her arıza, istasyona
  özgü bir olasılıkla elektrik arızasıdır. Teknisyen atölyeden ya da son işinden makineye yürür; kritiklik skorunda
  beklenen süre = yol + tamir. Vardiya biterken süren iş fazla mesaiyle bitirilir (%50 zamlı, İş Kanunu md. 41).
- Ekip karşılaştırmalarında maliyet bordroyla hesaplanır: boşta geçen vardiya saati de ödenir.

### Makine parkı ve yenileme
- Makine parkı açıkken her makinenin bir modeli ve yaşı var. Model, istasyonun MTBF, MTTR, hız ve parça maliyetini
  bir katsayıyla değiştirir; yaş bunları her yıl bileşik olarak kötüleştirir.
- Kritiklik skoru makinenin kendi beklenen tamir süresini kullanır (model ve yaş planlamacı tarafından bilinir).
- **Yenileme analizi:** her makine sırayla yeni bir makineyle değiştirilir, aynı arıza senaryolarıyla. Aylık fayda =
  maliyet tasarrufu + ek üretim × birim katkı payı. Amorti = makine fiyatı ÷ aylık fayda. Eski makinenin hurda/satış
  değeri, finansman maliyeti ve vergi etkisi modele dahil değildir.

### Sınırlamalar
- MTBF seviyeleri, tamir süreleri ve maliyetler senaryoya özgü mühendislik tahminleridir. Veriden yalnızca ömür
  dağılımının *şekli* aktarıldı.
- Sensör ve parça fiyatları piyasa araştırması ve tahmindir (Aralık 2026). Kurulum projesi, eğitim ve
  veri altyapısı gibi tek seferlik proje giderleri ile sensörün öğrenme süresi modele dahil değildir.
- Gerçekçi ekipte teknisyen yalnızca kendi uzmanlığındaki arızayı tamir eder; yetkinlik içinde hız farkı yok.
  Planlı bakımı her teknisyen yapabilir. Vardiya devrinde yarım iş devredilmez, çıkan teknisyen bitirir.
""")
