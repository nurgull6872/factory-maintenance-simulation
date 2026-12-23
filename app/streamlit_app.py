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

import charts  # noqa: E402
from factorysim import FactoryConfig, config_from_dict, run_simulation  # noqa: E402
from factorysim.experiments import paired_difference, run_replications, summarize, sweep_technicians  # noqa: E402

BASELINE, TREATMENT = "FIFO", "Kritiklik"
POLICY_ORDER = [BASELINE, TREATMENT]

st.set_page_config(page_title="Fabrika Bakım Simülasyonu", page_icon="🏭", layout="wide")


# ---- data access (cached) -------------------------------------------------------------
def build_config(yaml_text: str, technicians: int, days: int) -> FactoryConfig:
    return config_from_dict(yaml.safe_load(yaml_text)).with_overrides(technicians=technicians, horizon_days=days)


@st.cache_data(show_spinner=False)
def cached_replications(yaml_text: str, technicians: int, days: int, reps: int, seed: int) -> pd.DataFrame:
    return run_replications(build_config(yaml_text, technicians, days), POLICY_ORDER, reps, seed, workers=1)


@st.cache_data(show_spinner=False)
def cached_single(yaml_text: str, technicians: int, days: int, policy: str, seed: int):
    return run_simulation(build_config(yaml_text, technicians, days), policy, seed)


@st.cache_data(show_spinner=False)
def cached_sweep(yaml_text: str, days: int, counts: tuple[int, ...], reps: int, seed: int) -> pd.DataFrame:
    return sweep_technicians(build_config(yaml_text, 1, days), POLICY_ORDER, counts, reps, seed, workers=1)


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
    key = st.selectbox("Fabrika", list(scenario_texts), format_func=lambda k: scenario_names[k])
    yaml_text = scenario_texts[key]
    base_cfg = config_from_dict(yaml.safe_load(yaml_text))

    technicians = st.slider("Teknisyen sayısı", 1, 6, base_cfg.technicians)
    days = st.slider("Simülasyon süresi (gün)", 7, 90, int(base_cfg.horizon_days), step=1)
    reps = st.slider("Monte Carlo tekrar sayısı", 5, 50, 20, step=5,
                     help="Her kural aynı rastgele arıza senaryolarıyla bu kadar kez çalıştırılır.")
    seed = st.number_input("Başlangıç seed", 0, 10_000, 0, step=1)
    st.caption(
        "Aynı seed, iki kural için de aynı arıza zamanlarını üretir. "
        "Fark yalnızca bakım önceliklendirmesinden gelir."
    )

cfg = build_config(yaml_text, technicians, days)
unit = cfg.unit_name
station_names = [s.name for s in cfg.stations]

# ---- header -------------------------------------------------------------------------------------
st.title("🏭 Fabrika Bakım Önceliklendirme Simülasyonu")
st.markdown(
    f"**{cfg.name}**: {len(cfg.stations)} istasyon, {cfg.total_machines} makine, "
    f"**{cfg.technicians} teknisyen**, {days} gün. "
    "Aynı anda birden fazla makine arızalandığında bakım ekibi önce hangisine gitmeli? "
    f"**{BASELINE}** (ilk bozulan önce) ile **{TREATMENT} skoru** (o anki hat etkisine göre) karşılaştırılıyor."
)

with st.spinner(f"{reps} tekrar × 2 kural simüle ediliyor..."):
    df = cached_replications(yaml_text, technicians, days, reps, int(seed))

tab_results, tab_line, tab_run, tab_whatif, tab_method = st.tabs(
    ["📊 Sonuçlar", "🏭 Hat yapısı", "🔍 Tek koşu detayı", "👷 Teknisyen sayısı", "ℹ️ Yöntem"]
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

# ---- line structure -----------------------------------------------------------------------------------
with tab_line:
    st.plotly_chart(charts.station_capacity(cfg.stations, cfg.bottleneck_station.id), width="stretch")
    st.dataframe(
        pd.DataFrame([{
            "İstasyon": s.name,
            "Makine": s.machines,
            "İşlem süresi (dk)": s.process_time_min,
            "Kapasite (parti/sa)": round(s.capacity_per_min * 60, 2),
            "MTBF (sa)": s.mtbf_hours,
            "MTTR (sa)": s.mttr_hours,
            "Weibull şekli": s.weibull_shape,
            f"Duruş maliyeti ({cfg.currency}/sa)": s.downtime_cost_per_hour,
            "Sonraki ara stok": s.buffer_after if s.buffer_after else "–",
        } for s in cfg.stations]),
        hide_index=True, width="stretch",
    )
    pol = st.radio("Durum dağılımı için kural", POLICY_ORDER, index=1, horizontal=True, key="state_policy")
    run = cached_single(yaml_text, technicians, days, pol, int(seed))
    st.plotly_chart(charts.machine_states(run.machines, station_names), width="stretch")

# ---- single run ---------------------------------------------------------------------------------------
with tab_run:
    c1, c2 = st.columns([1, 3])
    with c1:
        run_seed = st.number_input("Seed", 0, 10_000, int(seed), step=1, key="run_seed")
        gantt_policy = st.radio("Gantt için kural", POLICY_ORDER, index=1, key="gantt_policy")
        window = st.slider("Gösterilecek saat aralığı", 0, days * 24, (0, min(72, days * 24)), step=6)
    runs = {p: cached_single(yaml_text, technicians, days, p, int(run_seed)) for p in POLICY_ORDER}
    with c2:
        st.plotly_chart(charts.cumulative_gap({p: r.output for p, r in runs.items()}, TREATMENT, BASELINE, unit),
                        width="stretch")

    rep = runs[gantt_policy].repairs
    shown = rep[(rep["end_h"] >= window[0]) & (rep["start_h"] <= window[1])]
    fig = charts.repair_gantt(shown, station_names, technicians)
    fig.update_xaxes(range=list(window))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Bakım kayıtları")
    cols = {"machine": "Makine", "station": "İstasyon", "technician": "Teknisyen", "requested_h": "Arıza (sa)",
            "start_h": "Başlangıç (sa)", "wait_h": "Bekleme (sa)", "repair_h": "Tamir (sa)"}
    if gantt_policy == TREATMENT:
        cols |= {"dispatch_score": "Skor", "dispatch_impact": "Hat etkisi", "dispatch_urgency": "Aciliyet"}
    log = shown[list(cols)].rename(columns=cols).copy()
    log["Teknisyen"] = log["Teknisyen"] + 1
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
        st.session_state["sweep_args"] = (yaml_text, days, tuple(range(1, max_tech + 1)), sweep_reps, int(seed))
    if "sweep_args" in st.session_state:
        with st.spinner("Teknisyen senaryoları simüle ediliyor..."):
            sweep = cached_sweep(*st.session_state["sweep_args"])
        summ = summarize(sweep, ["throughput", "total_cost", "technician_utilization"], by=["policy", "technicians"])
        left, right = st.columns(2)
        left.plotly_chart(charts.sweep_line(summ, "throughput", f"Üretim ({unit})", POLICY_ORDER),
                          width="stretch")
        right.plotly_chart(charts.sweep_line(summ, "total_cost", f"Toplam maliyet ({cfg.currency})",
                                             POLICY_ORDER), width="stretch")
        st.caption("Noktalar ortalama, çubuklar %95 güven aralığı. "
                   "Toplam maliyet = makine duruş maliyeti + teknisyen işçilik maliyeti (yalnızca tamir süresi).")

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

### Sınırlamalar
- MTBF seviyeleri, tamir süreleri ve maliyetler tekstile özgü mühendislik tahminleridir. Veriden yalnızca ömür
  dağılımının *şekli* aktarıldı.
- Yalnızca arıza sonrası tamir modelleniyor. Önleyici ve kestirimci bakım sonraki aşamada eklenecek.
- Teknisyenler arasında yol süresi ve yetkinlik farkı yok.
""")
