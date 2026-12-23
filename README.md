# Factory Maintenance Prioritization Simulation

**[English](#english) · [Türkçe](#türkçe)**

![Dashboard](docs/img/results.png)

---

## English

### The problem

A maintenance crew is always smaller than the number of machines it looks after. When three
machines break down within the same hour, the crew has to decide **which one to fix first**.
Most shops answer "whichever broke first" (FIFO). But a stopped machine that has five running
twins costs far less than the only machine at the line's bottleneck.

This project builds a discrete-event simulation of a production line and measures how much
a **criticality-based dispatching rule** improves output compared with FIFO. The default
scenario is a cotton weaving mill (spinning → weaving → dyeing). The engine itself is
sector-agnostic: a new factory is just another YAML file. The failure model is **calibrated
on real-format maintenance logs** with censored survival analysis
([notebook](notebooks/01_failure_calibration.ipynb)).

### Key results (textile scenario, 30 paired replications, 30 days, 2 technicians)

| Metric | FIFO | Criticality | Change | 95% CI of difference |
|---|---:|---:|---:|---:|
| Output (lots) | 3,747 | 3,797 | **+1.33%** | [+40, +60] lots |
| Downtime cost (TRY) | 8.17 M | 7.98 M | **−2.32%** | [−264k, −115k] |
| Technician wait at the bottleneck | 40 min | 22 min | **−45%** | [−22, −14] min |
| Average technician wait (all failures) | 40 min | 41 min | +4% | [−0, +4] min (n.s.) |

* The criticality rule produced more output in **97%** of replications. Every replication uses the
  same failure times for both rules (common random numbers), so the difference comes only from
  the dispatching decision.
* **The trade-off is deliberate.** Machines whose parallel twins keep the station running are made
  to wait, so the average wait barely changes (+4%, not significant) while the wait where it matters
  drops by almost half.
* **The rule pays off most when the crew is scarce:**

| Technicians | Extra output vs FIFO |
|---:|---:|
| 1 | +72 lots (+2.5%) |
| 2 | +50 lots (+1.3%) |
| 3 | +5 lots |
| 4 | +1 lot |

  With 2 technicians, smarter prioritization recovers about half of the output gain you would get
  from hiring a third technician, at no extra cost.

![What-if: number of technicians](docs/img/whatif.png)

### Data & calibration

The Weibull **shape** of the failure model comes from the
[Microsoft Azure Predictive Maintenance](https://github.com/ashishpatel26/predictive_maintenance_using_machine-learning_microsoft_casestudy)
sample: 100 machines, 4 components, one year of failures and replacements
([notebook](notebooks/01_failure_calibration.ipynb)).

- 2,897 component lives, **80% right-censored**: most parts are replaced before they fail.
- Censored maximum-likelihood fit: **β = 2.17** (95% bootstrap CI 2.06–2.28), i.e. clear **wear-out**.
  The fit is checked against Kaplan–Meier curves.
- Ignoring censoring would underestimate mean life by **38–60%**.
- **Robustness:** the criticality rule's gain holds across β = 1 … 3 (+37 to +50 lots, all significant),
  so the conclusion does not hinge on the calibration.
- Only the *shape* is transferred. MTBF levels, repair times and costs stay textile-specific engineering
  estimates, because the reference data is neither textile nor contains repair durations.

### Maintenance strategy: wait for failures or maintain ahead?

Planned maintenance (PM) renews a machine like a repair, but it is scheduled. Technicians do PM only when
no repair is waiting, and the machine stops while it is maintained. Three strategies, 30 paired
replications, criticality dispatching ([`scripts/maintenance_study.py`](scripts/maintenance_study.py)):

Total cost = downtime + technician labour + repair parts + PM parts + sensor operating cost (monthly, sensor capex
excluded: it is the investment analysed below).

| Strategy | Output (lots) | Total cost (TRY/month) | Failures |
|---|---:|---:|---:|
| Reactive (repair after failure) | 3,797 | 12.82 M | 443 |
| Preventive, every 0.9 × MTBF of operation (best interval) | 3,895 (**+2.6%**) | 11.30 M (**−11.8%**) | 285 |
| Preventive, every 0.3 × MTBF (too often) | 3,747 (−1.3%) | 16.92 M (**+31.9%**) | 92 |
| Predictive, sensor error ±20% of life | 4,031 (**+6.2%**) | 8.39 M (**−34.6%**) | 104 |
| Predictive, perfect sensor (upper bound) | 4,129 (+8.7%) | 6.07 M (−52.7%) | 1 |

![Maintenance strategy](docs/img/maintenance.png)

What the study shows:
- **The interval matters.** Maintaining too often is worse than not maintaining at all: machines stop
  needlessly and the crew climbs to 87% utilization. The cost curve over the interval is U-shaped.
- **Sensor quality has a measurable value.** Output and cost degrade smoothly as the remaining-life
  estimate gets noisier; even a ±40% sensor still beats the best fixed interval.
- **Prioritization and prediction are substitutes.** The criticality rule adds +50 lots under reactive
  maintenance, +6 under the best preventive interval and +2 under predictive (both CIs include 0),
  because there are too few failures left to compete for technicians.
- **The key assumption is that a planned stop is shorter than a repair** (here 40% of the repair time;
  parts and plan are ready). With PM at 70% of the repair time, a fixed interval (0.8 × MTBF) costs more
  than reactive (13.02 M vs 12.82 M) while predictive still wins (10.50 M); at 100% predictive is only
  marginally cheaper (12.37 M). The dashboard lets you change this assumption.

### Sensor investment: when does it pay back, and where do the sensors go first?

Sensors are compared with the **best sensor-free alternative** (preventive at its best interval), not with
reactive maintenance: otherwise the sensor would take credit for savings a maintenance calendar already gives.
Every run stores each cost item separately, so the dashboard re-prices results instantly without re-simulating.

Default prices: **USD 1,000 per machine** (about two wireless vibration sensors, gateway share, installation),
**USD 25 per machine per month** (subscription, software, connectivity), 1 USD = 51 TRY, PM parts = 50% of a
repair's parts. Station repair-parts costs are engineering estimates in [`configs/textile.yaml`](configs/textile.yaml).

- **Whole line (26 machines, ±20% sensor):** 1.33 M TRY investment, 2.91 M TRY net saving per month,
  **payback ≈ 2 weeks**, 33.6 M TRY net in the first year.
- **Payback is short because downtime is expensive** in this scenario. The heatmap shows where it stops
  being obvious: a USD 20,000-per-machine system with a ±40% sensor needs **2.3 years**.
- **Rank by payback, not by output.** Dyeing comes first (expensive downtime and parts, 3 days payback);
  the blowroom bottleneck is second but brings by far the most output (+84 lots from a single sensor).
  Ring spinning comes last: six machines whose parallel twins already absorb a failure.
- **Diminishing returns:** the first two stations deliver 36% of the whole-line saving for 12% of the capex.
  The marginal payback of each added station rises from 3 days to 1.5 months.

![Sensor investment](docs/img/investment.png)

Sources for the default prices (December 2026; all adjustable in the dashboard):
[Amazon Monitron pricing](https://aws.amazon.com/monitron/pricing/) (5-sensor pack USD 575, service USD 50/sensor/year),
[Automation World on Monitron](https://automationworld.com/factory/plant-maintenance/article/22670884/amazon-enters-the-predictive-maintenance-space),
[Phase IV industrial wireless vibration sensor](https://www.phaseivengr.com/?p=6757) (USD 579),
[Advantech WISE-2410 at RS](https://uk.rs-online.com/web/p/vibration-sensors/0657054),
[Tractian on sensor cost components](https://tractian.com/en/blog/condition-monitoring-sensor-cost),
[ifm on multi-sensor setups](https://www.ifm.com/us/en/us/predictive-maintenance/differentiation) (~USD 3,000 per machine).
The widely quoted "a failure costs 3–5× a planned job" has no traceable primary source
([ReliaMag](https://reliamag.com/topics/guides/reactive-maintenance-cost-multiplier/index.md)), so the PM-parts share is a
stated estimate (50%) rather than a borrowed ratio. [NIST AMS 100-34](https://nvlpubs.nist.gov/nistpubs/ams/NIST.AMS.100-34.pdf)
reports 52.7% less unplanned downtime in plants leaning on predictive/preventive maintenance, which is the same direction
and order of magnitude as the simulation.

### Realistic crew: shifts, skills, walking, and cross-training vs hiring

The headline results use an idealised crew: 2 generalists on duty 24/7 who reach any machine instantly.
A real crew works shifts with a thin night shift, a mechanic cannot fix an electrical fault, and
technicians walk to the machine ([`scripts/crew_study.py`](scripts/crew_study.py), 30 paired replications,
criticality dispatching, reactive maintenance). The realistic crew: day 06–14 and evening 14–22 each have a
mechanic and an electrician, the night shift 22–06 has one mechanic. Each station has a share of electrical
failures (25–50%, higher on electronics-heavy winding and air-jet looms); stations sit 0–420 m apart.

| Crew model, step by step | Output (lots) | Change |
|---|---:|---:|
| Idealised: 2 generalists 24/7, no walking | 3,797 | |
| + shifts and walking (still 2 per shift) | 3,811 | +14 |
| + a single technician at night | 3,743 | −68 |
| + mechanical / electrical skills (realistic) | 3,531 | **−212** |

- **Shifts and walking alone cost nothing**: at shift change the outgoing technician finishes the job in
  overtime (~166 h/month) while the incoming one starts the next, which offsets the walking time.
- **Skills are the expensive part.** An electrical failure at night waits for the day electrician:
  electrical failures wait 3.7 h on average, mechanical ones 1.6 h.
- **Who to cross-train is not obvious, so the simulation picks it greedily**: at each step every untrained
  technician is tried and the one that lowers total cost most is trained. The order is: night mechanic,
  day electrician, evening electrician, evening mechanic, day mechanic. Once the night mechanic can do
  electrical work, mechanical jobs pile up instead, so teaching electricians mechanics beats teaching
  mechanics electrics.

Monthly cost includes the crew payroll (an idle technician is still paid): 450 TRY/h fully loaded,
overtime at +50% (Turkish Labour Law art. 41). Cross-training is assumed to cost 75,000 TRY per person
once plus a 10% wage premium (estimates, adjustable in the dashboard).

| Option | Output (lots) | Monthly cost (TRY) | Saving / month | One-off | First-year net |
|---|---:|---:|---:|---:|---:|
| Current crew | 3,531 | 15.70 M | | | |
| Cross-train 1 (night mechanic) | 3,648 | 15.04 M | 0.66 M | 75 k | 7.8 M |
| Cross-train 3 | 3,701 | 14.29 M | 1.41 M | 225 k | 16.7 M |
| Cross-train all 5 | 3,743 | 13.84 M | 1.86 M | 375 k | **21.9 M** |
| Hire a night electrician (+108 k/month payroll) | 3,706 | 14.29 M | 1.41 M | | 16.9 M |

- **Training three people matches one new hire; training four or five beats it.**
- **Prioritization matters more with a realistic crew:** the criticality rule's gain over FIFO doubles,
  from +50 to **+100 lots** (95% CI +75 … +125, better in 97% of replications).

The dashboard has a toggle that switches every tab to the realistic crew.

![Crew and cross-training](docs/img/crew.png)

### Machine fleet: which machines should be replaced first?

In a real mill machines of one station are not identical. With the fleet switched on, every machine has a
model and an age ([`configs/textile.yaml`](configs/textile.yaml)): a model scales the station's MTBF, MTTR,
speed and parts cost, and age worsens them by 1.5% (MTBF), 1% (MTTR) and 1.5% (parts) per year, compounded.
The textile mill then has 3–25-year-old machines, including four old rapier looms next to four air-jet looms;
output drops to 3,552 lots and technician utilization rises to 79%.

[`scripts/fleet_study.py`](scripts/fleet_study.py) replaces each machine in turn by a new one (same failure
scenarios), ranks them by payback, then replaces them cumulatively in that order. Monthly benefit = cost saving
(downtime, labour, parts) + extra output × contribution margin (3,000 TRY/lot, consistent with the bottleneck's
downtime cost). New machine prices are not published by the makers; the scenario uses rough estimates
(e.g. ~USD 90k per air-jet loom, ~USD 450k for a blowroom line) and the dashboard has a price multiplier.

| Rank | Machine | Price (TRY) | Monthly benefit (TRY) | Payback |
|---:|---|---:|---:|---:|
| 1–4 | the four rapier looms (15–24 years) | 4.6 M each | 0.70–0.92 M each | 5.0–6.6 months |
| 5 | dyeing jet, 20 years | 15.3 M | 2.29 M | 6.7 months |
| 6 | drawing frame, 16 years | 3.1 M | 0.41 M | 7.5 months |
| 7 | carding machine, 21 years | 6.1 M | 0.79 M | 7.8 months |
| 10 | blowroom line (bottleneck), 14 years | 23.0 M | 1.62 M | 14.2 months |
| 18, 19, 21, 23 | old ring frames (11–25 years) | 15.3 M each | 0.17–0.27 M each | 4.7–7.7 years |

- **8 of 26 machines pay back within a year** (58 M TRY together).
- **Cheap and failure-prone first.** Old looms are inexpensive and break often; their failures also keep the
  crew busy, so replacing them shortens every other machine's wait.
- **The bottleneck brings the most output but not the fastest payback.** A new blowroom line adds 111 lots a
  month, but its price puts it at 14 months.
- **Ring frames are the worst candidates** despite being the oldest: six parallel frames absorb one failure.
- Replacing the top 8 together saves 7.0 M TRY a month: less than the sum of the singles (8.2 M), because the
  crew congestion each one relieves overlaps.

![Machine renewal](docs/img/fleet.png)

### Second scenario: a PET bottling line, same engine, different answers

[`configs/beverage.yaml`](configs/beverage.yaml) is a 24,000 bottles/hour water and soft-drink line (one unit =
a pallet of 1,200 bottles): blow molder, filler-capper, two labelers in parallel, inspection, case packer,
palletizer. It is deliberately unlike the mill: mostly single machines, conveyor-sized buffers, a V-curve
(the filler is the slowest machine), frequent short breakdowns, one technician. No engine code is
scenario-specific; every study above was rerun on it with the same scripts.

| 30 paired replications, 30 days | Textile mill | Bottling line |
|---|---:|---:|
| Structure | 8 stations, 26 machines, parallel twins | 6 stations, 7 machines, mostly single |
| Line efficiency (reactive, criticality rule) | 87.9% | 75.8% |
| Criticality rule vs FIFO, output | **+1.3%** (CI +40 … +60 lots) | −0.0% (CI −5 … +2, n.s.) |
| Predictive maintenance (±20% sensor) vs reactive | output +6.2%, cost −34.6% | output **+13.0%**, cost −29.0% |
| Sensor payback, whole line | ~2 weeks | ~6 days |
| Realistic crew vs idealised, output | −7.0% | −11.4% |
| Best crew move | cross-train 3 ≈ hire 1 | cross-training the night mechanic alone recovers 95% of what the skill split costs |
| First machine to replace | old rapier looms (5 months) | old case packer (8.7 months) |
| Replacing several machines together | less than the sum of the singles | **more** than the sum |

- **Prioritization only pays where machines differ in criticality.** On the bottling line almost every machine
  stops the whole line within minutes, so every failure is equally urgent, and with one technician at 34%
  utilization a queue rarely forms. The criticality rule is neither better nor worse than FIFO there.
- **Prevention is worth more on a series line of single machines:** every avoided failure is an avoided line stop.
- **Renewals overlap in the mill but compound on the bottling line.** In the mill, part of each renewal's benefit
  is relieving a busy crew, and those reliefs overlap. On a series line, availabilities multiply, so improving
  one machine makes improving the next one worth more.

### How it works

**Model** ([`src/factorysim/model.py`](src/factorysim/model.py))
- Serial line of stations. Each station has identical parallel machines, and finite buffers sit
  between stations, so starvation and blocking propagate along the line.
- Machines age only while they are **operating**. Time to failure is **Weibull** distributed
  (shape > 1, wear-out) and repair time is **lognormal**.
- Technicians pull jobs from a shared queue. The policy is evaluated **at dispatch time**, so a
  dynamic rule sees the line as it is at that moment.
- Each machine has independent random streams for failures, repairs and processing. That gives
  common random numbers across policies, and the comparison is a **paired** t-test.

**Criticality score** ([`src/factorysim/policies.py`](src/factorysim/policies.py))

```
score = downtime_cost_per_hour × line_impact × urgency / expected_repair_hours
```

- **line_impact**: does losing this machine push its station below the line's bottleneck
  capacity? Low if parallel twins can absorb the loss, 1 if the whole station is down.
- **urgency**: risk that the outage spreads. It rises when the downstream buffer is about to run
  empty or the upstream buffer is about to fill up.
- Dividing by repair time is the **WSPT** rule, which maximizes the loss recovered per technician hour.

### Run it

```bash
uv sync                                                   # Python 3.12 + dependencies
uv run streamlit run app/streamlit_app.py                 # interactive dashboard
uv run python scripts/run_experiment.py configs/textile.yaml --reps 30   # reproduce the tables above
uv run python scripts/maintenance_study.py configs/textile.yaml --reps 30 # maintenance strategy + sensor study
uv run python scripts/crew_study.py configs/textile.yaml --reps 30        # realistic crew and cross-training
uv run python scripts/fleet_study.py configs/textile.yaml --reps 30       # machine renewal ranking
# the same scripts take configs/beverage.yaml; results go to results/<scenario>/
uv run pytest                                             # tests

# calibration notebook
uv run python scripts/download_azure_pdm.py               # fetch the reference data (not redistributed)
uv sync --group notebook && uv run jupyter lab notebooks/
```

### Add your own factory

Copy [`configs/textile.yaml`](configs/textile.yaml) and edit the stations. The dashboard picks up
every YAML file in `configs/` automatically.

```yaml
stations:
  - id: press
    name: "Press"
    machines: 2
    process_time_min: 4
    mtbf_hours: 60
    mttr_hours: 1.5
    weibull_shape: 1.5
    downtime_cost_per_hour: 9000
    buffer_after: 20      # omitted only for the last station
```

### Project structure

```
src/factorysim/   simulation engine (config, model, policies, KPIs, experiments, calibration, economics)
notebooks/        calibration analysis (renders on GitHub)
app/              Streamlit dashboard and Plotly charts
configs/          factory scenarios (YAML)
scripts/          experiment runners, data download
results/          precomputed studies per scenario (results/textile/, results/beverage/) read by the dashboard
tests/            pytest suite
```

### Limitations and roadmap

- [x] Failure-time distribution calibrated on public maintenance data (Weibull shape).
- [ ] MTBF levels, repair times and costs are still engineering estimates; a plant's own logs would
      replace them through the same notebook.
- [x] Preventive (time-based) and predictive (sensor-based) maintenance, with interval and sensor-quality sweeps.
- [x] Repair and PM parts cost, sensor capex and opex; payback, price × quality sensitivity, station ranking.
- [ ] One-off project costs (integration, training, data platform) and the sensor's learning period are not modelled.
- [x] Realistic crew: shifts, mechanical/electrical skills, walking time; cross-training vs hiring.
- [ ] No speed differences between technicians of the same skill; a half-done job is not handed over at shift change.
- [x] Machine heterogeneity (model and age) and a renewal ranking.
- [x] Second scenario (PET bottling line) with every study rerun.
- [ ] Renewal ignores the old machine's resale value, financing and tax.

---

## Türkçe

### Problem

Bakım ekibi her zaman makine sayısından küçüktür. Aynı saat içinde üç makine arızalandığında
ekip **önce hangisine gideceğine** karar vermek zorundadır. Çoğu fabrikada cevap "ilk bozulan
önce"dir (FIFO). Oysa beş paralel eşi çalışmaya devam eden bir makinenin duruşu, hattın
darboğazındaki tek makinenin duruşundan çok daha ucuzdur.

Bu proje bir üretim hattının ayrık olay simülasyonunu kurar ve **kritiklik bazlı bir bakım
önceliklendirme kuralının** FIFO'ya göre üretimi ne kadar artırdığını ölçer. Varsayılan senaryo
bir pamuklu dokuma tesisidir (iplik → dokuma → boya-terbiye). Motor sektörden bağımsızdır: yeni
bir fabrika eklemek için bir YAML dosyası yazmak yeterlidir. Arıza modeli, sansürlü hayatta kalma
analiziyle **gerçek formatta bakım kayıtlarından kalibre edilmiştir**
([notebook](notebooks/01_failure_calibration.ipynb)).

### Temel sonuçlar (tekstil senaryosu, 30 eşleştirilmiş tekrar, 30 gün, 2 teknisyen)

| Metrik | FIFO | Kritiklik | Değişim | Farkın %95 GA'sı |
|---|---:|---:|---:|---:|
| Üretim (parti) | 3.747 | 3.797 | **+%1,33** | [+40, +60] parti |
| Duruş maliyeti (TRY) | 8,17 M | 7,98 M | **−%2,32** | [−264 bin, −115 bin] |
| Darboğazda teknisyen bekleme | 40 dk | 22 dk | **−%45** | [−22, −14] dk |
| Ortalama teknisyen bekleme (tüm arızalar) | 40 dk | 41 dk | +%4 | [−0, +4] dk (anlamsız) |

* Kritiklik kuralı tekrarların **%97'sinde** daha fazla üretti. Her tekrarda iki kural da aynı arıza
  zamanlarıyla çalışır (ortak rastgele sayılar). Yani fark yalnızca önceliklendirme kararından gelir.
* **Ödünleşim bilinçlidir.** Paralel eşleri istasyonu çalıştırmaya devam eden makineler bekletilir.
  Bu yüzden ortalama bekleme neredeyse değişmez (+%4, anlamsız), önemli olan yerdeki bekleme ise
  neredeyse yarıya iner.
* **Kural, ekip kıtken en çok kazandırır:** 1 teknisyenle +72 parti (+%2,5), 2 teknisyenle +50 parti,
  3 teknisyenle +5 parti, 4 teknisyenle fark yok denecek kadar az. 2 teknisyenli bir fabrikada akıllı önceliklendirme,
  3. teknisyeni işe almanın sağlayacağı üretim kazancının yaklaşık yarısını ek maliyet olmadan sağlar.

### Veri ve kalibrasyon

Arıza modelinin Weibull **şekil** parametresi Microsoft Azure Predictive Maintenance örnek verisinden
geliyor: 100 makine, 4 bileşen, bir yıllık arıza ve değişim kaydı.

- 2.897 bileşen ömrü; ömürlerin **%80'i sansürlü**, yani parçaların çoğu bozulmadan değiştiriliyor.
- Sansürlü maksimum olabilirlik uydurması: **β = 2,17** (%95 bootstrap GA 2,06–2,28), yani belirgin
  bir **aşınma** davranışı. Uyum Kaplan-Meier eğrileriyle kontrol edildi.
- Sansürü yok saymak ortalama ömrü **%38–60 eksik** tahmin ettirirdi.
- **Sağlamlık:** kritiklik kuralının kazancı β = 1 … 3 aralığında korunuyor (+37 ile +50 parti, hepsi
  anlamlı). Yani sonuç kalibrasyona bağlı değil.
- Veriden yalnızca dağılımın *şekli* aktarılıyor. MTBF, tamir süresi ve maliyetler tekstile özgü
  mühendislik tahminleri olarak kalıyor.

### Bakım stratejisi: arızayı beklemek mi, önceden bakım yapmak mı?

Planlı bakım makineyi tamir gibi yeniler, ama planlıdır. Teknisyenler planlı bakıma yalnızca bekleyen arıza
yokken gider; bakım sırasında makine durur. 30 eşleştirilmiş tekrar, kritiklik kuralı:

Toplam maliyet = duruş + teknisyen işçiliği + tamir parçası + planlı bakım parçası + sensör işletme gideri
(aylık; sensör yatırımı hariç, aşağıda ayrıca inceleniyor).

| Strateji | Üretim (parti) | Toplam maliyet (TRY/ay) | Arıza |
|---|---:|---:|---:|
| Reaktif (arıza sonrası tamir) | 3.797 | 12,82 M | 443 |
| Periyodik, her 0,9 × MTBF çalışmada (en iyi aralık) | 3.895 (**+%2,6**) | 11,30 M (**−%11,8**) | 285 |
| Periyodik, her 0,3 × MTBF (çok sık) | 3.747 (−%1,3) | 16,92 M (**+%31,9**) | 92 |
| Kestirimci, sensör hatası ±%20 | 4.031 (**+%6,2**) | 8,39 M (**−%34,6**) | 104 |
| Kestirimci, mükemmel sensör (üst sınır) | 4.129 (+%8,7) | 6,07 M (−%52,7) | 1 |

- **Aralık önemli:** çok sık bakım, hiç bakım yapmamaktan kötü. Maliyet eğrisi U şeklinde.
- **Sensör kalitesinin ölçülebilir bir değeri var:** tahmin hatası arttıkça kazanç düzgün biçimde azalıyor;
  ±%40 hatalı bir sensör bile en iyi periyodik bakımı geçiyor.
- **Önceliklendirme ve kestirim birbirinin yerine geçiyor:** kritiklik kuralı reaktif bakımda +50 parti,
  en iyi periyodikte +6, kestirimcide +2 katıyor (son ikisinin güven aralığı sıfırı içeriyor); ekibi
  sıkıştıracak kadar arıza kalmıyor.
- **Ana varsayım, planlı duruşun tamirden kısa olması** (burada tamirin %40'ı). Planlı bakım tamirin %70'i
  kadar sürerse periyodik bakım (0,8 × MTBF) reaktiften pahalıya gelir (13,02 M'ye karşı 12,82 M), kestirimci
  yine kazandırır (10,50 M); %100'de kestirimcinin avantajı çok küçülür (12,37 M). Bu varsayım panodan
  değiştirilebilir.

### Sensör yatırımı: kendini ne zaman öder, önce hangi istasyona?

Sensör, reaktif bakımla değil **sensörsüz en iyi alternatifle** (en iyi aralıklı periyodik bakım) kıyaslanıyor;
yoksa sensör, bir bakım takviminin de sağlayacağı tasarrufu kendine yazardı. Her koşunun maliyet kalemleri ayrı
saklandığı için pano, fiyat değişince simülasyonu yeniden koşmadan sonucu günceller.

Varsayılan fiyatlar: makine başına **1.000 USD** (yaklaşık iki kablosuz titreşim sensörü, ağ geçidi payı,
kurulum), makine başına **ayda 25 USD** (abonelik, yazılım, bağlantı), 1 USD = 51 TRY, planlı bakım parçası =
tamir parçasının %50'si. İstasyon tamir parçası maliyetleri [`configs/textile.yaml`](configs/textile.yaml)
içindeki mühendislik tahminleridir.

- **Tüm hat (26 makine, ±%20 sensör):** 1,33 M TRY yatırım, ayda 2,91 M TRY net tasarruf,
  **amorti ≈ 2 hafta**, ilk yıl 33,6 M TRY net kazanç.
- **Amorti kısa, çünkü bu senaryoda duruş pahalı.** Isı haritası, kararın ne zaman zorlaştığını gösteriyor:
  makine başına 20.000 USD'lik bir sistem ±%40 hatalı sensörle **2,3 yılda** amorti ediyor.
- **Üretime göre değil, amortiye göre sırala.** İlk sırada boya-terbiye var (pahalı duruş ve parça, 3 günde
  amorti). Darboğaz harman-hallaç ikinci sırada ama açık ara en çok üretimi o getiriyor (tek sensörle +84 parti).
  Ring iplik sonda: paralel eşleri arızayı zaten karşılayan altı makine.
- **Azalan getiri:** ilk iki istasyon, yatırımın %12'siyle tüm hattın tasarrufunun %36'sını sağlıyor. Her yeni
  istasyonun marjinal amortisi 3 günden 1,5 aya çıkıyor.

Varsayılan fiyatların kaynakları (Aralık 2026; hepsi panodan değiştirilebilir): yukarıdaki İngilizce bölümdeki
bağlantılar (Amazon Monitron, Phase IV, Advantech/RS, Tractian, ifm, NIST AMS 100-34). Çok alıntılanan "arıza, planlı
işin 3–5 katına mal olur" oranının izlenebilir bir birincil kaynağı bulunamadı; bu yüzden planlı bakım parça payı
(%50) ödünç bir oran değil, açıkça belirtilmiş bir tahmindir.

### Gerçekçi ekip: vardiya, uzmanlık, yürüme; çapraz eğitim mi, işe alım mı?

Temel sonuçlar ideal bir ekiple hesaplandı: 7/24 görevde, her işi yapan ve makineye anında ulaşan 2 kişi.
Gerçekte vardiyalar var, gece kadrosu az, mekanikçi elektrik arızasına bakamıyor ve teknisyen makineye
yürüyor ([`scripts/crew_study.py`](scripts/crew_study.py), 30 eşleştirilmiş tekrar, kritiklik kuralı,
reaktif bakım). Gerçekçi ekip: gündüz 06–14 ve akşam 14–22 vardiyalarında birer mekanikçi ve elektrikçi,
gece 22–06'da tek mekanikçi. Elektrik arızası payı istasyona göre %25–50; istasyonlar 0–420 m arasında.

| Ekip modeli, adım adım | Üretim (parti) | Fark |
|---|---:|---:|
| İdeal: 7/24 2 kişi, her işi yapar, yürüme yok | 3.797 | |
| + vardiya ve yürüme (vardiya başına yine 2 kişi) | 3.811 | +14 |
| + gece tek kişi | 3.743 | −68 |
| + mekanik/elektrik uzmanlığı (gerçekçi) | 3.531 | **−212** |

- **Vardiya ve yürüme tek başına kayıp yaratmıyor:** vardiya değişiminde çıkan teknisyen işini fazla mesaiyle
  bitirirken (ayda ~166 saat) gelen teknisyen yeni işe başlıyor; bu, yürüme süresini telafi ediyor.
- **Pahalı olan uzmanlık:** gece gelen elektrik arızası sabah elektrikçisini bekliyor. Elektrik arızaları
  ortalama 3,7 saat, mekanik arızalar 1,6 saat bekliyor.
- **Kimin eğitileceği açık değil, sırayı simülasyon seçiyor:** her adımda tüm adaylar deneniyor, maliyeti en
  çok düşüren eğitiliyor. Sıra: gece mekanikçisi, gündüz elektrikçisi, akşam elektrikçisi, akşam mekanikçisi,
  gündüz mekanikçisi. Gece mekanikçisi elektrik işine de bakınca bu kez mekanik işler birikiyor; bu yüzden
  elektrikçilere mekanik öğretmek, mekanikçilere elektrik öğretmekten değerli.

Aylık maliyete ekibin bordrosu dahil (boştaki teknisyen de ücret alır): saat başı 450 TRY tam maliyet,
fazla mesai %50 zamlı (İş Kanunu md. 41). Çapraz eğitim kişi başı bir kerelik 75.000 TRY ve %10 ücret farkı
olarak varsayıldı (tahmin; panodan değiştirilebilir).

| Seçenek | Üretim (parti) | Aylık maliyet (TRY) | Aylık tasarruf | Tek seferlik | İlk yıl net |
|---|---:|---:|---:|---:|---:|
| Mevcut ekip | 3.531 | 15,70 M | | | |
| 1 kişi eğit (gece mekanikçisi) | 3.648 | 15,04 M | 0,66 M | 75 bin | 7,8 M |
| 3 kişi eğit | 3.701 | 14,29 M | 1,41 M | 225 bin | 16,7 M |
| 5 kişinin hepsini eğit | 3.743 | 13,84 M | 1,86 M | 375 bin | **21,9 M** |
| Gece elektrikçi işe al (ayda +108 bin bordro) | 3.706 | 14,29 M | 1,41 M | | 16,9 M |

- **3 kişiyi eğitmek bir işe alıma denk; 4 ya da 5 kişiyi eğitmek işe alımı geçiyor.**
- **Gerçekçi ekipte önceliklendirme daha değerli:** kritiklik kuralının FIFO'ya göre kazancı +50'den
  **+100 partiye** çıkıyor (%95 GA +75 … +125, tekrarların %97'sinde daha iyi).

Panodaki anahtarla tüm sekmeler gerçekçi ekiple çalışabiliyor.

### Makine parkı: hangi makine önce yenilenmeli?

Gerçek bir fabrikada aynı istasyondaki makineler birbirinin aynısı değildir. Makine parkı açıkken her makinenin bir
modeli ve yaşı var ([`configs/textile.yaml`](configs/textile.yaml)). Model, istasyonun MTBF, MTTR, hız ve parça
maliyetini bir katsayıyla değiştirir; yaş bunları her yıl bileşik olarak kötüleştirir (MTBF %1,5, MTTR %1, parça
%1,5). Tekstil fabrikasında 3–25 yaşında makineler var; dört eski kancalı tezgâh dört hava jetli tezgâhın yanında
çalışıyor. Üretim 3.552 partiye düşüyor, teknisyen doluluğu %79'a çıkıyor.

[`scripts/fleet_study.py`](scripts/fleet_study.py) her makineyi sırayla yenisiyle değiştiriyor (aynı arıza
senaryolarıyla), amorti süresine göre sıralıyor ve bu sırayla birikimli olarak yeniliyor. Aylık fayda = maliyet
tasarrufu (duruş, işçilik, parça) + ek üretim × katkı payı (parti başı 3.000 TRY; darboğazın duruş maliyetiyle
tutarlı). Yeni makine fiyatları üreticiler tarafından yayımlanmıyor; senaryoda kaba tahminler var (ör. hava jetli
tezgâh ~90 bin USD, harman hattı ~450 bin USD) ve panoda fiyat çarpanı bulunuyor.

| Sıra | Makine | Fiyat (TRY) | Aylık fayda (TRY) | Amorti |
|---:|---|---:|---:|---:|
| 1–4 | dört kancalı tezgâh (15–24 yaş) | tanesi 4,6 M | tanesi 0,70–0,92 M | 5,0–6,6 ay |
| 5 | jet boya, 20 yaş | 15,3 M | 2,29 M | 6,7 ay |
| 6 | cer, 16 yaş | 3,1 M | 0,41 M | 7,5 ay |
| 7 | tarak, 21 yaş | 6,1 M | 0,79 M | 7,8 ay |
| 10 | harman hattı (darboğaz), 14 yaş | 23,0 M | 1,62 M | 14,2 ay |
| 18, 19, 21, 23 | eski ring makineleri (11–25 yaş) | tanesi 15,3 M | tanesi 0,17–0,27 M | 4,7–7,7 yıl |

- **26 makineden 8'i bir yıl içinde kendini ödüyor** (toplam 58 M TRY).
- **Önce ucuz ve sık arızalananlar.** Eski tezgâhlar ucuz ve sık bozuluyor; arızaları ekibi de meşgul ettiği için
  yenilenmeleri diğer makinelerin bekleme süresini de kısaltıyor.
- **Darboğaz en çok üretimi getiriyor ama en hızlı dönen değil.** Yeni harman hattı ayda 111 parti ekliyor, fiyatı
  yüzünden 14 ayda dönüyor.
- **En yaşlı olmalarına rağmen ring makineleri en kötü aday:** altı paralel makine bir arızayı karşılıyor.
- İlk 8'i birlikte yenilemek ayda 7,0 M TRY kazandırıyor: tek tek toplamdan (8,2 M) az, çünkü her birinin ekip
  üzerindeki rahatlatıcı etkisi örtüşüyor.

### İkinci senaryo: PET dolum hattı; aynı motor, farklı cevaplar

[`configs/beverage.yaml`](configs/beverage.yaml) saatte 24.000 şişelik bir su ve meşrubat hattı (bir birim = 1.200
şişelik palet): şişirme, dolum-kapak, paralel iki etiket makinesi, kontrol, paketleme, paletleme. Fabrikadan
bilerek farklı: makineler çoğunlukla tek, ara stoklar konveyör boyunda, V-eğrisi var (en yavaş makine dolum),
arızalar sık ve kısa, tek teknisyen. Motor kodunda senaryoya özgü hiçbir şey yok; yukarıdaki tüm analizler aynı
scriptlerle bu hat için de çalıştırıldı.

| 30 eşleştirilmiş tekrar, 30 gün | Tekstil fabrikası | Dolum hattı |
|---|---:|---:|
| Yapı | 8 istasyon, 26 makine, paralel eşler | 6 istasyon, 7 makine, çoğu tek |
| Hat verimi (reaktif, kritiklik kuralı) | %87,9 | %75,8 |
| Kritiklik kuralı – FIFO, üretim | **+%1,3** (GA +40 … +60 parti) | −%0,0 (GA −5 … +2, anlamsız) |
| Kestirimci bakım (±%20 sensör) – reaktif | üretim +%6,2, maliyet −%34,6 | üretim **+%13,0**, maliyet −%29,0 |
| Sensör amortisi, tüm hat | ~2 hafta | ~6 gün |
| Gerçekçi ekip – ideal ekip, üretim | −%7,0 | −%11,4 |
| En iyi ekip hamlesi | 3 kişi eğitmek ≈ 1 işe alım | yalnızca gece mekanikçisini eğitmek, uzmanlık ayrımının yol açtığı kaybın %95'ini geri getiriyor |
| İlk yenilenecek makine | eski kancalı tezgâhlar (5 ay) | eski paketleme makinesi (8,7 ay) |
| Birkaç makineyi birlikte yenilemek | tek tek toplamdan az | tek tek toplamdan **fazla** |

- **Önceliklendirme yalnızca makinelerin kritikliği farklıysa işe yarıyor.** Dolum hattında neredeyse her makine
  hattı dakikalar içinde durduruyor; her arıza eşit derecede acil. Tek teknisyenin doluluğu %34 olduğu için kuyruk
  da nadiren oluşuyor. Kritiklik kuralı orada FIFO'dan ne iyi ne kötü.
- **Tek makineli seri hatta önleyici bakım daha değerli:** önlenen her arıza, önlenen bir hat duruşu demek.
- **Yenilemeler fabrikada örtüşüyor, dolum hattında birbirini büyütüyor.** Fabrikada her yenilemenin faydasının bir
  kısmı ekibi rahatlatmaktan geliyor ve bu etkiler örtüşüyor. Seri hatta istasyonların kullanılabilirlikleri
  çarpılıyor; bir makineyi iyileştirmek, sıradakini iyileştirmenin değerini artırıyor.

### Kritiklik skoru

```
skor = duruş_maliyeti/saat × hat_etkisi × aciliyet / beklenen_tamir_saati
```

- **Hat etkisi**: istasyonun kalan kapasitesi hattın darboğaz kapasitesinin altına düşüyor mu?
  Paralel eşler kaybı karşılayabiliyorsa düşük, istasyon tamamen durduysa 1.
- **Aciliyet**: arızanın hatta yayılma riski. Sonraki ara stok boşalmak üzereyse ya da önceki ara stok
  dolmak üzereyse yükselir.
- Tamir süresine bölmek **WSPT** kuralıdır: teknisyen saati başına kurtarılan kaybı maksimize eder.

![Tek koşu detayı](docs/img/single_run.png)

### Çalıştırma

```bash
uv sync
uv run streamlit run app/streamlit_app.py
uv run python scripts/run_experiment.py configs/textile.yaml --reps 30
uv run python scripts/maintenance_study.py configs/textile.yaml --reps 30
uv run python scripts/crew_study.py configs/textile.yaml --reps 30
uv run python scripts/fleet_study.py configs/textile.yaml --reps 30
# aynı scriptler configs/beverage.yaml ile de çalışır; sonuçlar results/<senaryo>/ altına yazılır
uv run pytest
```

### Sınırlamalar ve yol haritası

- [x] Arıza süresi dağılımı açık bakım verisiyle kalibre edildi (Weibull şekli).
- [ ] MTBF, tamir süresi ve maliyetler hâlâ tahmin; bir tesisin kendi kayıtları aynı notebook ile
      bunların yerine konabilir.
- [x] Periyodik ve kestirimci bakım; bakım aralığı ve sensör kalitesi taramalarıyla.
- [x] Tamir ve planlı bakım parçası, sensör yatırımı ve işletme gideri; amorti, fiyat × kalite duyarlılığı,
      istasyon sıralaması.
- [ ] Tek seferlik proje giderleri (entegrasyon, eğitim, veri altyapısı) ve sensörün öğrenme süresi modellenmedi.
- [x] Gerçekçi ekip: vardiya, mekanik/elektrik uzmanlığı, yürüme süresi; çapraz eğitim ile işe alım karşılaştırması.
- [ ] Aynı uzmanlıktaki teknisyenler arasında hız farkı yok; vardiya devrinde yarım iş devredilmiyor.
- [x] Makine farklılığı (model ve yaş) ve yenileme sıralaması.
- [x] İkinci senaryo (PET dolum hattı), tüm analizler yeniden çalıştırıldı.
- [ ] Yenileme analizi eski makinenin satış değerini, finansmanı ve vergiyi hesaba katmıyor.
