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

| Strategy | Output (lots) | Total cost (TRY) | Failures |
|---|---:|---:|---:|
| Reactive (repair after failure) | 3,797 | 8.40 M | 443 |
| Preventive, every 0.8 × MTBF of operation (best interval) | 3,896 (**+2.6%**) | 6.89 M (**−17.9%**) | 255 |
| Preventive, every 0.3 × MTBF (too often) | 3,747 (−1.3%) | 9.59 M (**+14.2%**) | 92 |
| Predictive, sensor error ±20% of life | 4,038 (**+6.4%**) | 4.75 M (**−43.5%**) | 49 |
| Predictive, perfect sensor (upper bound) | 4,129 (+8.7%) | 3.34 M (−60.2%) | 1 |

![Maintenance strategy](docs/img/maintenance.png)

What the study shows:
- **The interval matters.** Maintaining too often is worse than not maintaining at all: machines stop
  needlessly and the crew climbs to 87% utilization. The cost curve over the interval is U-shaped.
- **Sensor quality has a measurable value.** Output and cost degrade smoothly as the remaining-life
  estimate gets noisier; even a ±40% sensor still beats the best fixed interval.
- **Prioritization and prediction are substitutes.** The criticality rule adds +50 lots under reactive
  maintenance, +12 under preventive, and nothing measurable under predictive (+0.5, CI includes 0),
  because there are too few failures left to compete for technicians.
- **The key assumption is that a planned stop is shorter than a repair** (here 40% of the repair time;
  parts and plan are ready). With PM at 70% of the repair time, the fixed interval loses to reactive
  (8.67 M vs 8.40 M) while predictive still wins (7.03 M). At 100% both lose. The dashboard lets you
  change this assumption.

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
uv run python scripts/maintenance_study.py configs/textile.yaml --reps 30 # maintenance strategy study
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
src/factorysim/   simulation engine (config, model, policies, KPIs, experiments, calibration)
notebooks/        calibration analysis (renders on GitHub)
app/              Streamlit dashboard and Plotly charts
configs/          factory scenarios (YAML)
scripts/          experiment runners, data download
results/          precomputed maintenance study read by the dashboard
tests/            pytest suite
```

### Limitations and roadmap

- [x] Failure-time distribution calibrated on public maintenance data (Weibull shape).
- [ ] MTBF levels, repair times and costs are still engineering estimates; a plant's own logs would
      replace them through the same notebook.
- [x] Preventive (time-based) and predictive (sensor-based) maintenance, with interval and sensor-quality sweeps.
- [ ] Planned-maintenance parts cost and sensor investment cost are not modelled yet.
- [ ] No travel time or skill differences between technicians.
- [ ] Second scenario (e.g. automotive assembly) to show the engine is sector-agnostic.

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

| Strateji | Üretim (parti) | Toplam maliyet (TRY) | Arıza |
|---|---:|---:|---:|
| Reaktif (arıza sonrası tamir) | 3.797 | 8,40 M | 443 |
| Periyodik, her 0,8 × MTBF çalışmada (en iyi aralık) | 3.896 (**+%2,6**) | 6,89 M (**−%17,9**) | 255 |
| Periyodik, her 0,3 × MTBF (çok sık) | 3.747 (−%1,3) | 9,59 M (**+%14,2**) | 92 |
| Kestirimci, sensör hatası ±%20 | 4.038 (**+%6,4**) | 4,75 M (**−%43,5**) | 49 |
| Kestirimci, mükemmel sensör (üst sınır) | 4.129 (+%8,7) | 3,34 M (−%60,2) | 1 |

- **Aralık önemli:** çok sık bakım, hiç bakım yapmamaktan kötü. Maliyet eğrisi U şeklinde.
- **Sensör kalitesinin ölçülebilir bir değeri var:** tahmin hatası arttıkça kazanç düzgün biçimde azalıyor;
  ±%40 hatalı bir sensör bile en iyi periyodik bakımı geçiyor.
- **Önceliklendirme ve kestirim birbirinin yerine geçiyor:** kritiklik kuralı reaktif bakımda +50 parti,
  periyodikte +12, kestirimcide ölçülebilir bir şey katmıyor; ekibi sıkıştıracak kadar arıza kalmıyor.
- **Ana varsayım, planlı duruşun tamirden kısa olması** (burada tamirin %40'ı). Planlı bakım tamirin %70'i
  kadar sürerse periyodik bakım reaktiften pahalıya gelir (8,67 M'ye karşı 8,40 M), kestirimci yine kazandırır
  (7,03 M). %100'de ikisi de kaybeder. Bu varsayım panodan değiştirilebilir.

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
uv run pytest
```

### Sınırlamalar ve yol haritası

- [x] Arıza süresi dağılımı açık bakım verisiyle kalibre edildi (Weibull şekli).
- [ ] MTBF, tamir süresi ve maliyetler hâlâ tahmin; bir tesisin kendi kayıtları aynı notebook ile
      bunların yerine konabilir.
- [x] Periyodik ve kestirimci bakım; bakım aralığı ve sensör kalitesi taramalarıyla.
- [ ] Planlı bakım parça maliyeti ve sensör yatırım maliyeti henüz modellenmedi.
- [ ] Teknisyenler arasında yol süresi ve yetkinlik farkı yok.
- [ ] Motorun sektörden bağımsız olduğunu göstermek için ikinci bir senaryo (ör. otomotiv montaj).
