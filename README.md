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
scripts/          experiment runner, data download
tests/            pytest suite
```

### Limitations and roadmap

- [x] Failure-time distribution calibrated on public maintenance data (Weibull shape).
- [ ] MTBF levels, repair times and costs are still engineering estimates; a plant's own logs would
      replace them through the same notebook.
- [ ] Only corrective maintenance today. **Next:** preventive (time-based) and predictive
      (condition-based) maintenance, and a comparison of the strategies.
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
- [ ] Şu an yalnızca arıza sonrası tamir modelleniyor. **Sıradaki adım:** önleyici ve kestirimci bakım,
      strateji karşılaştırması.
- [ ] Teknisyenler arasında yol süresi ve yetkinlik farkı yok.
- [ ] Motorun sektörden bağımsız olduğunu göstermek için ikinci bir senaryo (ör. otomotiv montaj).
