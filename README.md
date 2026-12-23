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
sector-agnostic: a new factory is just another YAML file.

### Key results (textile scenario, 30 paired replications, 30 days, 2 technicians)

| Metric | FIFO | Criticality | Change | 95% CI of difference |
|---|---:|---:|---:|---:|
| Output (lots) | 3,746 | 3,790 | **+1.17%** | [+30, +57] lots |
| Downtime cost (TRY) | 8.12 M | 8.00 M | **−1.48%** | [−189k, −51k] |
| Technician wait at the bottleneck | 35 min | 19 min | **−48%** | [−22, −13] min |
| Average technician wait (all failures) | 38 min | 40 min | +7% | [+1, +5] min |

* The criticality rule produced more output in **87%** of replications. Every replication uses the
  same failure times for both rules (common random numbers), so the difference comes only from
  the dispatching decision.
* **The trade-off is deliberate.** Average waiting time goes *up*, because machines whose
  parallel twins keep the station running are made to wait. Waiting where it matters drops by half.
* **The rule pays off most when the crew is scarce:**

| Technicians | Extra output vs FIFO |
|---:|---:|
| 1 | +67 lots (+2.4%) |
| 2 | +44 lots (+1.2%) |
| 3 | +5 lots |
| 4 | 0 |

  With 2 technicians, smarter prioritization recovers about half of the output gain you would get
  from hiring a third technician, at no extra cost.

![What-if: number of technicians](docs/img/whatif.png)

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
src/factorysim/   simulation engine (config, model, policies, KPIs, experiments)
app/              Streamlit dashboard and Plotly charts
configs/          factory scenarios (YAML)
scripts/          command-line experiment runner
tests/            pytest suite
```

### Limitations and roadmap

- [ ] Scenario parameters are engineering estimates, not measured plant data. **Next:** calibrate
      failure and repair behaviour against a public predictive-maintenance dataset.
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
bir fabrika eklemek için bir YAML dosyası yazmak yeterlidir.

### Temel sonuçlar (tekstil senaryosu, 30 eşleştirilmiş tekrar, 30 gün, 2 teknisyen)

| Metrik | FIFO | Kritiklik | Değişim | Farkın %95 GA'sı |
|---|---:|---:|---:|---:|
| Üretim (parti) | 3.746 | 3.790 | **+%1,17** | [+30, +57] parti |
| Duruş maliyeti (TRY) | 8,12 M | 8,00 M | **−%1,48** | [−189 bin, −51 bin] |
| Darboğazda teknisyen bekleme | 35 dk | 19 dk | **−%48** | [−22, −13] dk |
| Ortalama teknisyen bekleme (tüm arızalar) | 38 dk | 40 dk | +%7 | [+1, +5] dk |

* Kritiklik kuralı tekrarların **%87'sinde** daha fazla üretti. Her tekrarda iki kural da aynı arıza
  zamanlarıyla çalışır (ortak rastgele sayılar). Yani fark yalnızca önceliklendirme kararından gelir.
* **Ödünleşim bilinçlidir.** Ortalama bekleme süresi *artar*, çünkü paralel eşleri istasyonu
  çalıştırmaya devam eden makineler bekletilir. Önemli olan yerdeki bekleme ise yarıya iner.
* **Kural, ekip kıtken en çok kazandırır:** 1 teknisyenle +67 parti (+%2,4), 2 teknisyenle +44 parti,
  3 teknisyenle +5 parti, 4 teknisyenle fark yok. 2 teknisyenli bir fabrikada akıllı önceliklendirme,
  3. teknisyeni işe almanın sağlayacağı üretim kazancının yaklaşık yarısını ek maliyet olmadan sağlar.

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

- [ ] Senaryo parametreleri mühendislik tahminidir. **Sıradaki adım:** açık bir kestirimci bakım veri
      setiyle kalibrasyon.
- [ ] Şu an yalnızca arıza sonrası tamir modelleniyor. **Sıradaki adım:** önleyici ve kestirimci bakım,
      strateji karşılaştırması.
- [ ] Teknisyenler arasında yol süresi ve yetkinlik farkı yok.
- [ ] Motorun sektörden bağımsız olduğunu göstermek için ikinci bir senaryo (ör. otomotiv montaj).
