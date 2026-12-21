# Warehouse Slotting Optimiser

Where should each product sit so pickers walk less? This project
assigns 240 SKUs to 240 warehouse slots with simulated annealing,
balancing pick velocity against product affinity (products ordered
together should sit together), under a ground-level constraint for
heavy items. Policies are judged on simulated picker travel over
3,000 held-out orders.

Built by Samiur Rahman, Doctoral Researcher at the University of
Gloucestershire, whose research covers supply chain management,
machine learning, explainable AI, hydrogen freight and Net Zero.

## Demo

The interactive Streamlit app shows the layout heatmap for each
policy, the held-out travel results, aisle congestion and the
annealing convergence. Sidebar sliders recompute the yearly saving
live from your orders per day, picker speed and labour cost.

![Demo layout: KPI cards and optimised layout heatmap](assets/demo-layout.png)

![Demo results: travel by policy and aisle congestion](assets/demo-results.png)

![Demo method: annealing convergence and affinity weight sweep](assets/demo-method.png)

Moving the orders-per-day slider updates the estimated yearly
saving and picker hours live:

![Animated demo: orders-per-day slider updates the saving](assets/demo-savings.gif)

### How to run the demo

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py               # regenerates outputs and figures
streamlit run streamlit_app.py
```

Then open the local URL Streamlit prints (usually
http://localhost:8501). The app is also deploy-ready for Streamlit
Community Cloud: `streamlit_app.py` sits at the repository root,
`requirements.txt` carries compatible version ranges, and
`.streamlit/config.toml` carries the theme. The app loads the
verified assignments from `outputs/`, so it opens instantly.
`main.py` takes under a minute because it anneals four candidate
affinity weights.

## Problem and business relevance

Picker travel is usually the largest cost inside a manual warehouse.
The standard answer is ABC velocity slotting: fastest-moving lines
nearest the depot. That ignores affinity. If tea, sugar and biscuits
are ordered together, scattering them by individual velocity forces
the picker into three aisles for one basket. Slotting is therefore a
quadratic assignment problem: the cost of a slot depends on what
sits in every other slot. Exact solvers do not scale, so this
project uses simulated annealing with an exact incremental delta,
which makes each of the 150,000 swap proposals cheap.

## Data

Synthetic data by design, generated in `src/data.py` with seed 42.
No real warehouse or order is represented. The assumptions are
stated so the method, not the specific numbers, is what transfers.

- Warehouse: 12 aisles, 10 bays per aisle, 2 levels, 240 slots.
  Depot at the centre of the front cross-aisle. Aisles are 3 metres
  apart, bays are 1.5 metres deep.
- 240 SKUs in 12 product families, 20 per family. Popularity follows
  a Zipf-like curve within each family, so a few lines dominate
  picks. 14 SKUs weigh over 12 kg and are constrained to
  ground-level slots.
- Orders: 3,000 training and 3,000 held-out test orders, mean 8.0
  lines per test order. Each basket draws 1 to 3 anchor families
  and takes 80% of its lines from them, which creates the affinity
  structure a real order history would show.

## Approach

1. Travel model (return routing). The picker walks the front
   cross-aisle to each aisle the order touches, goes up to the
   furthest pick and returns to the front. Distance is the
   horizontal span covered plus twice the furthest pick depth in
   each visited aisle.
2. Proxy objective. Annealing minimises pick frequency times slot
   distance from the depot, plus a weighted affinity term: co-pick
   rate from the training orders times Manhattan distance between
   slots. The proxy is fast to update; true travel is used for
   judging.
3. Simulated annealing from the ABC layout. Random SKU swaps,
   accepted if they improve the proxy or with probability
   exp(-delta / temperature) if they worsen it. Temperature cools
   geometrically from 0.05 to 0.002 over 150,000 proposals. Swaps
   that would lift a heavy SKU off the ground level are never
   proposed. The delta is computed from the two swapped rows only,
   so each iteration is O(n), and a test checks the incremental
   delta against a full objective recomputation.
4. Honest model selection. Four affinity weights (0.01, 0.02,
   0.025, 0.03) were annealed and compared by simulated travel on
   the training orders only. Weight 0.025 won. The test orders were
   used once, for the results below.

## Findings (held-out test orders)

| Policy | Mean travel | Median | 90th percentile | Busiest aisle share |
| --- | ---: | ---: | ---: | ---: |
| Random | 148.9 m | 148 m | 202 m | 11.0% |
| ABC velocity | 109.9 m | 108 m | 154 m | 17.3% |
| Optimised (annealing) | 99.9 m | 97 m | 144 m | 17.9% |

- ABC velocity slotting alone cuts mean travel by 26.2% against a
  random layout. Velocity is the first-order effect.
- Adding affinity through annealing cuts a further 9.2% against
  ABC, and 32.9% against random. That is 10.1 metres saved per
  order at the same service level.
- At the demo defaults (800 orders a day, 250 days, picker speed
  0.8 metres per second, labour £14 per hour) the saving against
  ABC is about 699 picker hours and £9,790 per year. These are
  arithmetic from the travel saving, not measured savings.
- The honest trade-off is congestion. The optimised layout puts
  17.9% of picks in its busiest aisle against 17.3% for ABC and
  11.0% for random. Travel falls because picks concentrate, which
  is exactly what can slow pickers down at peak. A congestion
  penalty is the natural next term in the objective.
- The affinity weight matters and is not monotone: training travel
  was 105.5 m at weight 0.01, 104.7 m at 0.02, 100.5 m at 0.025 and
  103.8 m at 0.03. Too little affinity wastes the co-pick signal;
  too much drags fast lines away from the depot.

![Travel comparison](figures/01_travel_comparison.png)

![Optimised layout heatmap](figures/04_layout_optimised.png)

![Annealing convergence](figures/05_convergence.png)

## Repository structure

```text
main.py               end-to-end pipeline, writes outputs and figures
streamlit_app.py      interactive demo
src/data.py           synthetic warehouse, SKU and order generation
src/slotting.py       policies, proxy objective, annealing, travel
src/charts.py         matplotlib figures
tests/test_slotting.py  hand-checked travel, delta and feasibility tests
outputs/              summary.json, assignments, convergence, aisle shares
figures/              README charts as PNGs
assets/               demo screenshots and GIF from the real app
STUDY-GUIDE.md        plain-words study notes and interview questions
```

## Limitations

- Synthetic orders with assumed affinity. Real order histories have
  seasonality, promotions and replenishment effects that would move
  the optimal layout over time.
- Return routing is one picking strategy. S-shape or largest-gap
  routing, batch picking and zone picking would change the travel
  numbers, though not the method.
- One SKU per slot, no cube or replenishment modelling, and no
  congestion cost in the objective yet, as noted above.
- Annealing gives a good layout, not a proven optimum. Longer runs
  and restarts would squeeze out a little more.
- The yearly saving assumes saved travel converts fully into saved
  labour hours, which holds only if picking is the bottleneck.

## Licence

MIT. See `LICENSE`.
