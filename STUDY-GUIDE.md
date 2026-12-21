# Study guide: Warehouse Slotting Optimiser

## Shortest memorisable summary

Slotting decides where each product sits. ABC puts fast lines near
the depot and cuts travel 26.2% against random. Simulated annealing
also groups products ordered together, cutting a further 9.2% to
99.9 metres per order on held-out orders. Heavy items stay on the
ground. The price is congestion: 17.9% of picks in the busiest
aisle. Learn these five numbers: 148.9, 109.9, 99.9, 9.2%, 17.9%.

Repeat pattern: random 148.9, ABC 109.9, optimised 99.9.
Random 148.9, ABC 109.9, optimised 99.9.

## Concepts in plain words, step by step

1. A slot is one storage position. A SKU is one product line. An
   assignment pairs every SKU with one slot.
2. Velocity means how often a SKU is picked. Fast lines belong near
   the depot because the picker passes them most.
3. Affinity means two SKUs are often in the same basket. They belong
   near each other even if one is slow.
4. ABC slotting sorts by velocity only. It is simple and strong,
   but blind to affinity.
5. The full problem is a quadratic assignment problem. Quadratic
   because cost involves pairs of SKUs, not single SKUs. It is
   NP-hard, so we search for a good answer instead of proving the
   best one.
6. Simulated annealing is the search. Propose a random swap. Keep
   it if it helps. Sometimes keep it if it hurts, with probability
   exp(-delta / temperature). Hot means explore, cold means settle.
7. A proxy objective is a fast stand-in for true travel. We optimise
   the proxy, then judge on true simulated travel.
8. Held-out orders are orders the optimiser never saw. They stop us
   fooling ourselves by overfitting the training baskets.

## Maths by hand first

Travel for one order, return routing. Picker starts at the depot on
the front cross-aisle. Two picks: aisle 0 bay 0, and aisle 11 bay 9.
Aisle positions run from x = -16.5 m to x = +16.5 m. Bay depths run
from y = 2 m to y = 15.5 m.

- Horizontal: cover from -16.5 to +16.5 and return to the depot.
  That is 2 x 16.5 = 33 m.
- Vertical: aisle 0 up and back is 2 x 2 = 4 m. Aisle 11 up and
  back is 2 x 15.5 = 31 m. Total 35 m.
- Order travel = 33 + 35 = 68 m. This exact case is a unit test.

Proxy objective for one assignment:

    proxy = sum over SKUs of (pick probability x slot distance)
          + weight x sum over pairs of (co-pick rate x slot gap) / 2

The division by 2 stops double counting, because pair (A, B) and
pair (B, A) are the same pair.

Annealing acceptance by hand. Suppose a swap worsens the proxy by
delta = 0.01 and temperature is 0.05. Accept probability is
exp(-0.01 / 0.05) = exp(-0.2) = 0.82. Early on we accept most
small worsenings. Late, temperature 0.002 gives exp(-5) = 0.007.
Almost nothing bad is accepted. That is cooling.

Saving by hand. ABC 109.9 m minus optimised 99.9 m is 10.1 m per
order (using unrounded values, 10.07 m). At 0.8 m per second that
is about 12.6 seconds per order. Times 800 orders times 250 days
is about 699 hours. Times £14 is about £9,790 per year.

## Shortest-form syntax worth memorising

```python
rng = np.random.default_rng(42)          # reproducible randomness
assignment[sku] = slot                    # the whole decision, one array
delta <= 0 or rng.random() < np.exp(-delta / temp)   # annealing rule
affinity[np.ix_(idx, idx)] += 1           # count co-picks in an order
slots.groupby("aisle")["y_m"].max()       # furthest pick per aisle
```

## Why the delta trick matters

Recomputing the full proxy after every swap costs O(n squared),
about 57,600 pair terms for 240 SKUs. A swap only changes two rows
of the pair matrix, so the change can be computed in O(n). That is
what makes 150,000 proposals take seconds instead of hours. One
subtlety: the swapped pair itself does not change distance, and the
row maths must add that term back. A test compares the incremental
result against a full recomputation to prove the delta is exact.

## Interview questions with model answers

Q1. Why not just use ABC slotting?
A. ABC is the right baseline and already cuts travel 26.2% against
random here. But it ignores affinity, so baskets that span families
force extra aisle trips. Annealing on velocity plus affinity cut a
further 9.2% on held-out orders. I would still start any real
project from ABC and only keep the optimised layout if it beats ABC
out of sample, which is exactly the test used here.

Q2. How do you know you did not overfit?
A. The affinity matrix and the affinity weight came from 3,000
training orders. The reported travel uses 3,000 separate test
orders, touched once. The weight sweep was also judged on training
travel only.

Q3. What is the biggest weakness of the model?
A. Congestion. Optimising travel concentrates picks, 17.9% in the
busiest aisle, which can slow pickers at peak. The next step is a
congestion penalty per aisle in the objective, then re-checking
whether the travel saving survives.

Q4. Why simulated annealing and not a solver?
A. Slotting is a quadratic assignment problem, NP-hard at this size.
Exact methods do not scale to 240 SKUs. Annealing with an O(n)
delta runs 150,000 proposals in seconds and respects constraints
like heavy items on the ground level by construction.

Q5. How would you use real data?
A. Replace the synthetic generator with order history: pick
frequency per SKU, co-pick rates from real baskets, slot coordinates
from the warehouse plan, and weight and cube from the product
master. Then validate on the most recent month of orders before
moving any physical stock, and re-slot in waves so operations are
not disrupted.

Q6. What does the affinity weight do?
A. It trades velocity against grouping. At 0.01 training travel was
105.5 m, at 0.025 it was 100.5 m, at 0.03 it rose to 103.8 m. Too
much affinity drags fast lines away from the depot.

## Practise checklist

- [ ] Recompute the 68 m travel example by hand, then find it in
      `tests/test_slotting.py`.
- [ ] Run `python main.py` and check `outputs/summary.json` matches
      the README table.
- [ ] Change the seed in `src/data.py` and see whether the 9.2%
      gain survives.
- [ ] Set the affinity weight to 0 and explain why the result is
      close to ABC but not identical.
- [ ] Explain the delta correction for the swapped pair in your own
      words.
- [ ] Open the demo, move each slider, and recompute one saving by
      hand.
- [ ] Say the five key numbers from memory: 148.9, 109.9, 99.9,
      9.2%, 17.9%.
