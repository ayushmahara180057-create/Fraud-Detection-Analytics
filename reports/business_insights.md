# Business insights

Generated on 2026-12-28 from `reports/eda_summary.json` (Phase 3), `reports/model_results.json` (Phase 5) and `reports/risk_results.json` (Phase 6). Each answer gives its evidence, where the number comes from, and what it cannot show. Validation numbers were used to CHOOSE; test numbers only report what happened afterwards.

## 1. Which transaction patterns need extra monitoring?

Segments that were riskier than average on **training rows** (Phase 3, robust intervals):

- Amount > 0 and <= 1: lift 2.7x (robust 95% 1.6–4.1x), 57 frauds in 10,413 transactions, 0.2% of training fraud value.
- Amount > 500: lift 2.0x (robust 95% 1.1–3.4x), 13 frauds in 3,241 transactions, 41.0% of training fraud value.
- Night 00:00-05:59 (assumed clock): lift 2.6x (robust 95% 1.5–4.2x), 74 frauds in 14,366 transactions, 25.1% of training fraud value.

The model's High band concentrates far more. On validation (where the bands were set) it held 113 transactions with 45 of 57 labelled frauds (lift 396x); on test afterwards 108 transactions with 58 of 74 (lift 412x). So the model's alerts, not the amount segments alone, are the monitoring list; the segments explain WHERE fraud clusters.

**Watch-out:** the Low band (not alerted) is not safe - it held 8 labelled frauds on validation (largest 2,125.87) and 11 on test (largest 1,096.99). Large payments with low scores exist; a separate high-amount review rule would have to be evaluated on validation before use.

*Cannot show:* customer- or merchant-level patterns (no identifiers); night-time behaviour on the chronological test (no night rows).

## 2. How can false positives be reduced?

- On validation, Phase 5's stricter best-F1 cut-off would have raised 46 alerts instead of 113: 65 fewer false alarms for 2 fewer labelled frauds (1.53 labelled value). That comparison flatters the best-F1 cut-off, because it was FITTED on these same validation labels. It is also unstable: across resampled validation sets its recall moves by 6 frauds, against 1 for the budget cut-off. What happened on test afterwards (Phase 5's single test scoring - reported, not used to choose): 43 fewer false alarms, 3 fewer labelled frauds, and 1,235.75 less labelled fraud value alerted (16% of the test window's fraud value).
- Levers that usually cut false alarms most - customer history, device, merchant, allow-lists - are not in this data.
- Do not act on the Medium band without measuring the cost: it held 450 genuine payments for 4 labelled frauds on validation, and 357 for 5 on test afterwards.

## 3. What threshold is appropriate?

The operating point is set by **review capacity**: 2 alerts per 1,000 transactions (Phase 5, decided before any result). On validation, reviewing 95% of these alerts within 30 minutes needs about 30 reviews per hour with the chosen order (queue replay); with first come, first served 20 would do, because no alert is pushed back - but at 15 per hour it finished 13 fraud reviews within 30 minutes against 44 (section 4). On validation, raising the budget adds few frauds per step:

| Budget per 1,000 (validation) | Frauds alerted | Extra frauds vs previous | Extra labelled fraud value per extra alert IF HELD (upper bound) |
|---|---|---|---|
| 1 | 43 | - | n/a |
| 2 | 45 | 2 | 0.03 |
| 5 | 48 | 3 | 4.41 |
| 10 | 49 | 1 | 1.69 |
| 20 | 50 | 1 | 1.27 |

The value column assumes an alerted payment can be HELD; with a review after the payment (section 6 of the risk report) the extra alerts reach far less. Raise the budget only if one review costs less than that value, and only for steps resting on more than 3 extra frauds. No validation step does (3 extra frauds at most), so the data gives no reason to move away from the capacity-based budget. Note: this rule was fixed after Phase 5's validation table was visible, and the 5 per 1,000 step sits exactly on it. What happened on test after the choice: at 2 per 1,000, 58 of 74 labelled frauds were alerted with 50 genuine payments alerted.

## 4. How should suspicious transactions be prioritised?

- When alerts arrive faster than the team can review them, use **highest risk score first**. Chosen on validation (15 reviews per hour): 44 fraud reviews finished within 30 minutes vs 13 for first-come-first-served; on test afterwards (with the validation backlog carried over): 54 vs 0. The cost: the longest wait on test was 457 minutes, against 139 for first-come-first-served.
- Speed matters as well as order: on test, if a review ends right after the first alert of an attack, 54% of the labelled fraud value arrives later and could be stopped - if the bank can link those attempts to the same attacker; at 15 minutes 9%, at 60 minutes 0%. 79% of the fall between 5 and 15 minutes is one burst, so the exact numbers describe one attack's timing.
- Real-time holds reach more (69% of test fraud value was in alerted payments) but hold 50 genuine payments too.

## 5. How should monitoring performance be measured?

- **Daily, no labels needed:** alerts against the budget, per hour AND over the whole day (a sustained shift can hide inside wide hourly limits), the backlog and time to review, and score/input drift against a same-clock reference.
  On the test window the High band raised 108 alerts against 113 expected (inside the 99% range 87–142); 0 of 8 single hours left their own range.
- **Once labels arrive:** recall by count AND by value (they differ: a few large frauds carry most value), false alarms per alerted fraud, minutes from an attack's first fraud to its first alert, and attempts before the first alert.
- **Never** accuracy alone: on the test window a system that never alerts is 99.87% accurate and catches no fraud.

## What these insights cannot claim

- No money 'saved': values are labelled, gross and in an unstated currency; recoveries are unknown.
- No result for nights, other days or the whole file: the model-based test covers only elapsed hours 40.3–48.0 (assumed clock 16:20–23:59), no night rows.
