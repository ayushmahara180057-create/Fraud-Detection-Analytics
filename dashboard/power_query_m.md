# Power Query (M) - one query per CSV (Phase 7)

Create the text parameter `ExportFolder` first (guide step 2). For each block: **Home > New source > Blank query**, open **Advanced editor**, replace everything with the block, click Done, then rename the query to the name in the heading (exactly - the DAX uses these names; names are case-sensitive). The types are set explicitly with the en-US culture, so Power BI never guesses a type from the first 200 rows and your Windows number format does not matter.

## fact_transactions

Expected rows after loading: **284,807**

```m
let
    Source = Csv.Document(File.Contents(ExportFolder & "fact_transactions.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"transaction_id", Int64.Type},
        {"time_seconds", Int64.Type},
        {"elapsed_hour", Int64.Type},
        {"amount", type number},
        {"amount_band_id", Int64.Type},
        {"actual_fraud", Int64.Type},
        {"actual_class", type text},
        {"fraud_burst_id", Int64.Type},
        {"is_exact_duplicate", Int64.Type},
        {"copy_status", type text},
        {"time_split_part", type text},
        {"risk_band", type text},
        {"risk_score", type number},
        {"risk_rank_in_part", Int64.Type}
    }, "en-US")
in
    Typed
```

## dim_hour

Expected rows after loading: **48**

```m
let
    Source = Csv.Document(File.Contents(ExportFolder & "dim_hour.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"elapsed_hour", Int64.Type},
        {"day_number", Int64.Type},
        {"day_label", type text},
        {"hour_of_day_assumed", Int64.Type},
        {"clock_label_assumed", type text},
        {"day_hour_label", type text},
        {"is_assumed_night", Int64.Type}
    }, "en-US")
in
    Typed
```

## dim_amount_band

Expected rows after loading: **8**

```m
let
    Source = Csv.Document(File.Contents(ExportFolder & "dim_amount_band.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"amount_band_id", Int64.Type},
        {"amount_band", type text},
        {"sort_order", Int64.Type},
        {"lower_exclusive", type number},
        {"upper_inclusive", type number}
    }, "en-US")
in
    Typed
```

## dim_risk_band

Expected rows after loading: **4**

```m
let
    Source = Csv.Document(File.Contents(ExportFolder & "dim_risk_band.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"risk_band", type text},
        {"sort_order", Int64.Type},
        {"is_scored", Int64.Type},
        {"band_budget_per_1000", type number},
        {"cumulative_budget_per_1000", type number},
        {"score_lower_bound_validation", type number},
        {"action", type text},
        {"meaning", type text},
        {"colour_hex", type text}
    }, "en-US")
in
    Typed
```

## dim_part

Expected rows after loading: **4**

```m
let
    Source = Csv.Document(File.Contents(ExportFolder & "dim_part.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"time_split_part", type text},
        {"sort_order", Int64.Type},
        {"is_scored", Int64.Type},
        {"role", type text},
        {"first_elapsed_hour", type number},
        {"last_elapsed_hour", type number}
    }, "en-US")
in
    Typed
```

## dim_operating_point

Expected rows after loading: **6**

```m
let
    Source = Csv.Document(File.Contents(ExportFolder & "dim_operating_point.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"op_code", type text},
        {"operating_point", type text},
        {"sort_order", Int64.Type},
        {"alert_budget_per_1000", type number}
    }, "en-US")
in
    Typed
```

## band_mix_metric

Expected rows after loading: **3**

```m
let
    Source = Csv.Document(File.Contents(ExportFolder & "band_mix_metric.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"metric_code", type text},
        {"metric", type text},
        {"sort_order", Int64.Type}
    }, "en-US")
in
    Typed
```

## model_metrics

Expected rows after loading: **184**

```m
let
    Source = Csv.Document(File.Contents(ExportFolder & "model_metrics.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"model_code", type text},
        {"model_label", type text},
        {"family", type text},
        {"eval_code", type text},
        {"evaluation_set", type text},
        {"eval_sort", Int64.Type},
        {"op_code", type text},
        {"metric_code", type text},
        {"metric", type text},
        {"metric_sort", Int64.Type},
        {"value", type number},
        {"ci_low_95", type number},
        {"ci_high_95", type number},
        {"model_sort", Int64.Type}
    }, "en-US")
in
    Typed
```

## model_comparison_validation

Expected rows after loading: **18**

```m
let
    Source = Csv.Document(File.Contents(ExportFolder & "model_comparison_validation.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"model_code", type text},
        {"model_label", type text},
        {"is_chosen", Int64.Type},
        {"is_baseline", Int64.Type},
        {"family", type text},
        {"role", type text},
        {"imbalance", type text},
        {"pr_auc", type number},
        {"pr_auc_low", type number},
        {"pr_auc_high", type number},
        {"roc_auc", type number},
        {"roc_auc_low", type number},
        {"roc_auc_high", type number},
        {"recall", type number},
        {"recall_low", type number},
        {"recall_high", type number},
        {"precision", type number},
        {"f1", type number},
        {"rank_sort", Int64.Type}
    }, "en-US")
in
    Typed
```

## confusion_matrix_test

Expected rows after loading: **16**

```m
let
    Source = Csv.Document(File.Contents(ExportFolder & "confusion_matrix_test.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"op_code", type text},
        {"actual", type text},
        {"actual_sort", Int64.Type},
        {"predicted", type text},
        {"predicted_sort", Int64.Type},
        {"cell", type text},
        {"count", Int64.Type}
    }, "en-US")
in
    Typed
```

## curve_points

Expected rows after loading: **733**

```m
let
    Source = Csv.Document(File.Contents(ExportFolder & "curve_points.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"model_code", type text},
        {"eval_code", type text},
        {"evaluation_set", type text},
        {"eval_sort", Int64.Type},
        {"curve_code", type text},
        {"curve", type text},
        {"point_order", Int64.Type},
        {"x", type number},
        {"y", type number}
    }, "en-US")
in
    Typed
```

## risk_exposure

Expected rows after loading: **60**

```m
let
    Source = Csv.Document(File.Contents(ExportFolder & "risk_exposure.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"part", type text},
        {"budget_per_1000", type number},
        {"is_high_band_budget", Int64.Type},
        {"alerts", Int64.Type},
        {"genuine_payments_alerted", Int64.Type},
        {"part_labelled_fraud_value", type number},
        {"action_code", type text},
        {"action", type text},
        {"action_sort", Int64.Type},
        {"review_minutes", Int64.Type},
        {"labelled_fraud_value", type number},
        {"share", type number},
        {"share_without_largest_fraud", type number},
        {"share_one_burst_left_out_low", type number},
        {"share_one_burst_left_out_high", type number},
        {"frauds", Int64.Type},
        {"assumption", type text}
    }, "en-US")
in
    Typed
```

## risk_queue_replay

Expected rows after loading: **24**

```m
let
    Source = Csv.Document(File.Contents(ExportFolder & "risk_queue_replay.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"part", type text},
        {"capacity_per_hour", Int64.Type},
        {"policy_code", type text},
        {"policy", type text},
        {"policy_sort", Int64.Type},
        {"is_chosen_policy", Int64.Type},
        {"is_primary_capacity", Int64.Type},
        {"frauds_reviewed_within_30_min", Int64.Type},
        {"frauds_reviewed_within_60_min", Int64.Type},
        {"bursts_reached_within_30_min", Int64.Type},
        {"median_minutes_to_review_end", type number},
        {"p95_minutes_to_review_end", type number},
        {"longest_wait_minutes", type number},
        {"largest_backlog", Int64.Type},
        {"carried_over_at_window_start", Int64.Type}
    }, "en-US")
in
    Typed
```

## alert_rate_control

Expected rows after loading: **32**

```m
let
    Source = Csv.Document(File.Contents(ExportFolder & "alert_rate_control.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"part", type text},
        {"risk_band", type text},
        {"elapsed_hour", Int64.Type},
        {"transactions", Int64.Type},
        {"alerts", Int64.Type},
        {"expected_from_budget", type number},
        {"control_low_99", Int64.Type},
        {"control_high_99", Int64.Type},
        {"outside_range", Int64.Type}
    }, "en-US")
in
    Typed
```

## alert_queue_test

Expected rows after loading: **108**

```m
let
    Source = Csv.Document(File.Contents(ExportFolder & "alert_queue_test.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"transaction_id", Int64.Type},
        {"arrival_order", Int64.Type},
        {"minutes_to_review_end_chosen_policy", type number},
        {"net_vs_typical", type number},
        {"strong_component_block", type number},
        {"amount_effect", type number},
        {"other_components", type number},
        {"top_reasons", type text}
    }, "en-US")
in
    Typed
```

## eda_segments_training

Expected rows after loading: **8**

```m
let
    Source = Csv.Document(File.Contents(ExportFolder & "eda_segments_training.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"segment", type text},
        {"segment_sort", Int64.Type},
        {"transactions", Int64.Type},
        {"frauds", Int64.Type},
        {"fraud_rate_pct", type number},
        {"lift", type number},
        {"lift_robust_low", type number},
        {"lift_robust_high", type number},
        {"verdict", type text},
        {"share_of_frauds_pct", type number},
        {"fraud_amount", type number},
        {"share_of_fraud_value_pct", type number},
        {"rows_used", type text}
    }, "en-US")
in
    Typed
```
