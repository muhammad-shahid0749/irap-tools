# Evaluation definitions

This document defines what `irap_evaluation` computes when it scores a prediction file ([format](prediction_format.md)), and ends with how to [interpret the results](#interpreting-results). The definitions match the training-time evaluation of `vidlu_irap_gaim` (`get_irap_metrics`), except for the classes of the means over classes ([class sets](#class-sets)).

Scoring a file on an evaluation set (`evaluate_predictions`) has these steps:

1. Select the segments and attributes ([evaluation sets](#evaluation-sets), [attributes](#attributes)).
2. Match the predictions to the labels, and score the invalid attribute predictions according to the null policy ([matching](#matching), [invalid attribute predictions](#invalid-attribute-predictions)). Attributes that the file does not predict are an error, or their attribute predictions count as invalid ([missing attributes](#missing-attributes)).
3. Accumulate statistics per sequence block, a stretch of a road sequence ([statistics](#statistics)).
4. Compute the metrics from the summed statistics ([metrics](#metrics)).

The models of a method are then combined by their mean ([methods](#methods)). `compute_bootstrap_intervals` and `compare_methods` resample the sequence blocks and add the spread of a method's models ([confidence intervals](#confidence-intervals), [comparing methods](#comparing-methods)).

## Terms

- **Method** and **model**: a file holds the predictions of one model of a method, e.g. a network trained with one seed. Files with the same `model.method_name` are models of one method and are told apart by `model.seed` ([format](prediction_format.md#model-field)). A method with a single model needs no seed. The models of a method have the same training and early stopping splits and other training datasets (`check_method_models`), since a method is one training recipe.
- **Training split**: a split whose segments were used to fit a model (`model.training_splits`). Scores on it are not of held-out data. What a model used the scored split for (`ModelInfo.get_split_use`, `split_use`) is one of:
  - `training`: a training split,
  - `early_stopping`: used only for early stopping or checkpoint selection, so the scores are optimistic,
  - `unknown`: the training splits are unknown, so the model may have been fitted on it,
  - `held_out`: not used.

  The split use does not depend on the other training datasets (`model.other_training_datasets`), e.g. iRAP-BH for a model predicting iRAP-Vietnam. `irap-eval evaluate` and `compare` print a note for the first three. `summary_long.csv`, `averages_*.csv`, `method_averages_*.csv` and the JSON documents of `irap-eval evaluate` have a `split_use` column or field.
- **Road sequence**: the segments of one road in driving order, one entry of `road_id_to_segment_id_sequence.json`.
- **Class index**: the position of a value in `attribute_value_to_irap_number` of `attribute_metadata.json`. It need not follow iRAP code order. Class 0 is the first value.
- **Attribute prediction**: the predicted distribution of one attribute for one segment. It is invalid if the model gave no usable prediction (null in the file, see [Invalid attribute predictions](#invalid-attribute-predictions)).

## Evaluation sets

For context offsets $o_1, \ldots, o_m$ and in-split offsets, a subset of them, the evaluation set of a split holds its segments that pass all of these filters (`irap_data.select_split_segments` with the window `irap_data.ContextWindow.required`):

1. **Image**: the segment has an `rgb` path other than `NONE` in `segment_id_to_data_paths_rel.json`.
2. **Labels**: each iRAP code is mapped to its class index. A code is missing if it is absent, None, `'None'`, negative, or not a class of the attribute. Vietnam leaves the attribute unlabeled for that segment. BH drops the segment if any attribute is missing. Any other value, e.g. a float, is an error.
3. **Context**: for a segment at position $p$ of a sequence of length $L$, every position $p + o$ for $o$ from $\min_j o_j$ to $\max_j o_j$, e.g. also −3 and −2 for the offsets 0, −1, −4, lies in $[0, L)$, and the segment there has an image. Context segments need no label.
4. **Split**: the segments in the span of the in-split offsets are in the same split (`splits.json`) or its unlabeled split, e.g. `unlabeled_val` for `val` (`irap_data.get_split_group`). A model has in-split offsets if it uses some context segments only within the split, e.g. a sequential model that reads base-model outputs, which are optimistic on training segments (`in_split_offsets` in the [header](prediction_format.md#header)). The other context segments may be in any split.

The N-context filter of BH (`use_ncontext_filter`) is not applied. The BH reference set follows the same idea, but is computed from `splits.json` and the road sequences rather than from the result files of the original code.

A file is scored on up to three sets:

- **Reference set**: offsets −4 … 0 for Vietnam, without in-split offsets, and −14 … 10 for BH, with in-split offsets −10 … 10 (`DATASET_PRESETS`). It is the same for every model, so its scores are comparable across models. The BH set holds the segments that the sequential enhancement of Kačan et al. can predict: a window of 10 segments on each side in the split, each of which needs the base model's frames at −1 and −4. Their code scores the base model on the same segments.
- **Full set**: offsets 0, i.e. every segment of the split with an image and labels (`get_full_set`). On iRAP-BH, a segment needs the labels of all attributes of the release (see [Attributes](#attributes)). It is also the same for every model, and contains every other set. Only models that predict all its segments are scored on it, e.g. models without context or with padding for missing context segments. Such a model has the context offsets `[0]` (see the [header](prediction_format.md#header)), so the full set is also its model-compatible set.
- **Model-compatible set**: the model's own offsets, from the file header or `--context-offsets` and `--in-split-offsets`. This is the set of the training-time evaluation. If the context offsets lie within the reference window and the in-split offsets within the reference in-split offsets, the model-compatible set contains the reference set.

`select_evaluation_sets` (used by `irap-eval evaluate`) selects the sets as follows:

- A file that lacks segments of its model-compatible set is incomplete or of another metadata build. It is refused, or its missing segments are scored as invalid ([missing segments](#missing-segments)).
- A model whose offsets reach beyond the reference window lacks some reference segments. It is scored only on its model-compatible set, with a note, or refused if its offsets are unknown.
- A model that lacks segments of the full set outside its model-compatible set is not scored on it, with a note.
- If the model-compatible set equals the reference set or the full set, it is left out, and the scores of that set are those of the model-compatible set (`EvaluationSetSelection.model_compatible_set_name`).
- A set without labels, e.g. of an unlabeled split, is left out with a note. The file must still cover its segments as above.
- Predicted segments that are in no set of the split are not scored, with a note, since the file may be of another metadata build.

### Missing segments

A segment of the model-compatible set that the file does not predict is handled according to `missing_segment_policy` (`MissingSegmentPolicy`, `--missing-segment-policy`):

- **`error`** (default): the file is refused.
- **`invalid`**: every attribute prediction of the segment counts as invalid ([invalid attribute predictions](#invalid-attribute-predictions)), on the model-compatible set and on every shared set that the model is scored on. This keeps files of an older metadata build usable after a build adds segments to a split: all models are still scored on the same segments, so their scores remain comparable. `EvaluationResult.missing_segment_ids` (`missing_segment_ids` in the JSON documents) lists them, and `num_invalid` counts their attribute predictions. The scores are those of a file with these predictions left empty, so for exact scores, predict the missing segments.

The segments of a shared set outside the model-compatible set are not expected from the model, so with either policy a model that lacks some of them is not scored on that set.

## Attributes

An evaluation set has the attributes of its release (`irap_data.DatasetPreset.attributes`): the 43 canonical iRAP attributes (`irap_data.attrs.get_attrs_to_include`), in their order. Other attributes of a build or of the predictions, e.g. the speed limits of the original iRAP-BH build, are ignored. The scored attributes are those with a label in the evaluation set, 35 on Vietnam validation.

### Missing attributes

A scored attribute that the file does not predict is handled according to `missing_attribute_policy` (`MissingAttributePolicy`, `--missing-attribute-policy`):

- **`error`** (default): scoring fails.
- **`invalid`**: every attribute prediction of the attribute counts as invalid ([invalid attribute predictions](#invalid-attribute-predictions)). All files are then scored on the same attributes, so their averages are comparable, and a method does not gain by leaving out attributes that it predicts poorly. `EvaluationResult.missing_attributes` (`missing_attributes` in the JSON documents) lists such attributes, and `num_invalid` counts their attribute predictions. With `first_class`, the attribute is scored as a constant prediction of class 0, which can score above 0, e.g. in accuracy if class 0 is common. With `exclude`, it would have no scored segments, which is an error ([invalid attribute predictions](#invalid-attribute-predictions)).

## Matching

- Every segment of the set must have a prediction, unless missing segments are scored as invalid ([missing segments](#missing-segments)). Extra predictions are ignored.
- Classes are matched by iRAP code. The file must predict exactly the dataset's codes of each attribute, in any order.
- The predicted class of an attribute prediction is the argmax of its distribution. On ties, it is the first maximum in dataset class order.

## Invalid attribute predictions

An invalid attribute prediction is a null in the file: the method gave no usable prediction of the attribute for the segment. The producer of the file decides what is usable. For VLMs, `vidlu_irap_gaim` (`is_usable_prediction`) marks an attribute prediction invalid if the response leaves out the attribute or names a value that matches none of its classes. Both cases are one category, since the boundary between them depends on the response parser. An invalid attribute prediction is not the same as:

- an unlabeled segment, which has no label and is not scored for the attribute,
- a missing row, i.e. a segment without a prediction, which makes the file incomplete (see [missing segments](#missing-segments)).

The null policy (`NullPolicy`) selects how invalid attribute predictions are scored:

- **`first_class`** (default): in metrics computed from predicted classes, the invalid attribute prediction counts as a prediction of class 0, as in the training-time evaluation. In NLL and Brier, it counts as the uniform distribution, which gives $\ln K$ and $1 - 1/K$ for $K$ classes (a one-hot distribution of class 0 would give an infinite NLL for any other label).
- **`exclude`**: the invalid attribute prediction is not scored, as if the segment were unlabeled for the attribute. Each model leaves out its own invalid attribute predictions, so models with invalid attribute predictions are scored on different segments. An attribute whose attribute predictions are invalid on every labeled segment would have no scored segments and would drop out of the attribute averages, which would reward leaving it empty. Scoring it is therefore an error.

Means over models and comparisons therefore need `first_class`. `irap-eval evaluate` scores the models with `--null-policy` (default `first_class`) and writes the means over the models of a method (`method_averages_*.csv`) only with `first_class`. `irap-eval compare` always uses `first_class`.

The tables and documents have a `null_policy` column or field. In the library, `compute_method_metrics` and `compute_bootstrap_intervals` refuse several models scored with `exclude` if any of them has invalid attribute predictions, and `compare_methods` refuses models scored with `exclude` if any of them has invalid attribute predictions.

## Statistics

For each attribute and each sequence block $g$ ([sequence blocks](#confidence-intervals)), the segments with a label for the attribute give:

- The confusion matrix $C^{(g)}_{ij}$: the number of segments with label $i$ and predicted class $j$.
- For `probs` files, the per-label sums
  $$s^{(g)}_{\mathrm{NLL},i} = \sum_{t:\,y_t=i} -\ln q_{t,y_t}, \qquad s^{(g)}_{\mathrm{Brier},i} = \sum_{t:\,y_t=i} \sum_k \left(q_{t,k} - [k = y_t]\right)^2,$$
  where $y_t$ is the label of segment $t$ and $q_t$ is its predicted distribution.
- For `probs` files, the confidence histogram $H^{(g)}$: for each class $k$ and confidence bin $b$, the numbers of segments in the bin that are predicted correctly as $k$, that have the label $k$ and another predicted class, and that are predicted as $k$ with another label. The confidence of a segment is the predicted probability of its predicted class, $q_{t,\hat y_t}$. The 50 bins are in the order of the confidence, and their edges are quantiles of the confidences of the attribute's labeled segments, so each bin has about 2 % of them. Equal confidences are in one bin.
- For `probs` files, the calibration sums $Z^{(g)}$: for each of 15 equal-width confidence bins $b$, $(b/15, (b+1)/15]$ (bin 0 also holds 0), $c_b - z_b$, where $c_b$ is the number of segments in the bin whose predicted class is the label, and $z_b$ the sum of their confidences.

The metrics of any set of blocks are computed from the summed statistics $C = \sum_g C^{(g)}$, $s = \sum_g s^{(g)}$, $H = \sum_g H^{(g)}$ and $Z = \sum_g Z^{(g)}$. `EvaluationResult.statistics` keeps the per-block statistics, from which `compute_grouped_metrics` recomputes any metric without the predictions.

## Metrics

The metrics of an attribute are computed from $C$, with, for each class $k$:
- $\mathrm{TP}_k = C_{kk}$,
- the support $a_k = \sum_j C_{kj}$,
- the number predicted, $\hat a_k = \sum_i C_{ik}$,
- $n = \sum_k a_k$.

| Name | Definition |
|---|---|
| `supp` | the support $a_k$ |
| `P`, `R` | $P_k = \mathrm{TP}_k / \hat a_k$, $\;R_k = \mathrm{TP}_k / a_k$ (0 if the denominator is 0) |
| `J` | the informedness $J_k = R_k - (\hat a_k - \mathrm{TP}_k) / (n - a_k)$ (NaN if $a_k = 0$ or $a_k = n$), see [AUROC and informedness](#auroc-and-informedness) |
| `mJ`, `minJ`, `maxJ`, `sumJ` | the mean, minimum, maximum or sum of `J` over $\mathcal{K}_L$ |
| `F1` | $F_k = 2 P_k R_k / (P_k + R_k)$ (0 if $P_k + R_k = 0$) |
| `IoU` | $\mathrm{TP}_k / (a_k + \hat a_k - \mathrm{TP}_k)$ (0 if the denominator is 0) |
| `mP`, `mR`, `mF1`, `mIoU` | the mean over the labeled classes $\mathcal{K}_L = \{k : a_k > 0\}$, or another [class set](#class-sets) |
| `minP`, …, `maxIoU` | the minimum or maximum over $\mathcal{K}_L$ |
| `sumP`, …, `sumIoU` | the sum over $\mathcal{K}_L$ |
| `A` | $\sum_k \mathrm{TP}_k / n$ |
| `n` | $n$ |
| `nc` | the number of classes, $\lvert\mathcal{K}_L\rvert$ |
| `MCC` | $\dfrac{n \sum_k \mathrm{TP}_k - \sum_k \hat a_k a_k}{\sqrt{(n^2 - \sum_k \hat a_k^2)(n^2 - \sum_k a_k^2)}}$ (NaN if all labels are one class, otherwise 0 if all predictions are one class) |
| `kappa` | $\dfrac{n \sum_k \mathrm{TP}_k - \sum_k \hat a_k a_k}{n^2 - \sum_k \hat a_k a_k}$ (NaN if all labels and predictions are the same class) |
| `NLL`, `Brier` | $\sum_k s_k / n$ |
| `cNLL`, `cBrier` | $s_k / a_k$ per class (NaN if $a_k = 0$) |
| `mNLL`, `mBrier` | the mean of `cNLL`, `cBrier` over the classes with $a_k > 0$ |
| `minNLL`, …, `maxBrier` | the minimum or maximum of `cNLL`, `cBrier` over the classes with $a_k > 0$ |
| `sumNLL`, `sumBrier` | the sum of `cNLL`, `cBrier` over the classes with $a_k > 0$ |
| `ECE` | the expected calibration error $\sum_b \lvert c_b - z_b \rvert / n$ over the 15 bins of $Z$ (Guo et al., 2017) |
| `MRP<NN>` | the manual review proportion for `mF1` $\ge$ NN %, e.g. `MRP90` and `MRP80`, see [Manual review proportion](#manual-review-proportion) |
| `cAUROC` | the exact one-vs-rest AUROC of class $k$ on the whole evaluation set (NaN if $a_k = 0$ or $a_k = n$), see [AUROC and informedness](#auroc-and-informedness) |
| `mAUROC`, `minAUROC`, `maxAUROC`, `sumAUROC` | the mean, minimum, maximum or sum of `cAUROC` over $\mathcal{K}_L$ |

A labeled class that is never predicted has $F_k = 0$, and so does a class that is predicted but never labeled in the class sets that include it. Other undefined values (0/0) are NaN. `NLL` is infinite if a valid attribute prediction gives its label probability 0. The metrics of predicted distributions (`NLL` to `MRP<NN>` in the table) are not defined for `hard` files, and requesting them is an error. The AUROC metrics are defined for `hard` files too, as one-hot distributions.

### Class sets

The means, minima, maxima and sums over classes of `P`, `R`, `F1` and `IoU`, the class count `nc`, and the manual review proportion, whose `mF1` is a mean over classes, are over one of three class sets (`ClassSet`), which a suffix of the name selects:

| Suffix | Class set | Classes |
|---|---|---|
| none | `labeled` | $\mathcal{K}_L = \{k : a_k > 0\}$, the labeled classes, e.g. `mF1`, `amF1`, `MRP90` |
| `_lp` | `labeled_or_predicted` | $\mathcal{K} = \{k : a_k > 0 \text{ or } \hat a_k > 0\}$, e.g. `mF1_lp`, `amF1_lp`, `MRP90_lp` |
| `_all` | `all` | all classes of the attribute, e.g. `mF1_all` |

The iRAP protocol uses $\mathcal{K}_L$. All models on an evaluation set are then averaged over the same classes, and a prediction of a class that is absent from the set lowers the score only through the recall of the true class. Over $\mathcal{K}_L$, `mR` is the balanced accuracy: the accuracy on the set reweighted so that each labeled class has the same total weight.

$\mathcal{K}$ is the default of scikit-learn's macro-averages (`average='macro'` without `labels`), which the code of Kačan et al. and the training-time evaluation of `vidlu_irap_gaim` use. With it, a single prediction of a class that is absent from the set adds a class with $F_k = 0$, which lowers `mF1` of an attribute with two labeled classes by a third, and different models are averaged over different classes. On its model-compatible set, a model gets the `_lp` scores that the training-time evaluation of `vidlu_irap_gaim` reports, up to float32 rounding (`tests/test_vidlu_parity.py`). vidlu names them without the suffix, like the iRAP protocol, e.g. its `amF1` is our `amF1_lp`. They are comparable with the results of Kačan et al. Over $\mathcal{K}$, `mR` is the balanced accuracy multiplied by $\lvert\mathcal{K}_L\rvert / \lvert\mathcal{K}\rvert$.

The aggregations of `cNLL`, `cBrier`, `J` and `cAUROC`, which are NaN for a class without labeled segments, are always over $\mathcal{K}_L$ and have no class set suffix. A support threshold `_suppN` (see [class selection](#class-selection)) selects labeled classes only, so it gives the same values in every class set, e.g. `mF1_lp_supp5` equals `mF1_supp5`. `get_class_set_metric_name(name, class_set)` gives the name of a metric over another class set, e.g. `amF1_lp` for `amF1`, and keeps the names of metrics without a class set.

### Manual review proportion

`MRP90` is the smallest proportion of the labeled segments of an attribute that have to be reviewed, least confident first, for `mF1` to reach 0.9 (`MANUAL_REVIEW_TARGET_MF1`), and 0 if already reached. Its `mF1` is over the class set of its name, e.g. $\mathcal{K}$ for `MRP90_lp`. The review is simulated: each reviewed prediction is replaced by its label. Lower is better. `MRP<NN>` is the same for the target NN %, an integer from 1 to 100, e.g. `MRP80` (`parse_review_target`). The defaults compute only `MRP90`.

- The target is `mF1`, not accuracy, because accuracy can reach a target while the rare classes are still wrong.
- `mF1` after a review never decreases: a correction raises $F_k$ of the true class and does not lower it for the class that was predicted. It is 1 when all segments are reviewed, except over all classes (`_all`) if some class is not labeled. Over $\mathcal{K}$, a class that is only predicted, never labeled, leaves the class set when its last wrong prediction is corrected.
- An invalid attribute prediction counts as class 0 with the confidence $1/K$ of the uniform distribution, so it is reviewed early.
- `compute_review_curve` computes `mF1` and the accuracy after the review of the first $b$ bins of the confidence histogram, for $b = 0, \ldots, 50$, and `compute_manual_review_proportion` finds where the curve reaches the target, linear in the reviewed proportion between two points. The result differs from the manual review proportion of a review in the exact order of the confidences by at most the proportion of the segments in one bin, about 0.02 unless many confidences are equal. If all confidences are equal, it is the manual review proportion of a review in random order, $(0.9 - \mathrm{mF1}) / (1 - \mathrm{mF1})$. The curve's reviewed proportions are `review_proportions` of `ReviewCurve` and of the JSON report's `review_curve`. `irap-eval evaluate --write-review-curves` writes the curves of all attributes and models as a table (`review_curves_*.csv`).
- The simulation assumes that each reviewed segment is coded as its label. It shows how well the confidences find the segments that lower `mF1`, not how a person would code them.
- The metric is related to selective classification, where predictions with a low confidence are deferred to a person, and to its risk–coverage curves: `MRP90` is about 1 − coverage at the target. Unlike the selective risk, which is computed on the kept predictions only, `mF1` here is computed over all segments, with the reviewed ones corrected.

### AUROC and informedness

Both tell one class of an attribute from its other classes (one vs. rest), and both are 0.5 and 0 for every prediction that ignores the input, at any proportion of the class, also for one that always predicts the class. F1 by chance instead depends on the proportion of the class. They are NaN for a class without labeled segments or with all of them.

- **Informedness** `J` (Youden's J) is the recall of the class minus the proportion of the segments of other classes that are predicted as it. It is computed from the confusion matrix, so it exists for `hard` files and has bootstrap intervals.
- **AUROC** `cAUROC` is the probability that a segment of the class gets a higher predicted probability of it than a segment of another class, with ties counting half. It does not depend on a decision threshold. A `hard` file gives one-hot distributions, for which it is $(1 + J) / 2$ without invalid attribute predictions. An invalid attribute prediction counts as the uniform distribution, as in NLL.

AUROC is computed exactly, from the ranks of the predicted probabilities of the whole evaluation set (`compute_class_aurocs`, `EvaluationResult.class_aurocs`), not from the [statistics](#statistics), which are sums over segments. So the bootstrap, which recomputes the metrics from the statistics of resampled blocks, has no values of the AUROC metrics (`WHOLE_SET_METRICS`). Their intervals and comparisons are an error (`check_metrics_can_be_resampled`), also with `irap-eval evaluate --bootstrap`, and `compare_methods` leaves them out of its default metrics. `compute_class_metrics` computes `J` and `cAUROC` per class. Neither is in the default metrics.

### Class selection

Two suffixes, in this order, restrict the classes of a mean, minimum, maximum or sum over classes and of `nc`. Over an empty selection, a sum is 0, and a mean, minimum or maximum is NaN:

- The support threshold `_suppN`, $N \ge 1$, keeps the classes with $a_k \ge N$, e.g. `mF1_supp10`. `_supp1` keeps $\mathcal{K}_L$, so `mF1_supp1` equals `mF1`.
- The class condition `_{<metric><op><number>}` keeps the classes that meet one condition on a per-class metric: `supp`, `P`, `R`, `F1`, `IoU`, `J`, `cNLL`, `cBrier` or `cAUROC`, with `<`, `<=`, `=`, `>=` or `>`. For example, `nc_{R>0}` is the number of classes that are predicted correctly at least once, and `mF1_{supp<10}` the mean F1 over the classes with fewer than 10 labeled segments. `_{supp>=10}` is the same as `_supp10`. `=` compares exactly, which suits 0 and 1, the values of the undefined `P`, `R`, `F1` and `IoU`.

A class is selected if it is in the [class set](#class-sets) of the metric and meets both restrictions. A condition on `cNLL` or `cBrier` is false for a class without labeled segments, where they are NaN. A class that is predicted but never labeled has $R_k = 0$, so `minR_lp` is 0 and `nc_lp_{R=0}` counts it if there is one, while `minR` and `nc_{R=0}` only cover the labeled classes. A class set suffix comes before the condition, e.g. `nc_lp_{R=0}`. Shells and URLs treat `>`, `<` and `{}` specially, so names with a condition have to be quoted there.

**Attribute average.** The prefix `a` averages a metric over the scored attributes where it is not NaN, e.g. `amF1`. Infinite values are included. Each attribute counts equally, so `aNLL` is the mean of the per-attribute NLLs. Per-class metrics are not averaged.

**Attribute total.** The prefix `tot` sums a count over the scored attributes: `n` and `nc` with any class selection, e.g. `totnc_{R>0}`, the number of (attribute, class) pairs that are predicted correctly at least once, or `totnc_{R=0}`, the number of labeled classes that are never predicted correctly. Totals of other metrics, e.g. `totmF1`, are an error, since a sum of rates over attributes has no meaning. Like the counts, the totals of a model are integers. Averages and totals are the attribute aggregates (`MetricValues.aggregates`).

**Two levels of prefixes.** A name has at most one prefix over attributes (`a` or `tot`) and at most one aggregation over classes (`m`, `min`, `max` or `sum`, or the class count `nc`), in this order, e.g. `aminR`, `asumR` and `totnc_{R>0}`. `atotnc` and `totamF1` are errors. The full form of a name is `[a|tot]<base>[_lp|_all][_suppN][_{<condition>}]`.

`describe_metric(name)` describes any such name in words, e.g. for a tooltip.

**Aggregates over a subset of the attributes.** Since an average or a total is computed from the per-attribute values, `select_metric_attributes(result.metrics, subset)` computes it for a subset from those values, without the predictions. It needs the per-attribute value of each aggregate, e.g. `mP` for `amP`. `evaluate_predictions` computes them by default, and `add_per_attribute_metric_names` adds them to other lists of metric names. Intervals of such aggregates cannot be computed from the per-attribute intervals, since the attributes of a road sequence are correlated. `select_result_attributes(result, subset)` restricts a result to the subset with its statistics, and `compute_bootstrap_intervals` and `compare_methods` then work on it as on any result.

The iRAP protocol (`get_irap_metric_names`) reports the following, with means over the labeled classes $\mathcal{K}_L$. Its main metric is `amF1`. The names are those of `vidlu_irap_gaim`, whose means over classes are those of the `_lp` metrics ([class sets](#class-sets)).

- **Attribute averages**: `amF1`, `amP`, `amR`, `aMCC`, `aA`, `amF1_supp5` and `amF1_supp10`. `probs` files also get `aNLL` and `aBrier`.
- **Per attribute**: `mF1`, `A`, `n`, `MCC`, `mF1_suppN` and `nc_suppN`. `probs` files also get `NLL` and `Brier`.

The protocol leaves out the class means of `cNLL` and `cBrier`, e.g. `mNLL`. Weighting each class equally is the same as scoring on a distribution where all classes are equally frequent. The best predicted distribution there is $q(y \mid x) \propto p(y \mid x) / \pi_y$ for class frequencies $\pi$, not the posterior $p(y \mid x)$ that `NLL`, `Brier` and `ECE` reward. So `mNLL` penalizes a model whose probabilities are right for the evaluation set. Per-class `cNLL` is still useful for finding the classes that a model gets confidently wrong.

By default (`get_default_metric_names`), `evaluate_predictions` (and so `irap-eval evaluate`) also computes, for `probs` files, the manual review proportion `aMRP90` and `MRP90`, which is not part of the protocol, and the per-attribute values of the averages that the protocol lacks: `mP` and `mR`. `irap-eval evaluate --metric-names` computes other metrics instead, e.g. `amF1 totnc_{R>0} aminR aECE`, with the per-attribute values of their aggregates.

Results keep only the attribute averages and per-attribute metrics. `compute_class_metrics(result)` computes the per-class metrics (`supp`, `P`, `R`, `F1`, `IoU`, `J`, `cNLL`, `cBrier`, `cAUROC`) and the confusion matrix of each attribute from its statistics, and `compute_review_curves(result)` the review curve of each attribute.

## Baselines

`irap-eval baselines` (module `baselines`) writes the prediction files of two uninformed baselines of a split, from the class frequencies of the full set of the training split `train` (`compute_class_prior`). They need no images, so they predict every segment of the full set of the split, with the context offsets `[0]`. Their headers have the training splits `["train"]`, no early stopping splits and no other training datasets.

- **Prior** (`make_prior_predictions`, method `Prior`, which `irap-eval set-method` renames): one `probs` file with the class frequencies $\pi$ as the distribution of every segment, with the seed 0, on which its predictions do not depend. Its predicted class is the majority class of the training split, so its metrics of the predicted classes are those of the majority baseline, e.g. MCC is 0 (NaN for an attribute with one labeled class), and its AUROC is 0.5. Its NLL is the cross-entropy $-\sum_k p_k \ln \pi_k$ of the class frequencies $p$ of the scored split.
- **Prior-random** (`make_prior_random_predictions`, method `PriorRandom`): 100 `hard` files (`--num-prior-random-models`), seeds 0 to 99, with classes drawn independently from $\pi$. They are the models of one method, so its means over models are the means over draws, and its intervals include their spread ([methods](#methods)). If $\pi$ equals the frequencies of the scored split, the expected F1 of a class is its frequency, so the expected `mF1` of an attribute with $K$ labeled classes is about $1/K$, and the expected MCC and informedness are 0.

An attribute without labels in the training split has no frequencies, so the baselines do not predict it, and the command lists it. Scoring it is then an error, or it counts as invalid with `--missing-attribute-policy invalid`. A class without training segments has frequency 0, so it is never drawn, and the prior gives it probability 0, which makes its NLL infinite on a split where it is labeled. The command lists such classes. `--class-pseudo-count c` (`ClassPrior.class_pseudo_count`) adds $c$ to the training support of every class, e.g. 1 for Laplace's rule of succession.

## Methods

The value of a metric for a method with models $i = 1, \ldots, M$ on the same evaluation set is the mean $\bar m = \frac{1}{M} \sum_i m_i$ of the models' values (`compute_method_metrics`, or `compute_mean_metrics` for the metric values alone, e.g. over a subset of the attributes). The models must have the same segments, road sequences and positions along them, attributes, metrics, null policy, maximum block length, and training and early stopping splits. A method with a single model has the values of that model.

## Confidence intervals

The intervals cover two sources of variation (`--bootstrap B`, `--seed`, default 0):

- **Roads.** Neighbouring segments of a road are correlated, so the bootstrap resamples sequence blocks, consecutive stretches of the road sequences, not segments (a block bootstrap).
- **Models.** Models of a method differ, e.g. by training seed. Their mean is uncertain, and more so with few models.

**Sequence blocks.** `evaluate_predictions` splits each road sequence into sequence pieces at the gaps of over 100 m (`irap_data.MAX_GAP_WITHIN_SEQUENCE_PIECE_M`) between consecutive segments with road data, and each sequence piece into the fewest consecutive blocks of equal length that are at most 1 km long (`max_block_length_m`, default `DEFAULT_MAX_BLOCK_LENGTH_M`, `--max-block-length-m`), e.g. a sequence piece of 2.3 km into 3 blocks of 0.77 km (`SegmentPlacement.get_sequence_blocks`, `assign_sequence_blocks`). It accumulates the statistics per block. A segment is in the block of its center. The positions come from the chainage of the road data (`distance_km` and `length_km`, or `Distance` and `Length` of iRAP-BH): a segment starts at its chainage minus that of the first segment of its sequence, and a sequence piece runs from the start of its first segment to the end of its last (`irap_data.compute_road_sequence_geometry`, `compute_segment_placement`, `EvaluationSet.segment_placement`). So a gap of up to 100 m, e.g. where coding-table rows were dropped, counts as road, and a longer gap ends a sequence piece. A segment without road data, e.g. an unlabeled frame between the labeled segments of iRAP-Vietnam, is a point placed by its index between the segments with road data around it, in the sequence piece of the one before it. A sequence without road data, e.g. an `unlabeled:*` road of iRAP-Vietnam, is one block. Whole sequences would give few resampled units in splits with few roads, and thus unreliable intervals. Blocks of one road are still correlated, which the bootstrap ignores, so the intervals tend to be narrower than with whole sequences. `max_block_length_m=math.inf` (`--max-block-length-m inf`) resamples whole sequence pieces. Results record their maximum block length (`EvaluationResult.max_block_length_m`), and results with different ones cannot be averaged or compared.

`compute_bootstrap_intervals(models)` computes the intervals as follows:

1. Each of the $B$ resamples draws the $G$ blocks of the set $G$ times with replacement. This gives multiplicities $w \sim \mathrm{Multinomial}(G; 1/G, \ldots, 1/G)$. The draws depend only on the seed, $B$ and $G$, so all models on an evaluation set share the resamples.
2. All metrics of each model, including the means over classes and the attribute aggregates, are recomputed from $\sum_g w_g C^{(g)}$, $\sum_g w_g s^{(g)}$, $\sum_g w_g H^{(g)}$ and $\sum_g w_g Z^{(g)}$, giving $m^*_i$ (`resample_model_metrics`). The confidence bins are those of the whole set in every resample. The classes of the means, minima, maxima and sums over classes, of the class counts and of the manual review proportion are selected in each resample by the definition of the name ([class sets](#class-sets)), as for an evaluation set (`compute_grouped_metrics`): $\mathcal{K}_L$ is the classes labeled in the resample, so a class that the resample does not draw is left out, and `_lp` keeps it if it is predicted in the resample, with $F_k = 0$. A perfect classifier thus has `mF1` = 1 in every resample. A block with weight 0 adds nothing, also if its NLL sum is infinite. Aggregates over a subset of the attributes can be computed from the resampled per-attribute values (`select_metric_attributes`), as from the values themselves.
3. The resampled value of the method is
   $$v^* = \bar m^* + \frac{\mathrm{sd}(m^*_1, \ldots, m^*_M)}{\sqrt M}\, t^*, \qquad t^* \sim t_{M-1},$$
   with the sample standard deviation and one Student-t draw per resample, shared by the metrics of the method (`combine_model_resamples`). This is the posterior of the mean of normally distributed model values under the prior $p(\mu, \sigma) \propto 1/\sigma$. The t draws depend on the seed and the method name, so they are independent of the resamples and of the draws of other methods. With one model, $v^* = m^*_1$, and the interval covers only the roads. If $\bar m^*$ is infinite, $v^*$ is $\bar m^*$.
4. The interval at confidence $c$ (default 0.95, `compute_percentile_interval`) runs from the $(1-c)/2$ to the $(1+c)/2$ quantile of the $v^*$, with linear interpolation, as `numpy.quantile`. NaN values are left out, e.g. an MCC that is undefined in a resample, or the difference of two infinite values in a comparison. The interval then holds only for the resamples where the value is defined. Their number is reported (`BootstrapInterval.num_undefined`, `ci_num_undefined` in `summary_long.csv`, `num_undefined` in the JSON documents, the `undefined` column of `irap-eval compare`), and `irap-eval` prints the intervals that leave out some, but not all, resamples. Infinite values are kept, e.g. the NLL of a resample in which a label has probability 0. A bound interpolated between an infinite value and a finite or equal value is that infinite value.

Intervals are computed for every metric of a result, except the AUROC metrics, which are an error ([AUROC and informedness](#auroc-and-informedness)). Per-class metrics have no intervals. The same seed gives the same draws for a method on the same set.

**Selecting the classes in each resample.** A resample leaves out every block with probability $(1 - 1/G)^G \approx 0.37$, so a class that occurs in a single block is missing from about a third of the resamples. Many rare classes occur in few blocks, and they tend to have low $F_k$. The means over $\mathcal{K}_L$ in the resamples thus average over fewer and easier classes than the whole set, and their intervals mostly lie above the value: e.g. `amF1` 0.506 with the interval [0.497, 0.548] on the validation set of iRAP-Vietnam. Keeping the classes of the whole set in the resamples, with $F_k = 0$ for an undrawn class, instead shifts the resamples down, also for a perfect classifier. Simulations on the Vietnam predictions (2026-12-13, 400 samples of 80 or 40 blocks from the 165 blocks of the validation and test sets, with the classes of each sample) compared these choices against the value over the sample's classes on all 165 blocks:

| classes in a resample | interval | coverage of `amF1` | width | coverage of a difference | width |
|---|---|---|---|---|---|
| labeled in the resample ($\mathcal{K}_L$, as implemented) | percentile | 0.92–0.93 | 0.052 | 0.92–0.94 | 0.021 |
| those of the sample that are labeled or predicted in the resample (as for `_lp`) | percentile | 0.97–0.98 | 0.046 | 0.96–0.97 | 0.027 |
| those of the sample, $F_k = 0$ if undrawn | percentile | 0.65–0.76 | 0.031 | 0.92–0.95 | 0.020 |
| those of the sample, $F_k = 0$ if undrawn | basic | 0.86–0.88 | 0.031 | 0.84–0.89 | 0.020 |

The widths are at 80 blocks for a nominal 0.95. Over $\mathcal{K}_L$, both methods of a difference have the same classes in each resample, so the change of the classes largely cancels, and differences have narrow intervals with close to nominal coverage. Base conclusions on differences ([comparing methods](#comparing-methods)). A count of labeled classes, e.g. `totnc` or `totnc_{R>0}`, can only lose classes in a resample, so its value is at or above the upper bound of its interval, which describes resamples rather than a population value.

## Comparing methods

`compare_methods(models_a, models_b)` (`irap-eval compare --a A --b B`, on the full set or, with `--set reference`, on the reference set, default $B = 1000$) recomputes the models of both methods on the same resamples, which pairs the comparison over sequence blocks (`compute_resampled_differences`):

- The point difference is $\Delta = \bar m_a - \bar m_b$.
- Its interval is the percentile interval of the resampled differences $v^*_a - v^*_b$. The model terms of $a$ and $b$ use independent t draws (step 3 above).

There are no p-values. A difference is significant at level $1 - c$ if its interval excludes 0. A one-sided test at level $\alpha$, e.g. whether $a$ is worse than $b$, uses the interval at $c = 1 - 2\alpha$.

All models of both methods must have the same segments, road sequences and positions along them, attributes, null policy and maximum block length.

## Interpreting results

- **Base conclusions on differences between methods on the same set.** Macro metrics (`mF1`, `_suppN`) depend on which classes the evaluation set contains, so a method's interval is not an interval for a population value.
- **`amF1` is the main metric.** Differences per attribute or for many metrics are exploratory, since some will exclude 0 by chance.
- **The intervals generalize to roads like those of the evaluated region, and to further models of the methods.** The splits are by region, so they say nothing about other regions. For one region of a set, use `select_evaluation_subset`.
- **Scores on a split that a model used** (`split_use`) are not of held-out data: those on a training split are not comparable with held-out scores, and those on an early stopping split are optimistic.
- **Invalid attribute predictions.** With `first_class`, every model is scored on the same segments, but an invalid attribute prediction counts as class 0, which is often, but not always, the most common class. With `exclude`, the scores measure skill when the response is usable, and must be read together with the number of invalid attribute predictions (`num_invalid` in the JSON documents).

Simulations on the Vietnam labels with synthetic predictors (2026-10-01, about 200 repetitions each) support the design of the intervals. They resampled whole road sequences, before the sequence blocks, and means over classes over $\mathcal{K}$, before $\mathcal{K}_L$:

- **Model variation is not negligible.** With 3–5 models per method, intervals of $\Delta$ amF1 over road sequences alone contained the true difference in only 18–55 % of the repetitions. With the t term, they did so in 97–100 %, so the intervals are conservative. A bootstrap over the models, instead of the t term, reached only 80–89 %, since 3–5 values say little about their spread.
- **Single models.** Intervals of the difference of two single models covered the true difference in 85–96 %.
- **Single methods.** 95 % intervals of a single method's amF1 contained the value on all roads in 69–90 % of the repetitions, and those of `amF1_supp10` in 0–68 %.
- **Rejected alternatives.** Dirichlet weights (the Bayesian bootstrap) and bias-corrected intervals were not better, and in some cases worse.
