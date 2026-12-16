"""The text of the Methodology page: how the server scores files and how to read the score and
analysis tables, with the values of the scoring settings. `irap_evaluation/docs/evaluation.md`
has the precise definitions.

The text is Markdown with TeX formulas between `$` (inline) or `$$` (display), which MathJax
typesets after the Markdown is converted (`components.page_frame.create_markdown_text`, whose
'code-friendly' extra the underscores of the formulas need). The Markdown converter removes the
backslash before punctuation, so the formulas avoid `\\{`, `\\(` and `\\\\`, and `*`, which can
start emphasis.
"""

import dataclasses as dc
import math
import typing as T

import irap_evaluation as ie
from irap_data import MAX_GAP_WITHIN_SEQUENCE_PIECE_M, DatasetPreset, get_dataset_preset
from irap_data.attrs import get_attrs_to_include

from .datasets import format_offsets
from .method_ranking import NOT_WORSE_SIGNIFICANCE_LEVEL, ShownMetrics
from .scoring import ScoringSettings

#: The ids of the sections that the notes of other pages link to
#: (`routes.get_methodology_section_path`).
EVALUATION_SETS_SECTION = "evaluation-sets"
METRICS_SECTION = "metrics"
INTERVALS_SECTION = "intervals"
COMPARISONS_SECTION = "comparisons"
CLASS_DISCRIMINATION_SECTION = "class-discrimination"


@dc.dataclass(frozen=True)
class MethodologySection:
    """A section of the Methodology page.

    Attributes:
        id: The id of its heading, the fragment of links to it.
        markdown: Its text, without the title.
    """

    id: str
    title: str
    markdown: str


def _format_percent(fraction: float) -> str:
    """Format a fraction as a percentage without trailing zeros, e.g. '2.5%' or '95%'."""
    return f"{fraction * 100:g}%"


def _format_offsets_as_text(offsets: T.Iterable[int]) -> str:
    """Return `format_offsets` with the minus signs of running text, e.g. '−4 to 0'."""
    return format_offsets(offsets).replace("-", "−")


def _format_reference_window(preset: DatasetPreset) -> str:
    """Format the reference context offsets and in-split offsets of a release, e.g. '−14 to 10,
    with −10 to 10 in the split'."""
    window = _format_offsets_as_text(preset.reference_context_offsets)
    if not preset.reference_in_split_offsets:
        return window
    return (f"{window}, with {_format_offsets_as_text(preset.reference_in_split_offsets)} in the"
            f" split")


def _get_interval_probabilities(confidence: float) -> tuple[float, float]:
    """Return the probabilities of the quantiles that bound a central interval with this
    confidence, e.g. (0.025, 0.975)."""
    upper_probability = (1 + confidence) / 2
    return 1 - upper_probability, upper_probability


def compute_t_quantile(probability: float, degrees_of_freedom: T.Literal[1, 2]) -> float:
    """Compute a quantile of Student's t-distribution with 1 or 2 degrees of freedom, which have
    closed forms."""
    if degrees_of_freedom == 1:
        return math.tan(math.pi * (probability - 0.5))
    if degrees_of_freedom == 2:
        return (2 * probability - 1) / math.sqrt(2 * probability * (1 - probability))
    raise ValueError(f"Only 1 or 2 degrees of freedom are supported, got {degrees_of_freedom}.")


_METHODS_MARKDOWN = r"""
- A **model** is one trained model instance, with at most one prediction file per dataset split.
- A **method** is a training configuration; its models typically differ only in their random seed.
- A **metric value** (score) is the value of a metric for a model on an evaluation set.
- A method's metric value is the **mean over its $M$ models**,
  $\overline{m} = \frac{1}{M} \sum_{i=1}^{M} m_i$, provided they are scored on the same
  [evaluation set](#evaluation-sets) and with the same output type (hard vs. probabilistic).
"""


def _make_evaluation_sets_markdown(dataset_names: T.Sequence[str]) -> str:
    windows = "; ".join(f"{n}: {_format_reference_window(get_dataset_preset(n))}"
                        for n in dataset_names)
    return f"""
A model predicts a segment's attributes from the image of that segment and nearby segments on the
same road:

- **Context offsets** are the relative positions used as input (e.g. `0` for the segment itself,
  `−1` for the preceding segment).
- **In-split offsets** (if any) are context offsets whose segments must be in the split of the
  predicted segment (counting a split and its unlabeled counterpart, such as `val` and
  `unlabeled_val`, as one). A sequential model that takes a base model's predictions on
  neighbouring segments as input needs them, since the base model's predictions on its training
  segments are optimistic.

An **evaluation set** is a subset of a split's labeled segments (unlabeled splits are not scored).
A file is scored on up to three sets:

- **Reference set**: the segments for which every offset of a fixed window ({windows}) points to a
  segment of the same road with an image, and every offset of the window's in-split part to a
  segment of the same split. It is the same for all models scored on it, so their scores are
  comparable.
- **Full set**: all segments of the split with an image (context offset `0`). Only files that
  predict all of its segments are scored on it, e.g. of models without context or with padding for
  missing context segments.
- **Model-compatible set**: the segments for which every offset from the model's smallest to its
  largest context offset points to a segment of the same road with an image, and every offset in
  the span of its in-split offsets to a segment of the same split, as in the evaluation during
  training. If it equals the reference or full set, the scores on that set are used. Models with
  different offsets can have different model-compatible sets, so they are not compared with each
  other.

A model whose context or in-split offsets extend beyond the reference window cannot predict all
reference segments, so it is scored only on its model-compatible set (and the full set, if it
predicts all of its segments).

If a file omits segments from its model-compatible set (for example, because a newer metadata build
added them), those missing predictions count as invalid (see [attributes](#attributes)) on every set
the model is scored on, so that all models are scored on the same segments. Predictions for
segments outside all evaluation sets of the split are ignored.
"""


def _make_attributes_markdown() -> str:
    return rf"""
- The scored attributes are the {len(get_attrs_to_include())} canonical iRAP attributes, except
  those without labels in the evaluation set. A segment without a label for an attribute is not
  scored for that attribute.
- The **attribute filter** selects the attributes that the attribute averages and totals are
  computed over; it does not change the per-attribute scores.
- A segment's prediction for an attribute is **invalid** if it is left empty (for example, when a
  VLM output names no valid class). To match training-time evaluation:
  - In metrics of predicted classes, an invalid prediction counts as the attribute's first class
    (in dataset class order).
  - In metrics of predicted distributions (such as NLL, Brier and ECE, and in the confidences of
    {ie.MANUAL_REVIEW_PROPORTION_METRIC}), it counts as the uniform distribution ($1/C$ for $C$
    classes, giving $\ln C$ for NLL and $1 - 1/C$ for Brier).
- If a file omits an entire attribute, all of its segments count as invalid for
  that attribute, so that every model is scored on the same set of attributes, and leaving out an
  attribute does not remove it from the attribute averages.
"""


def _make_manual_review_proportion_markdown() -> str:
    name, target = ie.MANUAL_REVIEW_PROPORTION_METRIC, ie.MANUAL_REVIEW_TARGET_MF1
    return f"""
**Manual review proportion (`{name}`)**: the fraction of labeled segments that have to be
reviewed, least confident first, for mF1 to reach {target} (`0` if already reached). A reviewed
prediction is replaced by its label. Confidence is the predicted probability of the predicted class
($1/C$ for invalid predictions). The target is mF1, not accuracy, since accuracy can be high while
rare classes are wrong.

The review is simulated in {ie.NUM_CONFIDENCE_BINS} groups of about equal size, so `{name}`
differs from its value for a review in the exact order by at most the fraction of segments in one
group.

The metric is related to selective classification, where low-confidence predictions are deferred
to a person, and to its risk–coverage curves. Unlike the risk there, which is computed on the kept
predictions only, mF1 here is computed over all segments, with the reviewed ones corrected.
"""


def _join_words(words: T.Sequence[str]) -> str:
    """Join words as in a sentence, e.g. 'a, b and c'."""
    return ", ".join(words[:-1]) + " and " + words[-1] if len(words) > 1 else "".join(words)


def _make_metrics_markdown(shown_metrics: ShownMetrics) -> str:
    """Make the text of the metrics section.

    Args:
        shown_metrics: The shown attribute aggregates, whose per-attribute metrics the text
            describes.
    """
    parsed = [ie.parse_metric_name(n) for n in shown_metrics.aggregate_names]
    per_attribute_names = [p.name for p in parsed]
    descriptions = "\n".join(f"- {ie.describe_metric(n)}" for n in per_attribute_names)
    manual_review_proportion = (_make_manual_review_proportion_markdown()
                    if ie.MANUAL_REVIEW_PROPORTION_METRIC in per_attribute_names else "")
    class_condition = (
        " Other subscripts are conditions on classes, e.g. R>0 (`_{R>0}`) for the classes"
        " with recall above 0." if any(p.class_condition for p in parsed) else "")
    total = ("\n\nAn **attribute total**, with the prefix `tot`, sums a count over the selected"
             " attributes, e.g. totnc<sub>R>0</sub>, the number of (attribute, class) pairs with"
             " recall above 0."
             if shown_metrics.has_totals else "")
    distribution_names = _join_words([p.name for p in parsed if p.needs_distributions])
    needs_distributions = (f" {distribution_names} need probabilistic predictions."
                           if distribution_names else "")
    return rf"""
Each per-attribute metric is computed by pooling all segments in the evaluation set that have a
label for that attribute (e.g. from its confusion matrix over those segments).

A **macro** metric (`m…`) is a mean over classes, e.g.
$\mathrm{{mF1}} = \frac{{1}}{{|K|}} \sum_{{k \in K}} \mathrm{{F1}}_k$, where
$\mathrm{{F1}}_k = \frac{{2 P_k R_k}}{{P_k + R_k}}$ is the harmonic mean of precision and recall
for class $k$, and $K$ is the set of classes that appear as a label in the evaluation set, the same
for all models. A prediction of a class that is not labeled lowers the score only through the
recall of the true class. Macro metrics therefore depend on which classes are present and are noisy
when classes are rare. A prime (e.g. amF1', `amF1_lp` in downloads and links) marks the mean
over $K$ and the classes that are only predicted, as in the code of Kačan et al. A subscript
restricts $K$, e.g. mF1<sub>supp≥10</sub> (`mF1_supp10`) is over the classes with at least 10
labeled segments in the evaluation set.{class_condition}

An **attribute average** (prefix `a`) is the unweighted mean over the selected attributes for which
the metric is defined, e.g.
$\mathrm{{amF1}} = \frac{{1}}{{|A|}} \sum_{{a \in A}} \mathrm{{mF1}}_a$. The main metric is
`{shown_metrics.main_name}`.{needs_distributions}{total}

{descriptions}
{manual_review_proportion}
The **label counts** of the per-attribute view help interpret scores: an `mF1` of 1 can mean that
only one class occurs, an `mF1` over 15 classes of which the smallest has 2 labeled segments is
noisy, and with a low minority-class example count, a predictor that always predicts the majority
class has high accuracy.
"""


def _make_intervals_markdown(settings: ScoringSettings) -> str:
    confidence = _format_percent(settings.confidence)
    lower_probability, upper_probability = _get_interval_probabilities(settings.confidence)
    lower, upper = f"{lower_probability:g}", f"{upper_probability:g}"
    # The half-width of the interval of the term s / sqrt(M) · t relative to s.
    two_seed_width, three_seed_width = (compute_t_quantile(upper_probability, m - 1) / math.sqrt(m)
                                        for m in (2, 3))
    return rf"""
Each score has a {confidence} confidence interval. It treats the roads of the evaluation set as a
random sample from a population of similar roads (of the same region; the intervals do not cover
other regions), and a method's models as a random sample of the models of its training
configuration with different seeds. Its **target** is:

- for a **method**, the expected metric value over all seeds on the population of roads;
- for a **single model**, the model's metric value on the population of roads.

For a mean over classes, the target is the mean over the classes of the evaluation set.

Intervals use $B = {settings.num_resamples}$ bootstrap resamples covering two sources of variation:

1. **Roads.** Because neighbouring segments of a road are correlated, pieces of roads are
   resampled rather than segments: each road, or each part of it between stretches of over
   {MAX_GAP_WITHIN_SEQUENCE_PIECE_M:g} m without coded segments, is split into the fewest
   consecutive blocks of equal length of at most {settings.max_block_length_m / 1000:g} km, so
   that also evaluation sets with few roads have many blocks. Each resample $b = 1, \dots, B$
   draws $G$ blocks with replacement from the $G$ blocks of the evaluation set (shared across
   all models on that set) and recomputes each model's metric $m^{{(b)}}_i$ over the drawn
   segments. A mean over classes is over the classes labeled in the resample (or predicted, for
   `_lp`), so a perfect classifier scores 1 in every resample.
2. **Seeds.** For a method with $M > 1$ models, the resampled method score is
   $$v^{{(b)}} = \overline{{m}}^{{(b)}} + \frac{{s^{{(b)}}}}{{\sqrt{{M}}}}\, t^{{(b)}},$$
   where $\overline{{m}}^{{(b)}}$ and $s^{{(b)}}$ are the mean and sample standard deviation of
   $m^{{(b)}}_1, \dots, m^{{(b)}}_M$, and $t^{{(b)}} \sim t_{{M-1}}$ is drawn independently per
   resample and method, the same for all metrics of the method. For fixed roads, this gives the
   usual t-interval for the mean. For a single model, $v^{{(b)}} = m^{{(b)}}_1$.

The interval spans the ${lower}$ to ${upper}$ quantiles of $v^{{(1)}}, \dots, v^{{(B)}}$ (linear
interpolation). Resamples in which the metric is undefined (e.g. MCC when all drawn labels fall in
one class) are left out.

**Effect of model count ($M$).** With $M = 1$, the interval ignores seed variation and understates
uncertainty about the method. For $M \ge 2$, the seed term alone gives an interval with the
half-width $t_{{M-1}}({upper})\, s / \sqrt{{M}}$, where $s$ is the standard deviation of the
models' metric values. This half-width is ${two_seed_width:.1f}\, s$ at $M = 2$, since $t_1$ has
very heavy tails, and ${three_seed_width:.1f}\, s$ at $M = 3$. Its expected value decreases with
each further model.

**Reliability.** These intervals are approximate. In simulations with iRAP-Vietnam predictions
(samples of 80 or 40 blocks drawn from the 165 blocks of the validation and test sets, single
models), 95% intervals contained their target in:

| Interval of | Empirical coverage |
|---|---|
| one model's `amF1` | 92–93% |
| one model's `amF1_lp` | 97–98% |
| difference between two models' `amF1` | 92–94% |
| difference between two models' `amF1_lp` | 96–97% |

Rare classes, which often score low, are missing from many resamples, so the interval of a single
method's `amF1` is wide and tends to lie above its score. In a difference, both methods have the
same classes in each resample, so this largely cancels. **Base conclusions on paired differences
between methods (bolding and Δ), not on whether single-method intervals overlap.**
"""


def _make_comparisons_markdown(settings: ScoringSettings, main_name: str) -> str:
    level = _format_percent(NOT_WORSE_SIGNIFICANCE_LEVEL)
    lower, upper = (f"{p:g}" for p in _get_interval_probabilities(settings.confidence))
    return rf"""
Below, $\overline{{m}}$ is a method's metric value, $v^{{(b)}}$ its resampled value
([confidence intervals](#{INTERVALS_SECTION})), and $\sigma = 1$ if higher is better or
$\sigma = -1$ if lower is better.

- **Shading**: its darkness is linear in the value, from the worst to the best of the compared
  values. It is not a statistical test.
- **Bold**: the best value and the values that are not significantly worse than it (one-sided
  paired bootstrap test at the {level} level). That is, a value is bold if it is at least as good
  as the best one in at least {level} of the resamples: with the resampled advantages
  $d^{{(b)}} = \sigma\, (v^{{(b)}} - v^{{(b)}}_{{\mathrm{{best}}}})$, it is bold when
  $q_{{{1 - NOT_WORSE_SIGNIFICANCE_LEVEL:g}}}(d) \ge 0$, where $q_p$ is the $p$ quantile of
  $d^{{(1)}}, \dots, d^{{(B)}}$. The test is paired: both methods are scored on the same resampled
  roads, so most of the variation between roads cancels in $d^{{(b)}}$, while the variation between
  seeds remains. Pairing requires that all methods are scored on the same evaluation set.
- **Δ** ("Compare with"): the difference
  $\Delta = \overline{{m}} - \overline{{m}}_{{\mathrm{{ref}}}}$ from a chosen reference method, with
  a {_format_percent(settings.confidence)} interval from the ${lower}$ to ${upper}$ quantiles of the
  paired differences $v^{{(b)}} - v^{{(b)}}_{{\mathrm{{ref}}}}$. A method is marked **better** or
  **worse** when this interval excludes 0 in the corresponding direction ($\sigma \Delta > 0$ or
  $\sigma \Delta < 0$).

With many metrics, attributes or methods, some differences are significant by chance. Treat
`{main_name}` as the primary metric and the others as exploratory.
"""


_CLASS_DISCRIMINATION_MARKDOWN = r"""
The per-attribute class table and the **Class analysis** panel on the Analysis page measure how well
a model separates each class of an attribute from all other classes of that attribute (one-vs-rest),
with two measures whose value for a predictor that ignores the image does not depend on the
proportion of the class:

- **AUROC**: the area under the ROC curve of the class's predicted probability, which is the
  probability that a segment labeled with the class gets a higher probability for it than a
  segment of another class (ties count half). It does not depend on a decision threshold, so it
  measures how well the predicted probabilities separate the class.
- **J**: Youden's informedness of the predicted classes, $J = \mathrm{TPR} - \mathrm{FPR}$ (the
  recall of the class minus the fraction of the other classes' segments that are predicted as it).

A predictor that ignores the image (e.g. one that always predicts the class or one that draws
classes at their proportions) has $\mathrm{AUROC} = 0.5$ and $J = 0$ for every class, and a perfect
predictor has $1$ and $1$. Both measures depend only on how the predictions are distributed within
the class and within the other classes, not on the proportion $p$ of the class. F1 does depend on
it: a predictor that ignores the image has an F1 between $p$ (drawing classes at their proportions)
and $2p/(1+p)$ (always predicting the class), so F1 is high for a common class and low for a rare
one without any skill.

The two measures differ where the predicted classes miss what the probabilities know: a high AUROC
with $J \approx 0$ means that the probabilities rank the class well, but another class usually has
a higher probability, so the class is rarely predicted. A low AUROC means that the model does not
separate the class, and $\mathrm{AUROC} < 0.5$ that it gives the class lower probabilities on its
own segments than on the others, which can indicate that the labels mean something other than what
the model learned. For hard predictions without invalid predictions, $\mathrm{AUROC} = (1 + J)/2$
(an invalid prediction gets the probability $1/C$, not $0$ or $1$).

Because the other classes are pooled, a class confused mainly with one specific class can still have
a high AUROC; the **Mostly as** column identifies that class. In binary (two-class) attributes, both
classes share the same AUROC and $J$. Invalid predictions are treated as in the score tables, and
estimates for classes with few labeled segments are noisy.
"""


_SPLIT_USE_MARKDOWN = """
Metric values on a split that a model used do not reflect held-out performance. The tables mark
methods whose models used the shown split:

- **trained on the split**: the models were fitted to its labels.
- **early stopping on the split**: the split was used to choose when to stop training or which
  checkpoint to keep, so the scores are optimistic.
- **training splits unknown**: the models may have been trained on the split.
"""


def check_described_settings(settings: ScoringSettings) -> None:
    """Check that the text describes how the settings score invalid attribute predictions,
    missing attributes and missing segments.

    Raises:
        ValueError: If it does not.
    """
    described = ("first_class", "invalid", "invalid")
    actual = (settings.null_policy, settings.missing_attribute_policy,
              settings.missing_segment_policy)
    if actual != described:
        raise ValueError(f"The methodology text describes the null, missing attribute and missing"
                         f" segment policies {described}, not {actual}.")


def make_methodology_sections(settings: ScoringSettings, dataset_names: T.Sequence[str],
                              shown_metrics: ShownMetrics) -> list[MethodologySection]:
    """Make the sections of the Methodology page.

    Args:
        dataset_names: The configured datasets, whose reference windows the text gives.
        shown_metrics: The metrics whose descriptions the text lists, and the main metric.

    Raises:
        ValueError: See `check_described_settings`.
    """
    check_described_settings(settings)
    return [
        MethodologySection("methods", "Models and methods", _METHODS_MARKDOWN),
        MethodologySection(EVALUATION_SETS_SECTION, "Evaluation sets",
                           _make_evaluation_sets_markdown(dataset_names)),
        MethodologySection("attributes", "Attributes and invalid predictions",
                           _make_attributes_markdown()),
        MethodologySection(METRICS_SECTION, "Metrics",
                           _make_metrics_markdown(shown_metrics)),
        MethodologySection(INTERVALS_SECTION, "Confidence intervals",
                           _make_intervals_markdown(settings)),
        MethodologySection(COMPARISONS_SECTION, "Comparing methods",
                           _make_comparisons_markdown(settings, shown_metrics.main_name)),
        MethodologySection(CLASS_DISCRIMINATION_SECTION, "How well a class is told apart",
                           _CLASS_DISCRIMINATION_MARKDOWN),
        MethodologySection("split-use", "Splits that a model used", _SPLIT_USE_MARKDOWN),
    ]
