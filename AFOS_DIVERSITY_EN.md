# Diversity in AFOS search and proposed improvements

[日本語版](AFOS_DIVERSITY_JA.md) · [Five-seed performance comparison](ADAPTIVE_RESULTS_EN.md) · [Adaptive probability implementation](ADAPTIVE_SEARCH_EN.md)

**After three generations without a new best fitness, only 6 of 654 adaptive crossover offspring (0.92%) introduced a new expression.** In 73 of the 109 transitions following stagnation, all six selected parents had the same expression. Single-point crossover between identical chromosomes preserves the same genes. The first two experiments should test selecting distinct parents and reallocating some crossover slots to mutation.

## 1. Experimental conditions and measures

The fixed and adaptive AFOS runs used CIFAR-10 and seeds 0–4. Each run evaluated 30 candidates over 40 generations, giving 1,200 evaluations per seed and 12,000 across both methods. Each candidate trained for up to 15 epochs. Fitness was validation accuracy divided by validation loss. Mean best fitness across seeds was 1.50546 for fixed search and 1.50223 for adaptive search.

- **Fixed search** used 80% crossover and 20% mutation.
- **Adaptive search** compared the best fitness observed so far with the best observed three generations earlier within the same seed. With zero improvement, crossover and mutation probabilities were 100% and 80%. At 1% improvement or more, they were 80% and 20%. Intermediate gains used linear interpolation. The first calculation after generation 4 determined the rates for generation 5.
- **Stagnation** means that best-so-far fitness did not increase over three generations. We evaluated this condition after generations 4–39, giving 180 decisions per method, and counted the offspring produced in the following generation. For fixed search we applied the same criterion retrospectively. Consecutive decisions can cover overlapping periods of stagnation.

### Measuring diversity and novelty

Population diversity is the number of distinct expressions in a generation divided by 30. Parent diversity is the number of distinct expressions among the six highest-fitness candidates divided by six. We also measured novelty against the search history.

| Measure | Definition |
|---|---|
| Novelty rate | Fraction of candidates produced by an operator whose expression appeared for the first time in that run. Within a generation, only the first occurrence counts. |
| Parent match rate | Fraction of crossover offspring matching any of the six selected parents, including parents outside the specific mating pair. |
| Novel and completed | Number of first occurrences with training status `completed`. This measures how many new candidates completed training on their first evaluation. |

We compared the logged `activation_expression` strings. Distinct strings can represent mathematically equivalent expressions or functions with similar output curves. The initial population contributes to the history. Operator counts cover the 195 transitions producing generations 2–40 per method.

## 2. Observations

### Duplication among selected parents

| Measure | Fixed | Adaptive |
|---|---:|---:|
| Mean distinct expressions per seed (1,200 evaluations) | 792.6 | 757.8 |
| Mean distinct expressions per generation (30 candidates) | 22.25 | 20.90 |
| Mean distinct expressions among the top six | 2.35 | 2.05 |
| Mean parent diversity | 39.15% | 34.10% |
| Transitions with a single expression among all six parents | 78/195 (40.00%) | 99/195 (50.77%) |
| Mean parent diversity at stagnation | 28.86% | 23.55% |
| Transitions with a single parent expression at stagnation | 44/82 | 73/109 |

Adaptive runs averaged 20.90 distinct expressions per generation, but only 2.05 among the parents eligible for crossover. With at least 17 random candidates per generation, the population can retain substantial diversity while the mating pool contains repeated copies of one expression.

### Novelty by operator

| Method | Operator | Generated | First occurrences | Novelty rate | Novel and completed |
|---|---|---:|---:|---:|---:|
| Fixed | Crossover | 918 | 91 | 9.91% | 65 |
| Adaptive | Crossover | 1,086 | 76 | 7.00% | 44 |
| Fixed | Mutation | 45 | 44 | 97.78% | 19 |
| Adaptive | Mutation | 108 | 106 | 98.15% | 43 |
| Fixed | Random generation | 3,717 | 3,678 | 98.95% | 923 |
| Adaptive | Random generation | 3,486 | 3,457 | 99.17% | 834 |

Adaptive search produced 168 more crossover offspring and 15 fewer new crossover expressions. The parent match rate was 796/918 (86.71%) for fixed search and 1,003/1,086 (92.36%) for adaptive search. Mutation frequently produced novel expressions, but only 43 of 106 new adaptive mutants completed training on their first evaluation. Both novelty and training outcomes matter when assessing an operator.

### Crossover following stagnation

| Seed | Distinct expressions per run (fixed / adaptive) | Fixed crossover, new / generated | Adaptive crossover, new / generated | Adaptive transitions with one parent expression / stagnation decisions |
|---|---:|---:|---:|---:|
| 0 | 802 / 754 | 6 / 76 | 0 / 162 | 22 / 27 |
| 1 | 788 / 767 | 7 / 70 | 0 / 96 | 16 / 16 |
| 2 | 785 / 746 | 2 / 80 | 2 / 138 | 15 / 23 |
| 3 | 784 / 757 | 0 / 62 | 2 / 120 | 13 / 20 |
| 4 | 804 / 765 | 0 / 72 | 2 / 138 | 7 / 23 |

After stagnation, crossover novelty was 15/360 (4.17%) for fixed search and 6/654 (0.92%) for adaptive search. All 648 remaining adaptive crossover offspring matched a selected parent. Adaptive mutation produced 83 new expressions among 85 offspring (97.65%). Of these first occurrences, 33 completed training, compared with two for crossover.

The two methods encountered stagnation at different times and with different parent pools. Repeated evaluations of the same expression can also reveal training variability. These five paired runs motivate a controlled test of whether reducing duplication improves best fitness.

## 3. Proposed experiments and hypotheses

The following configurations are starting points for experiments. Each change should be evaluated separately before combining operators.

### 3.1 Offspring allocation and improvement criteria

The first experiment would retain six parents and at least 17 random candidates while moving two crossover slots to mutation. With an 80% mutation probability during stagnation, C1 would triple the expected number of mutants.

| Condition | Maximum crossover offspring | Maximum mutants | Minimum random candidates | Expected mutants at stagnation |
|---|---:|---:|---:|---:|
| Current | 6 | 1 | 17 | 0.8 |
| C1 (first test) | 4 | 3 | 17 | 2.4 |
| C2 | 2 | 5 | 17 | 4.0 |
| C3 | 6 | 4 | 14 | 3.2 |

C3 tests the effect of allocating random slots to mutation. In a separate experiment, vary the improvement target across 0.5%, 1%, 2%, and 3% with a three-generation window. Then hold the target at 1% and compare windows of 2, 3, 5, and 7 generations. At zero improvement, every positive target gives the maximum probabilities, so threshold tuning alone leaves the duplicate-parent issue unresolved.

### 3.2 Selection, crossover, and mutation

The current adaptive method uses the three-generation improvement in best-so-far fitness to adjust crossover probability between 80% and 100% and mutation probability between 20% and 80%. The fixed and adaptive runs use the same parent selection rule, crossover operator, and number of genes changed per mutation. [Adaptive settings](paper_parameters_adaptive.json#L13-L28) · [Probability calculation](paper_afos/adaptive.py#L57-L76)

| Component | Current implementation | Proposed change | What to measure |
|---|---|---|---|
| [Parent selection](paper_afos/search.py#L87-L92) | Copy the six highest-fitness individuals from the current population of 30 into the next generation. Multiple individuals can carry the same expression. | Select up to six distinct expressions in descending fitness order. Fill missing slots randomly. If fewer than two distinct parents remain, use random generation for crossover slots as well. | Parent duplication and fitness when lower-ranked parents enter the mating pool |
| [Single-point crossover](paper_afos/search.py#L63-L76) | Draw two of the top six individuals for each of three crossover trials. Parents may have identical expressions. A cut at position zero swaps entire chromosomes. Each successful trial accepts both offspring, including duplicates. | Choose parents with distinct expressions and a valid nonzero cut. Retry offspring that match a selected parent or an accepted child. After five unsuccessful attempts per slot, fill it randomly. | Crossover novelty, retry counts, and fallback frequency |
| [Subtree crossover](paper_afos/search.py#L35-L45) | AFOS represents expressions as trees. The current crossover operator cuts the chromosome at one position and exchanges the suffixes. | In a separate experiment, exchange subexpressions while preserving the allowed tree shapes and unary and binary operator constraints. | Number of valid new candidates within the same search space |
| [Mutation](paper_afos/search.py#L79-L84) | Draw one individual from the full population of 30 and perform one probability check. A successful trial changes one gene and adds one offspring regardless of stagnation duration. | After 0–2 consecutive generations without a new best, change one gene. After 3–4, change two distinct genes. After five or more, replace a subtree. Separately test a one-time partial restart when a plateau reaches ten generations, retaining the best candidates. | Evaluations until the next improvement and training completion rate |

For example, if all six selected parents carry the same chromosome during stagnation, 100% crossover produces six offspring with that same chromosome. A separate mutation trial adds one offspring with 80% probability. Random generation fills the remaining 17 or 18 slots. [Next-generation construction](paper_afos/search.py#L93-L110)

### 3.3 Combining parent diversity and fitness improvement

Classify the top six as low diversity when they contain at most two distinct expressions and high diversity when they contain three or more. Measure diversity **before** removing duplicates. This policy favors mutation when similar parents dominate during stagnation and crossover when distinct parents are available. Each cell shows crossover / mutation probabilities.

| Three-generation improvement | High diversity | Low diversity |
|---|---:|---:|
| At least 1% | 80% / 20% | 60% / 40% |
| Above 0% and below 1% | 90% / 50% | 45% / 70% |
| 0% | 100% / 60% | 30% / 100% |

The intermediate row uses the midpoint of each column’s endpoint probabilities. The first three transitions use 80% / 20%.

## 4. Evaluation plan

1. **Isolate each change.** Use fixed search and the current adaptive method as controls. Test C1 and distinct-parent selection separately first. Then evaluate crossover, mutation, the comparison window, and the improvement target individually.
2. **Compare combined policies.** Combine changes that performed well. Hold the operators and allocation constant while comparing control based on fitness improvement alone with control that also uses parent diversity.
3. **Confirm performance.** Keep five seeds and 1,200 evaluations per seed for each condition. Primary outcomes are the best validation fitness per seed and the mean paired difference. Confirm the selected configuration on additional seeds, then retrain the selected expressions under matched conditions to evaluate test performance.

Secondary outcomes include mean population fitness, validation accuracy and loss, evaluations to first reach fitness 1.45, the number of runs that never reach it, parent and population diversity, novelty by operator, and the nonfinite rate. Measure recovery from the first stagnation decision in each episode until the next best-fitness update. Report episodes that remain unresolved at the end of search.

## Reproducing the counts

Use the [run directory mapping](ADAPTIVE_RESULTS_EN.md#data-sources-relative-to-the-experiment-workspace) and read each `results/evaluation_results_seed_<seed>.csv` in evaluation order. Following the [population construction code](paper_afos/search.py#L87-L110), split the 30 rows of generation `g+1` into retained parents, crossover offspring, mutants, and random candidates using the counts recorded for generation `g` in `results/generation_history.csv`. This ordering identifies the source of each candidate. For fixed runs, compute stagnation from the running maximum of the generation-level `best_score`.
