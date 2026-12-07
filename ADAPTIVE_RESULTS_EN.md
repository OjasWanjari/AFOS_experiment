# AFOS with fixed and adaptive probabilities across seeds 0–4

[日本語版](ADAPTIVE_RESULTS_JA.md)

Adaptive search achieved higher best fitness on two of five seeds (0 and 4). Mean best fitness was 1.50546 with fixed probabilities and 1.50223 with adaptive probabilities (−0.21%). Fixed search achieved higher peak validation accuracy on four seeds and tied on seed 4.

Each method evaluated 30 candidates per generation for 40 generations on CIFAR-10 (1,200 evaluations per seed, 6,000 per method). Each candidate trained for up to 15 epochs and was evaluated on 5,000 validation examples (split seed 1234). All performance metrics below come from search-stage validation. Means weight each seed equally. Differences are adaptive minus fixed, calculated before rounding.

## Candidates with the highest fitness

Fitness is validation accuracy (as a fraction) divided by validation loss. For each method and seed, the two tables report metrics for the same maximum-fitness evaluation. Accuracy differences are in percentage points. Lower loss is better.

| Seed | Fixed Fitness | Adaptive Fitness | Δ |
| --- | --- | --- | --- |
| 0 | 1.47982 | 1.48864 | +0.00882 |
| 1 | 1.55913 | 1.54164 | -0.01750 |
| 2 | 1.48509 | 1.45205 | -0.03303 |
| 3 | 1.51598 | 1.50526 | -0.01073 |
| 4 | 1.48730 | 1.52356 | +0.03626 |
| Mean | 1.50546 | 1.50223 | -0.00323 |

| Seed | Fixed Accuracy (%) | Adaptive Accuracy (%) | Δ | Fixed Loss | Adaptive Loss | Δ |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 81.20 | 81.60 | +0.40 | 0.54872 | 0.54815 | -0.00056 |
| 1 | 82.36 | 82.16 | -0.20 | 0.52824 | 0.53294 | +0.00470 |
| 2 | 81.50 | 80.88 | -0.62 | 0.54879 | 0.55700 | +0.00822 |
| 3 | 81.86 | 81.78 | -0.08 | 0.53998 | 0.54330 | +0.00332 |
| 4 | 81.46 | 81.72 | +0.26 | 0.54770 | 0.53637 | -0.01133 |
| Mean | 81.676 | 81.628 | -0.048 | 0.54269 | 0.54355 | +0.00087 |

## Best observed value for each metric

Peak accuracy and minimum loss are selected independently from completed evaluations. On seed 4, both methods reached 81.94% accuracy, while minimum loss fell from 0.54691 with fixed probabilities to 0.53637 with adaptive probabilities.

| Seed | Fixed peak accuracy (%) | Adaptive peak accuracy (%) | Δ | Fixed min loss | Adaptive min loss | Δ |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 81.68 | 81.60 | -0.08 | 0.54872 | 0.54815 | -0.00056 |
| 1 | 82.50 | 82.16 | -0.34 | 0.52824 | 0.53294 | +0.00470 |
| 2 | 81.72 | 81.30 | -0.42 | 0.54879 | 0.55700 | +0.00822 |
| 3 | 81.86 | 81.78 | -0.08 | 0.53998 | 0.54330 | +0.00332 |
| 4 | 81.94 | 81.94 | 0.00 | 0.54691 | 0.53637 | -0.01053 |
| Mean | 81.940 | 81.756 | -0.184 | 0.54253 | 0.54355 | +0.00103 |

## Winning expressions and when their scores were recorded

| Seed | Fixed expression | Adaptive expression | Adaptive generation | Adaptive evaluation |
| --- | --- | --- | --- | --- |
| 0 | `(sigmoid(x)*erf(sin(x)))` | `(erf(x)*erf(sigmoid(x)))` | 12 | 331 |
| 1 | `(erf(x)*sigmoid(sinh(x)))` | `(erf(x)*sigmoid(sinh(x)))` | 33 | 966 |
| 2 | `(sigmoid(x)*erf(sinh(x)))` | `((tanh(x)*erf(cos(x)))*exp(min(x,0)))` | 38 | 1122 |
| 3 | `(atan(x)*sigmoid(sinh(x)))` | `(atan(x)*sigmoid(sinh(x)))` | 35 | 1021 |
| 4 | `(sigmoid(x)*erf(erf(x)))` | `(sigmoid(x)*erf(erf(x)))` | 22 | 632 |

Evaluation numbers start at 1 and identify when the winning score was recorded. The same expression may have appeared earlier. The table gives the five-seed mean of the best fitness reached by each evaluation budget.

| Evaluations per seed | Fixed | Adaptive |
| --- | --- | --- |
| 300 | 1.36891 | 1.36254 |
| 600 | 1.42803 | 1.41824 |
| 900 | 1.48718 | 1.48629 |
| 1200 | 1.50546 | 1.50223 |

![Left panel shows adaptive best-so-far fitness by evaluation. Right panel compares final best fitness for each paired seed. ](analysis/adaptive_fitness/all_seeds_fitness.png)

## Convergence speed by seed

Both methods reached a fitness of 1.45 on all five seeds. The first evaluation to reach that threshold averaged 598.2 for fixed search and 607.8 for adaptive search. Adaptive search reached it 189 evaluations earlier on seed 0 and 31 earlier on seed 4. Fixed search reached it 262 evaluations earlier on seed 2 and 6 earlier on seed 3. The methods tied on seed 1.

Each cell lists **fixed / adaptive**. The threshold columns give the first evaluation at which best-so-far fitness was at least the indicated value. A dash means the run did not reach that threshold within 1,200 evaluations. The last column gives the first evaluation to attain each run’s own final best, a target that varies across runs.

| Seed | Fitness 1.40 | Fitness 1.45 | Fitness 1.50 | Own final best |
|---|---:|---:|---:|---:|
| 0 | 511 / 301 | 520 / 331 | — / — | 934 / 331 |
| 1 | 716 / 716 | 716 / 716 | 782 / 878 | 1,081 / 966 |
| 2 | 185 / 157 | 730 / 992 | — / — | 730 / 1,122 |
| 3 | 593 / 607 | 632 / 638 | 1,181 / 1,021 | 1,181 / 1,021 |
| 4 | 181 / 325 | 393 / 362 | — / 632 | 638 / 632 |

![Best-so-far fitness by evaluation for each paired seed. The dotted line marks 1.45, and each dot marks the first evaluation at the final best.](analysis/adaptive_fitness/convergence_fixed_vs_adaptive_by_seed.png)

- **Seed 0.** Adaptive search exceeded the fixed run’s final best at evaluation 331. Its best fitness then stayed at that value for the rest of the run.
- **Seed 1.** Both reached 1.45 at evaluation 716. Fixed search reached 1.50 another 96 evaluations sooner than adaptive search and achieved a higher final best.
- **Seed 2.** Adaptive search reached 1.40 first by 28 evaluations. Fixed search reached 1.45 first by 262 evaluations and achieved a higher final best.
- **Seed 3.** Adaptive search reached 1.50 first by 160 evaluations. Fixed search later reached 1.51598 at evaluation 1,181, exceeding the adaptive run’s final best of 1.50526.
- **Seed 4.** Fixed search reached 1.40 first. Adaptive search exceeded the fixed run’s final best at evaluation 362 and surpassed 1.50 at evaluation 632.

## Probability settings and resulting population counts

Fixed search uses 80% crossover and 20% mutation. Adaptive search starts with the same settings for the first three transitions. After that, the relative improvement in best-so-far fitness over three generations sets the probabilities for the next generation. Zero improvement sets crossover/mutation to 100%/80%, improvement of at least 1% sets them to 80%/20%, and intermediate gains are linearly interpolated.

| Seed | Warm-up | Gain = 0% | 0% < gain < 1% | Gain ≥ 1% |
| --- | --- | --- | --- | --- |
| 0 | 3 | 27 | 1 | 8 |
| 1 | 3 | 16 | 4 | 16 |
| 2 | 3 | 23 | 5 | 8 |
| 3 | 3 | 20 | 4 | 12 |
| 4 | 3 | 23 | 2 | 11 |
| Total | 15 | 109 | 16 | 55 |

Of 180 transitions after warm-up, 109 (60.6%) used maximum probabilities, 16 (8.9%) used intermediate settings, and 55 (30.6%) used the original settings. Across the 5,850 adaptive population slots in generations 2–40, 1,170 were retained parents, 1,086 crossover offspring, 108 mutation offspring, and 3,486 random individuals. Mutation probability governs an operator attempt. Mutation offspring occupied 1.85% of those slots.

## Evaluation outcomes and interpretation

| Evaluation outcome | Fixed | Adaptive |
| --- | --- | --- |
| completed | 3032 | 3140 |
| nonfinite | 2318 | 2265 |
| early_stopped | 650 | 595 |

Training completed for 50.5% of fixed evaluations and 52.3% of adaptive evaluations. Adaptive runs yielded 108 more completed evaluations, while fixed runs had slightly higher mean best fitness and mean peak accuracy. On seed 0, evaluation scores and candidate sequences diverged before the first probability change despite identical initial populations. These five paired runs describe observed search outcomes. They do not isolate the causal effect of adaptation or establish test performance after retraining.

## Data sources (relative to the experiment workspace)

Adaptive runs are under `adaptive_afos_result/`, and fixed runs under `paper_full_results/`. Per-seed metrics come from the corresponding `results/evaluation_results_seed_<seed>.csv`. Adaptive transition and population counts come from `results/generation_history.csv`.

| Seed | Fixed | Adaptive |
| --- | --- | --- |
| 0 | `paper_full_seeds0` | `adaptive_fitness_seed0/adaptive_fitness_01` |
| 1 | `paper_full_seeds1` | `adaptive_fitness_seed01` |
| 2 | `paper_full_seeds2` | `adaptive_fitness_seed02` |
| 3 | `paper_full_seeds3 and 4` | `adaptive_fitness_seed03` |
| 4 | `paper_full_seeds4` | `adaptive_fitness_seed04` |
