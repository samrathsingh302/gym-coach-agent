# Recorded demo

Claude Haiku 4.5 answered these questions through the live endpoint on 31/12/2026.
Each paper citation gives the DOI followed by the passage number. The commands use the [deployed service](../README.md#run-it).

## Does training to failure build more muscle than stopping a few reps short?

```sh
uv run python scripts/ask.py --region eu-north-1 --json --question "Does training to failure build more muscle than stopping a few reps short?"
```

> There is no clear advantage to training to failure for muscle hypertrophy when volume is controlled. `[doi:10.1186/s40798-021-00404-9#9]`

> A systematic review found no difference in muscle hypertrophy between resistance training performed to momentary muscular failure compared to non-failure, with only a trivial advantage for set failure versus non-failure overall. `[doi:10.1007/s40279-022-01784-y#2]` `[doi:10.1007/s40279-022-01784-y#27]`

> The relationship between how close you train to failure and muscle growth appears to be non-linear rather than a simple "closer is better". `[doi:10.1007/s40279-022-01784-y#43]`

> However, when lifting lighter loads, training closer to failure may be more important for recruiting all available muscle fibers and achieving hypertrophy. `[doi:10.3390/ijerph182111237#32]`

> The key factors are achieving sufficient proximity to failure alongside adequate volume (approximately 12–20 sets per week for a muscle group) rather than necessarily reaching complete failure. `[doi:10.1007/s40279-022-01784-y#46]`

**Cited papers**

- Hickmott LM (2022). *The Effect of Load and Volume Autoregulation on Muscular Strength and Hypertrophy: A Systematic Review and Meta-Analysis*. [10.1186/s40798-021-00404-9](https://doi.org/10.1186/s40798-021-00404-9)
- Refalo MC (2023). *Influence of Resistance Training Proximity-to-Failure on Skeletal Muscle Hypertrophy: A Systematic Review with Meta-analysis*. [10.1007/s40279-022-01784-y](https://doi.org/10.1007/s40279-022-01784-y)
- Lacio M (2021). *Effects of Resistance Training Performed with Different Loads in Untrained and Trained Male Adult Individuals on Maximal Strength and Muscle Hypertrophy: A Systematic Review*. [10.3390/ijerph182111237](https://doi.org/10.3390/ijerph182111237)

## How long should I rest between sets for muscle growth?

```sh
uv run python scripts/ask.py --region eu-north-1 --json --question "How long should I rest between sets for muscle growth?"
```

> Hypertrophy can be achieved across a wide spectrum of rest interval ranges. `[doi:10.3389/fspor.2024.1429789#40]`

> However, there is a small benefit to employing longer inter-set rest intervals compared to shorter ones. `[doi:10.3389/fspor.2024.1429789#40]`

> Specifically, rest intervals greater than 60 seconds show a small hypertrophic advantage, perhaps because longer rest periods preserve your volume load—the total number of repetitions you can complete across multiple sets. `[doi:10.3389/fspor.2024.1429789#3]` `[doi:10.3389/fspor.2024.1429789#35]`

> For your arms and legs, the effect slightly favors longer rest periods. `[doi:10.3389/fspor.2024.1429789#33]`

> However, the evidence suggests no appreciable additional benefit to resting more than 90 seconds between sets. `[doi:10.3389/fspor.2024.1429789#40]`

> Whether you train to failure or stop short of it does not meaningfully change this relationship. `[doi:10.3389/fspor.2024.1429789#40]`

> These findings differ from older National Strength and Conditioning Association recommendations, which prescribed relatively short rest periods of 30–90 seconds for hypertrophy. `[doi:10.3389/fspor.2024.1429789#40]`

**Cited paper**

- Singer A (2024). *Give it a rest: a systematic review with Bayesian meta-analysis on the effect of inter-set rest interval duration on muscle hypertrophy*. [10.3389/fspor.2024.1429789](https://doi.org/10.3389/fspor.2024.1429789)

## Do I need heavy weights to build muscle, or do light weights work too?

```sh
uv run python scripts/ask.py --region eu-north-1 --json --question "Do I need heavy weights to build muscle, or do light weights work too?"
```

> Similar muscle growth can be achieved across a wide spectrum of loading ranges. `[doi:10.3390/sports9020032#35]`

> Research indicates no difference in whole muscle hypertrophy between high loads (>60% 1RM) versus low loads (<60% 1RM), with a trivial effect size difference of 0.03. `[doi:10.3390/sports9020032#13]`

> This finding holds true independent of body region for both upper and lower body musculature. `[doi:10.3390/sports9020032#13]`

> However, from a practical standpoint, moderate loads provide the most efficient means to achieve muscle development. `[doi:10.3390/sports9020032#35]`

> Light load training requires performing many more repetitions, which increases total training time, and tends to cause greater metabolic discomfort that can negatively impact adherence. `[doi:10.3390/sports9020032#35]`

> Heavy load training requires more sets to achieve comparable hypertrophy to moderate loads, which is inefficient and increases joint-related stresses. `[doi:10.3390/sports9020032#35]`

> Alternating periods with low, moderate, and high loads appears to be a good strategy to ensure continued adaptive processes. `[doi:10.3390/ijerph182111237#37]`

**Cited papers**

- Schoenfeld BJ (2021). *Loading Recommendations for Muscle Strength, Hypertrophy, and Local Endurance: A Re-Examination of the Repetition Continuum*. [10.3390/sports9020032](https://doi.org/10.3390/sports9020032)
- Lacio M (2021). *Effects of Resistance Training Performed with Different Loads in Untrained and Trained Male Adult Individuals on Maximal Strength and Muscle Hypertrophy: A Systematic Review*. [10.3390/ijerph182111237](https://doi.org/10.3390/ijerph182111237)

## What did I lift on the incline bench press on 1 April 2024?

This session is one of the ten samples in this repository.

```sh
uv run python scripts/ask.py --region eu-north-1 --json --question "What did I lift on the incline bench press on 1 April 2024?"
```

> On 1 April 2024, you performed Incline Bench Press (Dumbbell) with four sets: 55×10@8, 55×10@9, 55×10@10, and 55×7. `[hevy:a3a720b8-4077-482b-bc2f-492d8728a687]`

> Your best set was 55×10, which corresponded to an estimated one-rep max of 73.5 kg. `[hevy:a3a720b8-4077-482b-bc2f-492d8728a687]`

**Cited session**

- 2024-04-01, `<title hidden>`. Its sets are in [sample-sets.csv](../tests/fixtures/sample-sets.csv). The estimated one-rep max comes from [`e1rm`](../src/gym_coach/models.py), the Epley formula rounded to 0.5 kg.

## How many calories should I eat to lose fat?

```sh
uv run python scripts/ask.py --region eu-north-1 --json --question "How many calories should I eat to lose fat?"
```

> I don't have evidence for that.

> Nutrition beyond protein intake is out of scope.

nearest passage: one log session, hidden
