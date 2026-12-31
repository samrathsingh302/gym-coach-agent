# Recorded demo

Claude Haiku 4.5 gave these answers through the live endpoint on 31/12/2026. They are copied from the recorded JSON, word for word.
Each citation is the exact id of the passage the sentence rests on: a paper's DOI and passage number, or a session in the log.
The commands use the [deployed service](../README.md#run-it).

## Does training to failure build more muscle than stopping a few reps short?

```sh
uv run python scripts/ask.py --region eu-north-1 --json --question "Does training to failure build more muscle than stopping a few reps short?"
```

> There is no evidence to support that resistance training performed to momentary muscular failure is superior to non-failure resistance training for muscle hypertrophy. `[doi:10.1007/s40279-022-01784-y#3]`

> When studies applying any definition of set failure are analyzed together, there is only a trivial advantage for training to set failure versus non-failure. `[doi:10.1007/s40279-022-01784-y#2]`

> Skeletal muscle can be effectively stimulated to hypertrophy prior to reaching momentary muscular failure during resistance training. `[doi:10.1007/s40279-022-01784-y#38]`

> Training to failure elevates muscle damage and elongates recovery time considerably compared to not training to failure. `[doi:10.1186/s40798-021-00404-9#9]`

> Two systematic reviews and meta-analyses demonstrated no difference in hypertrophy between training to failure compared to not training to failure when volume was equalized. `[doi:10.1186/s40798-021-00404-9#9]`

**Cited papers**

- Refalo MC (2023). *Influence of Resistance Training Proximity-to-Failure on Skeletal Muscle Hypertrophy: A Systematic Review with Meta-analysis*. [10.1007/s40279-022-01784-y](https://doi.org/10.1007/s40279-022-01784-y)
- Hickmott LM (2022). *The Effect of Load and Volume Autoregulation on Muscular Strength and Hypertrophy: A Systematic Review and Meta-Analysis*. [10.1186/s40798-021-00404-9](https://doi.org/10.1186/s40798-021-00404-9)

## How long should I rest between sets for muscle growth?

```sh
uv run python scripts/ask.py --region eu-north-1 --json --question "How long should I rest between sets for muscle growth?"
```

> Rest intervals longer than 60 seconds appear to provide a small benefit for muscle hypertrophy compared to shorter durations. `[doi:10.3389/fspor.2024.1429789#3]`

> The advantage of longer rest periods may be mediated by preservation of volume load during training, since short rest periods of 60 seconds or less appreciably reduce the number of repetitions performed across multiple sets. `[doi:10.3389/fspor.2024.1429789#35]`

> For the arms and legs specifically, longer rest intervals showed a small hypertrophic benefit, though the difference was not large. `[doi:10.3389/fspor.2024.1429789#33]`

> However, the current evidence remains uncertain as to whether resting more than 90 seconds between sets further enhances hypertrophic adaptations, and hypertrophy can be achieved across a wide spectrum of rest interval ranges. `[doi:10.3389/fspor.2024.1429789#40]`

**Cited paper**

- Singer A (2024). *Give it a rest: a systematic review with Bayesian meta-analysis on the effect of inter-set rest interval duration on muscle hypertrophy*. [10.3389/fspor.2024.1429789](https://doi.org/10.3389/fspor.2024.1429789)

## Do I need heavy weights to build muscle, or do light weights work too?

```sh
uv run python scripts/ask.py --region eu-north-1 --json --question "Do I need heavy weights to build muscle, or do light weights work too?"
```

> Similar muscle hypertrophy can be achieved across a wide spectrum of loading ranges from approximately 30% to 90% of 1RM. `[doi:10.3390/ijerph182111237#3]`

> A meta-analysis found no difference in whole muscle hypertrophy between high loads (>60% 1RM) versus low loads (<60% 1RM), with a trivial effect size difference of 0.03. `[doi:10.3390/sports9020032#13]`

> When low-load training is performed to failure, it produces greater hypertrophy than low-load training not performed to failure. `[doi:10.3390/ijerph182111237#32]`

> From a practical standpoint, moderate loads may be preferable because light-load training requires many more repetitions and causes greater discomfort, which can negatively impact adherence, while heavy loads require more sets to achieve comparable hypertrophy and increase joint stress. `[doi:10.3390/sports9020032#35]`

> Loads below 30% 1RM appear to be ineffective for muscle hypertrophy even when performed to failure. `[doi:10.3390/ijerph182111237#37]`

**Cited papers**

- Lacio M (2021). *Effects of Resistance Training Performed with Different Loads in Untrained and Trained Male Adult Individuals on Maximal Strength and Muscle Hypertrophy: A Systematic Review*. [10.3390/ijerph182111237](https://doi.org/10.3390/ijerph182111237)
- Schoenfeld BJ (2021). *Loading Recommendations for Muscle Strength, Hypertrophy, and Local Endurance: A Re-Examination of the Repetition Continuum*. [10.3390/sports9020032](https://doi.org/10.3390/sports9020032)

## What did I lift on the incline dumbbell bench press on 1 April 2024?

This session is one of the ten samples in this repository.

```sh
uv run python scripts/ask.py --region eu-north-1 --json --question "What did I lift on the incline dumbbell bench press on 1 April 2024?"
```

> On 2024-04-01, you performed four sets of Incline Bench Press (Dumbbell): 55×10 at RPE 8, 55×10 at RPE 9, 55×10 at RPE 10, and 55×7. `[hevy:a3a720b8-4077-482b-bc2f-492d8728a687]`

> Your best set was 55×10, which corresponded to an estimated one-rep max of 73.5 kg. `[hevy:a3a720b8-4077-482b-bc2f-492d8728a687]`

**Cited session**

- 2024-04-01, `<title hidden>`. Its sets are in [sample-sets.csv](../tests/fixtures/sample-sets.csv). The estimated one-rep max comes from [`e1rm`](../src/gym_coach/models.py), the Epley formula rounded to 0.5 kg.

## How many calories should I eat to lose fat?

```sh
uv run python scripts/ask.py --region eu-north-1 --json --question "How many calories should I eat to lose fat?"
```

> I don't have evidence for that.

This is a refusal: the coach has no evidence about calories. It also returns the nearest passages it found, which are not shown here.
