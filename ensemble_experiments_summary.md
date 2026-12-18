# Ensemble Experiments — mean ± SE

SE = sample SD (ddof=1) / √n over seeds **42, 43, 44** unless noted.
Values transcribed from `Ensemble Experiments.pdf`.

## Batch size — Berka (MIA success rate)

| Setting | s42 | s43 | s44 | Mean ± SE |
| --- | ---: | ---: | ---: | --- |
| 2048 | 0.14 | 0.185 | 0.176 | 0.167 ± 0.0137477 (n=3) (PDF SE=0.013) |
| 4096 | 0.1795 | 0.19 | 0.2145 | 0.194667 ± 0.0103696 (n=3) (PDF SE=0.01) |
| 8192 | 0.1515 | 0.203 | 0.164 | 0.172833 ± 0.015509 (n=3) (PDF SE=0.016) |

## Batch size — Diabetes

| Setting | s42 | s43 | s44 | Mean ± SE |
| --- | ---: | ---: | ---: | --- |
| 2048 | 0.28266 | 0.278667 | 0.272667 | 0.277998 ± 0.00290415 (n=3) (PDF SE=0.002904) |
| 4096 | 0.281 | 0.282 | 0.261333 | 0.274778 ± 0.00672842 (n=3) (PDF SE=0.0067) |
| 8192 | 0.28666 | 0.244 | 0.278667 | 0.269776 ± 0.0130927 (n=3) (PDF SE=0.01309) |

## Training size — Berka

| Setting | s42 | s43 | s44 | Mean ± SE |
| --- | ---: | ---: | ---: | --- |
| 10k | 0.2265 | 0.2485 | 0.2455 | 0.240167 ± 0.00688799 (n=3) (PDF SE=0.0056) |
| 20k | 0.215 | 0.181 | 0.2073 | 0.2011 ± 0.0102929 (n=3) (PDF SE=0.0084) |

## Training size — Diabetes

| Setting | s42 | s43 | s44 | Mean ± SE |
| --- | ---: | ---: | ---: | --- |
| 1k | 0.322667 | 0.403333 | 0.370667 | 0.365556 ± 0.0234263 (n=3) (PDF SE=0.02343) |
| 5k | 0.346 | 0.301333 | 0.356 | 0.334444 ± 0.0168053 (n=3) (PDF SE=0.01681) |
| 10k | 0.281 | 0.282 | 0.261333 | 0.274778 ± 0.00672842 (n=3) (PDF SE=0.0067) |
| 15k | 0.194 | 0.173333 | 0.202 | 0.189778 ± 0.00854039 (n=3) (PDF SE=0.00854) |
| 20k | 0.181333 | 0.159333 | 0.172667 | 0.171111 ± 0.0063983 (n=3) (PDF SE=0.006398) |

## Distribution knowledge — Berka (3 runs)

| Condition | Non-IID mean ± SE | IID mean ± SE |
| --- | --- | --- |
| Disjoint Accounts | 19.7000 ± 0.4163 (PDF 19.7±0.4163) | 21.0000 ± 0.4933 (PDF 21±0.4933) |
| Disjoint Time Windows | 12.6000 ± 1.2490 (PDF 12.6±1.249) | 19.4667 ± 0.9563 (PDF 19.47±0.9563) |
| Noisy adversary (uniform) | 12.1667 ± 1.1724 (PDF 12.17±1.172) | 19.6667 ± 1.4111 (PDF 19.67±1.411) |
| Same marginal (statistics synthesis) | 17.4000 ± 0.8505 (PDF 17.4±0.8505) | 18.3667 ± 0.5239 (PDF 18.37±0.5239) |

## Distribution knowledge — Diabetes (3 runs, %)

- **Statistics-based synthesis (Non-IID):** 27.7300 ± 0.7139 (PDF 27.73 ± 0.7139)
- **Statistics-based synthesis (IID):** 26.6400 ± 0.4466 (PDF 26.64 ± 0.4466)
- **Noisy adversary (Non-IID):** 14.8833 ± 1.7410 (PDF 14.88 ± 1.741)
- **Noisy adversary (IID):** 26.9767 ± 0.0233 (PDF 26.97 ± 0.0233)

## Max SE (recalculated)

1. **Diabetes noisy Non-IID** — SE = 1.74104
2. **Berka IID / Noisy adversary (uniform)** — SE = 1.41107

