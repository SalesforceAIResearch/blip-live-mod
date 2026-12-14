# Reference results

We report scores as percentages. ProactiveVideoQA uses GPT-4.1 judgments.

## MM-ProBench

| Model | Input | Gaze F1 | Reach F1 | Mean F1 |
|---|---|---:|---:|---:|
| ProMM | RGB | 32.25 | 39.32 | 35.79 |
| ProMM | Depth | 31.41 | 36.66 | 34.03 |
| ProMM | Gaze | 32.84 | 39.15 | 36.00 |
| ProMM | RGB + depth + gaze | 26.33 | 30.00 | 28.17 |
| BLIP-Live-MoD | Learned selection | 33.83 | 40.09 | 36.96 |

## StreamGaze

| Model | Input | GTA accuracy | OAA accuracy |
|---|---|---:|---:|
| ProMM | RGB | 63.14 | 56.07 |
| ProMM | Gaze | 63.23 | 53.00 |
| ProMM | RGB + gaze | 64.16 | 56.14 |
| BLIP-Live-MoD | Learned selection | 66.57 | 62.84 |

## ProactiveVideoQA-EGO

| Model | Input | PAUC (ω=0) | PAUC (ω=0.5) | PAUC (ω=1) |
|---|---|---:|---:|---:|
| ProMM | RGB | 36.21 | 40.33 | 44.44 |
| ProMM | Depth | 29.50 | 31.34 | 33.17 |
| ProMM | Gaze | 35.55 | 39.82 | 44.08 |
| ProMM | RGB + depth + gaze | 40.95 | 46.41 | 51.86 |
| BLIP-Live-MoD | Learned selection | 40.82 | 46.33 | 51.84 |

## ProactiveVideoQA-WEB

| Model | Input | PAUC (ω=0) | PAUC (ω=0.5) | PAUC (ω=1) |
|---|---|---:|---:|---:|
| ProMM | RGB | 34.99 | 38.61 | 42.23 |
| ProMM | Depth | 27.42 | 28.62 | 29.82 |
| ProMM | RGB + depth | 36.93 | 41.75 | 46.57 |
| BLIP-Live-MoD | Learned selection | 36.15 | 40.64 | 45.14 |

## OVO-Timing

| Model | Input | CRR P | CRR R | CRR F1 | REC P | REC R | REC F1 | SSR P | SSR R | SSR F1 | Mean F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ProMM | RGB | 30.70 | 37.50 | 33.76 | 46.35 | 34.21 | 39.36 | 21.52 | 42.50 | 28.57 | 33.90 |
| ProMM | Depth | 24.83 | 31.25 | 27.67 | 39.46 | 28.30 | 32.96 | 15.93 | 31.75 | 21.21 | 27.28 |
| ProMM | RGB + depth | 23.14 | 33.33 | 27.32 | 41.98 | 48.02 | 44.80 | 13.20 | 68.10 | 22.11 | 31.41 |
| BLIP-Live-MoD | Learned selection | 37.67 | 47.92 | 42.18 | 48.09 | 46.48 | 47.27 | 15.84 | 42.14 | 23.02 | 37.49 |

The saved OVO-Timing outputs give 46.3466% REC precision for ProMM RGB and 31.7460% SSR recall for ProMM depth. The manuscript displays 46.4% and 31.8%, respectively.
