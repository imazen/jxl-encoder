# auto-resample monotonicity analysis — benchmarks/auto_resample_monotonicity_2026-09-05.tsv

## 1. self-check: 360 auto rows — 360 ≡ res2 twin (libjxl rule ON), 0 ≡ full-res row (one regime), 0 match neither

## 2. default ladder (full below d=10, whatever `auto` encodes at d>=10): byte/quality monotonicity

| image | class | e | bytes(9.9) | bytes(10) | Δbytes@switch | byte↑ steps | bfly(9.9) | bfly(10) | ssim2(9.9) | ssim2(10) | quality↑ steps (bfly/ssim2) |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1001682 | photo | 5 | 8343 | 8786 | +5.3% | 1 | 7.25 | 7.16 | 23.7 | 26.3 | 4/1 |
| 1001682 | photo | 8 | 6420 | 7974 | +24.2% | 1 | 7.72 | 7.56 | 15.0 | 24.1 | 3/1 |
| 1028637 | photo | 5 | 8850 | 10250 | +15.8% | 1 | 7.69 | 10.33 | 25.6 | 33.7 | 5/1 |
| 1028637 | photo | 8 | 7161 | 9148 | +27.7% | 1 | 8.16 | 11.06 | 10.9 | 32.1 | 4/1 |
| 1029604 | photo | 5 | 11512 | 13834 | +20.2% | 1 | 7.69 | 8.29 | 44.8 | 43.6 | 1/0 |
| 1029604 | photo | 8 | 9701 | 12512 | +29.0% | 1 | 8.83 | 8.49 | 36.3 | 41.5 | 5/1 |
| 106399 | photo | 5 | 10028 | 9992 | -0.4% | 0 | 8.66 | 15.19 | 47.2 | 40.2 | 5/0 |
| 106399 | photo | 8 | 7755 | 9243 | +19.2% | 1 | 7.85 | 15.78 | 37.2 | 37.7 | 5/1 |
| 1080721 | photo | 5 | 8364 | 9974 | +19.2% | 1 | 8.25 | 15.85 | 47.6 | 49.1 | 6/2 |
| 1080721 | photo | 8 | 6430 | 8765 | +36.3% | 1 | 8.25 | 15.07 | 34.9 | 45.8 | 6/1 |
| 1082342 | photo | 5 | 12201 | 13372 | +9.6% | 1 | 8.45 | 8.24 | 46.5 | 44.5 | 2/0 |
| 1082342 | photo | 8 | 10012 | 12553 | +25.4% | 1 | 7.85 | 9.32 | 40.9 | 42.9 | 3/1 |
| 1089930 | photo | 5 | 8027 | 8977 | +11.8% | 1 | 6.52 | 8.74 | 52.1 | 49.6 | 3/1 |
| 1089930 | photo | 8 | 6177 | 7909 | +28.0% | 1 | 8.48 | 7.77 | 43.4 | 47.7 | 4/2 |
| 110472 | photo | 5 | 9201 | 10349 | +12.5% | 1 | 7.32 | 7.68 | 44.0 | 45.7 | 3/1 |
| 110472 | photo | 8 | 7123 | 10576 | +48.5% | 1 | 7.62 | 8.06 | 35.6 | 45.3 | 3/1 |
| 7006_plots_line-00012-s2be0c08d_1024x1024 | lineart | 5 | 96309 | 62784 | -34.8% | 0 | 9.47 | 42.03 | 63.5 | -63.0 | 3/3 |
| 7006_plots_line-00012-s2be0c08d_1024x1024 | lineart | 8 | 84187 | 57638 | -31.5% | 0 | 9.63 | 43.39 | 51.7 | -63.2 | 2/2 |
| 7007_plots_line-00020-s1aac7045_1024x1024 | lineart | 5 | 136352 | 91393 | -33.0% | 0 | 9.34 | 39.99 | 42.9 | -50.0 | 4/2 |
| 7007_plots_line-00020-s1aac7045_1024x1024 | lineart | 8 | 116861 | 87100 | -25.5% | 0 | 10.51 | 39.07 | 30.7 | -50.0 | 5/0 |
| 7037_plots_chart-heatmap-01-corporate-1024sq-mpl_1024x1024 | lineart | 5 | 15359 | 17658 | +15.0% | 1 | 7.41 | 21.24 | 67.0 | 32.5 | 4/0 |
| 7037_plots_chart-heatmap-01-corporate-1024sq-mpl_1024x1024 | lineart | 8 | 18838 | 14025 | -25.5% | 2 | 7.81 | 21.92 | 67.8 | 30.9 | 4/3 |
| 8271_web-screenshots_archive-wayback-search_dpr1_page1_375x667 | web | 5 | 17345 | 11250 | -35.1% | 1 | 4.68 | 28.28 | 73.2 | 9.9 | 2/5 |
| 8271_web-screenshots_archive-wayback-search_dpr1_page1_375x667 | web | 8 | 16430 | 10085 | -38.6% | 2 | 4.57 | 26.95 | 69.8 | 10.7 | 2/2 |
| 8272_web-screenshots_archives-exhibits_dpr1_page1_375x667 | web | 5 | 11649 | 10763 | -7.6% | 0 | 7.54 | 12.33 | 52.2 | 30.9 | 3/0 |
| 8272_web-screenshots_archives-exhibits_dpr1_page1_375x667 | web | 8 | 9444 | 9539 | +1.0% | 1 | 8.01 | 11.08 | 42.0 | 30.0 | 3/0 |
| 8273_web-screenshots_archives-exhibits_dpr1_page2_375x667 | web | 5 | 13391 | 13285 | -0.8% | 0 | 7.09 | 17.28 | 53.4 | 27.5 | 5/0 |
| 8273_web-screenshots_archives-exhibits_dpr1_page2_375x667 | web | 8 | 10808 | 11401 | +5.5% | 1 | 8.37 | 15.62 | 44.8 | 25.4 | 4/0 |
| codec_wiki | screenshot | 5 | 12235 | 12213 | -0.2% | 1 | 6.79 | 10.60 | 75.2 | 69.2 | 4/1 |
| codec_wiki | screenshot | 8 | 17165 | 10936 | -36.3% | 3 | 7.83 | 11.19 | 79.7 | 67.9 | 6/5 |
| gmessages | screenshot | 5 | 5652 | 3653 | -35.4% | 2 | 4.58 | 8.40 | 86.2 | 65.3 | 5/3 |
| gmessages | screenshot | 8 | 4979 | 3159 | -36.6% | 3 | 3.25 | 8.32 | 84.2 | 61.7 | 4/3 |
| graph | screenshot | 5 | 12277 | 8342 | -32.1% | 1 | 3.84 | 11.67 | 74.7 | 25.8 | 6/4 |
| graph | screenshot | 8 | 12205 | 7074 | -42.0% | 1 | 3.87 | 12.27 | 58.9 | 25.6 | 3/2 |
| gui | screenshot | 5 | 14562 | 12463 | -14.4% | 0 | 3.41 | 8.86 | 76.0 | 69.4 | 4/0 |
| gui | screenshot | 8 | 13398 | 10885 | -18.8% | 0 | 3.83 | 9.29 | 74.9 | 65.8 | 5/3 |
| terminal | screenshot | 5 | 16943 | 23067 | +36.1% | 1 | 5.70 | 10.35 | 75.6 | 56.5 | 6/2 |
| terminal | screenshot | 8 | 18374 | 26225 | +42.7% | 3 | 4.43 | 10.51 | 73.9 | 56.0 | 4/4 |
| windows95 | screenshot | 5 | 24948 | 19684 | -21.1% | 0 | 5.47 | 32.49 | 60.9 | -48.7 | 4/1 |
| windows95 | screenshot | 8 | 24610 | 17767 | -27.8% | 0 | 4.39 | 30.63 | 63.0 | -48.7 | 6/2 |

### per class × effort

| class | e | n | bytes↑ at switch | any bytes↑ on ladder | mean Δbytes@switch | mean Δbfly@switch | mean Δssim2@switch |
|---|--:|--:|--:|--:|--:|--:|--:|
| lineart | 5 | 3 | 1/3 | 1/3 | -17.6% | +25.68 | -84.7 |
| lineart | 8 | 3 | 0/3 | 1/3 | -27.5% | +25.48 | -77.5 |
| photo | 5 | 8 | 7/8 | 7/8 | +11.8% | +2.46 | +0.2 |
| photo | 8 | 8 | 8/8 | 8/8 | +29.8% | +2.29 | +7.9 |
| screenshot | 5 | 6 | 1/6 | 4/6 | -11.2% | +8.77 | -35.2 |
| screenshot | 8 | 6 | 1/6 | 4/6 | -19.8% | +9.10 | -34.4 |
| web | 5 | 3 | 0/3 | 1/3 | -14.5% | +12.86 | -36.8 |
| web | 8 | 3 | 2/3 | 3/3 | -10.7% | +10.90 | -30.2 |

## 2b. within-regime non-monotonicity on the full-res ladder alone (quantiser noise, no switch)

| e | cells | bytes↑ steps / steps | max bytes↑ | bfly-improves steps / steps | max bfly improvement | ssim2-improves steps | max ssim2 improvement |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 5 | 20 | 6/260 | +0.8% | 62/260 | 2.50 | 22/260 | 8.3 |
| 8 | 20 | 6/260 | +2.5% | 53/260 | 3.58 | 24/260 | 22.4 |

## 3. matched-butteraugli comparison: bytes(2x at same bfly) / bytes(full) per ladder point

`inadm` = full-res quality at that d is finer than the 2x floor (bfly at t=0.5): 2x cannot reach it. d* = first d where 2x is cheaper at matched bfly.

| image | class | e | floor bfly | d=6 | d=8 | d=9 | d=9.5 | d=9.9 | d=10 | d=10.5 | d=11 | d=12 | d=13 | d=15 | d=17 | d=20 | d=25 | d* |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1001682 | photo | 5 | 5.27 | inadm | 1.48 | 1.34 | 1.66 | 1.04 | 1.43 | 1.38 | 1.23 | 1.23 | 1.21 | 1.10 | 1.09 | 1.29 | 1.03 | >25 |
| 1001682 | photo | 8 | 5.14 | 2.14 | 1.40 | 1.29 | 1.11 | 1.21 | 1.17 | 1.17 | 1.09 | 0.89 | 1.09 | 1.10 | 1.12 | 1.17 | 1.05 | 12.0 |
| 1028637 | photo | 5 | 9.72 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | 1.27 | inadm | 2.93 | 1.22 | 2.13 | 1.37 | >25 |
| 1028637 | photo | 8 | 9.88 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | 1.55 | 4.17 | 1.46 | 1.16 | 1.49 | 1.46 | >25 |
| 1029604 | photo | 5 | 6.20 | inadm | inadm | 1.70 | 1.68 | 1.38 | 1.44 | 1.21 | 1.23 | 1.43 | 1.45 | 1.63 | 1.14 | 1.26 | 1.09 | >25 |
| 1029604 | photo | 8 | 6.25 | inadm | 1.84 | 1.21 | 1.24 | 1.24 | 1.14 | 1.25 | 1.18 | 1.32 | 1.05 | 1.42 | 1.34 | 1.04 | 1.08 | >25 |
| 106399 | photo | 5 | 13.66 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | 3.57 | inadm | inadm | >25 |
| 106399 | photo | 8 | 13.94 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | 6.16 | 1.83 | >25 |
| 1080721 | photo | 5 | 14.06 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | 1.62 | >25 |
| 1080721 | photo | 8 | 14.19 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | 2.02 | 1.18 | >25 |
| 1082342 | photo | 5 | 7.08 | inadm | inadm | inadm | inadm | 1.07 | 2.75 | 2.94 | 3.15 | 1.25 | 1.24 | 1.18 | 1.45 | 1.43 | 1.65 | >25 |
| 1082342 | photo | 8 | 7.33 | inadm | inadm | 2.93 | 2.79 | 3.14 | 3.10 | 1.23 | 1.27 | 1.32 | 1.15 | 1.28 | 0.86 | 1.02 | 1.00 | 17.0 |
| 1089930 | photo | 5 | 6.15 | inadm | inadm | 3.11 | inadm | 2.48 | 1.16 | 1.04 | 1.12 | 1.18 | 1.25 | 1.32 | 0.91 | 1.07 | 1.00 | 17.0 |
| 1089930 | photo | 8 | 6.18 | inadm | 1.68 | 0.98 | 1.04 | 1.08 | 1.07 | 1.14 | 1.14 | 1.23 | 1.06 | 1.12 | 1.03 | 0.97 | 0.88 | 9.0 |
| 110472 | photo | 5 | 7.22 | inadm | inadm | inadm | inadm | 3.22 | inadm | inadm | 3.34 | 1.89 | 1.96 | 1.25 | 1.04 | 0.98 | 0.94 | 20.0 |
| 110472 | photo | 8 | 7.52 | inadm | inadm | inadm | inadm | 4.05 | 2.37 | 1.54 | 1.57 | 1.52 | 1.54 | 1.69 | 1.09 | 1.07 | 0.92 | 25.0 |
| 7006_plots_line-00012-s2be0c08d_1024x1024 | lineart | 5 | 39.56 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | >25 |
| 7006_plots_line-00012-s2be0c08d_1024x1024 | lineart | 8 | 40.17 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | >25 |
| 7007_plots_line-00020-s1aac7045_1024x1024 | lineart | 5 | 36.52 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | >25 |
| 7007_plots_line-00020-s1aac7045_1024x1024 | lineart | 8 | 36.67 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | >25 |
| 7037_plots_chart-heatmap-01-corporate-1024sq-mpl_1024x1024 | lineart | 5 | 21.20 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | >25 |
| 7037_plots_chart-heatmap-01-corporate-1024sq-mpl_1024x1024 | lineart | 8 | 21.02 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | >25 |
| 8271_web-screenshots_archive-wayback-search_dpr1_page1_375x667 | web | 5 | 26.40 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | >25 |
| 8271_web-screenshots_archive-wayback-search_dpr1_page1_375x667 | web | 8 | 26.74 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | >25 |
| 8272_web-screenshots_archives-exhibits_dpr1_page1_375x667 | web | 5 | 10.40 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | 1.15 | 1.23 | 0.97 | 25.0 |
| 8272_web-screenshots_archives-exhibits_dpr1_page1_375x667 | web | 8 | 10.46 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | 1.77 | 1.49 | 1.28 | 1.25 | 0.92 | 0.95 | 20.0 |
| 8273_web-screenshots_archives-exhibits_dpr1_page2_375x667 | web | 5 | 15.23 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | >25 |
| 8273_web-screenshots_archives-exhibits_dpr1_page2_375x667 | web | 8 | 15.33 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | 1.51 | 1.97 | >25 |
| codec_wiki | screenshot | 5 | 9.65 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | 1.09 | 1.40 | 1.15 | 0.83 | 25.0 |
| codec_wiki | screenshot | 8 | 9.77 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | 1.21 | inadm | 2.02 | >25 |
| gmessages | screenshot | 5 | 7.87 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | 1.03 | >25 |
| gmessages | screenshot | 8 | 7.90 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | 1.50 | 1.19 | >25 |
| graph | screenshot | 5 | 11.13 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | >25 |
| graph | screenshot | 8 | 10.82 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | 1.92 | >25 |
| gui | screenshot | 5 | 8.34 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | 1.53 | >25 |
| gui | screenshot | 8 | 8.34 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | 1.16 | 1.07 | >25 |
| terminal | screenshot | 5 | 9.87 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | 1.48 | 1.39 | 1.12 | >25 |
| terminal | screenshot | 8 | 9.84 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | 1.55 | >25 |
| windows95 | screenshot | 5 | 29.59 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | >25 |
| windows95 | screenshot | 8 | 29.92 | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | inadm | >25 |

Spearman(floor bfly, d*) over all image×effort cells: 0.50  (d* = 99 where 2x never wins by d=25)

### d* distribution per class

- lineart: d*=>25: 6
- photo: d*=9: 1, d*=12: 1, d*=17: 2, d*=20: 1, d*=25: 1, d*=>25: 10
- screenshot: d*=25: 1, d*=>25: 11
- web: d*=20: 1, d*=25: 1, d*=>25: 4
