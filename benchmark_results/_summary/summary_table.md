# BRACIS-2026 - Resultados Consolidados (Jetson Orin Nano Super, MAXN_SUPER 25W)

| task                     | config          |   model_size_mb |   lat_mean_ms |   lat_p95_ms |   fps |   accuracy_top1 |   f1_macro |   energy_per_inference_mJ |   fps_per_watt |   power_W |
|:-------------------------|:----------------|----------------:|--------------:|-------------:|------:|----------------:|-----------:|--------------------------:|---------------:|----------:|
| cnn_kan_interpretability | fp16_trt        |            4.18 |         3.335 |        3.431 | 299.9 |            97.6 |      0.977 |                    18.955 |           52.8 |      5.68 |
| cnn_kan_interpretability | fp32_cpu        |            4.18 |         6.126 |        6.359 | 163.2 |            97.6 |      0.977 |                    42.425 |           23.6 |      6.92 |
| cnn_kan_interpretability | fp32_cuda       |            4.18 |         5.896 |        7.224 | 169.6 |            97.6 |      0.977 |                    34.755 |           28.8 |      5.9  |
| cnn_kan_interpretability | int8_trt        |            2.49 |         4.686 |        5.571 | 213.4 |            78.6 |      0.786 |                    25.734 |           38.9 |      5.49 |
| cnn_kan_interpretability | trt_engine_fp16 |            5.05 |         5.799 |        6.269 | 172.4 |            97.6 |      0.977 |                    32.033 |           31.2 |      5.52 |
| cnn_kan_interpretability | trt_engine_int8 |            3.85 |         8.418 |        8.57  | 118.8 |            78.5 |      0.787 |                    46.881 |           21.3 |      5.57 |
| cnn_kan_kd               | fp16_trt        |            1.47 |         3.47  |        3.529 | 288.2 |            94.7 |      0.946 |                    19.383 |           51.6 |      5.59 |
| cnn_kan_kd               | fp32_cpu        |            1.47 |         5.256 |        5.609 | 190.2 |            94.7 |      0.946 |                    34.811 |           28.7 |      6.62 |
| cnn_kan_kd               | fp32_cuda       |            1.47 |         7.206 |        7.971 | 138.8 |            94.8 |      0.947 |                    42.051 |           23.8 |      5.84 |
| cnn_kan_kd               | trt_engine_fp16 |            3.53 |         7.046 |        7.261 | 141.9 |            94.7 |      0.946 |                    39.82  |           25.1 |      5.65 |
| cnn_kan_kd               | trt_engine_int8 |            3.25 |         7.258 |        7.306 | 137.8 |            41.2 |      0.39  |                    41.603 |           24   |      5.73 |
| cnn_optimized            | fp16_cuda       |            0.4  |         3.032 |        3.13  | 329.8 |            93.7 |      0.935 |                    16.731 |           59.8 |      5.52 |
| cnn_optimized            | fp16_trt        |            0.78 |         1.174 |        1.224 | 851.5 |            93.7 |      0.935 |                     7.35  |          136.1 |      6.26 |
| cnn_optimized            | fp32_cpu        |            0.78 |         3.107 |        3.696 | 321.8 |            93.7 |      0.935 |                    19.769 |           50.6 |      6.36 |
| cnn_optimized            | fp32_cuda       |            0.78 |         2.974 |        3.026 | 336.2 |            93.7 |      0.935 |                    16.997 |           58.8 |      5.72 |
| cnn_optimized            | int8_trt        |            0.43 |         1.356 |        1.444 | 737.5 |            81.1 |      0.803 |                     7.357 |          135.9 |      5.43 |
| cnn_optimized            | trt_engine_fp16 |            0.92 |         3.225 |        3.485 | 310.1 |            93.7 |      0.935 |                    18.166 |           55   |      5.63 |
| cnn_optimized            | trt_engine_int8 |            0.72 |         3.295 |        3.332 | 303.5 |            81.1 |      0.803 |                    18.347 |           54.5 |      5.57 |
| cnn_original             | fp16_cuda       |            4.27 |         2.291 |        2.402 | 436.5 |           nan   |    nan     |                    12.627 |           79.2 |      5.51 |
| cnn_original             | fp16_trt        |            4.27 |         1.116 |        1.167 | 895.9 |           nan   |    nan     |                     6.079 |          164.5 |      5.45 |
| cnn_original             | fp32_cpu        |            4.27 |         2.028 |        2.174 | 493.1 |           nan   |    nan     |                    12.2   |           82   |      6.02 |
| cnn_original             | fp32_cuda       |            4.27 |         2.277 |        2.362 | 439.1 |           nan   |    nan     |                    12.528 |           79.8 |      5.5  |
| cnn_original             | trt_engine_fp16 |            4.53 |         2.754 |        3.252 | 363.1 |           nan   |    nan     |                    15.158 |           66   |      5.5  |
| cnn_original             | trt_engine_int8 |            4.54 |         2.627 |        3.32  | 380.7 |           nan   |    nan     |                    14.41  |           69.4 |      5.49 |
| mobilenet_v3_kan         | fp16_trt        |            4.15 |         3.324 |        3.381 | 300.9 |            97.2 |      0.971 |                    18.963 |           52.7 |      5.71 |
| mobilenet_v3_kan         | fp32_cpu        |            4.15 |         6.295 |        6.758 | 158.9 |            97.2 |      0.971 |                    43.596 |           22.9 |      6.93 |
| mobilenet_v3_kan         | fp32_cuda       |            4.15 |         6.295 |        7.542 | 158.9 |            97.2 |      0.971 |                    37.523 |           26.7 |      5.96 |
| mobilenet_v3_kan         | int8_trt        |            2.44 |         4.821 |        5.501 | 207.4 |            50.2 |      0.49  |                    26.355 |           37.9 |      5.47 |
| mobilenet_v3_kan         | trt_engine_fp16 |            5.02 |         5.646 |        6.16  | 177.1 |            97.2 |      0.971 |                    31.582 |           31.7 |      5.59 |
| mobilenet_v3_kan         | trt_engine_int8 |            3.78 |         7.886 |        8.031 | 126.8 |            51.9 |      0.509 |                    44.406 |           22.5 |      5.63 |
| mobilenet_v3_standard    | fp16_cuda       |            2.05 |         5.54  |        6.823 | 180.5 |            99.6 |      0.996 |                    33.122 |           30.2 |      5.98 |
| mobilenet_v3_standard    | fp16_trt        |            3.97 |         3.809 |        3.872 | 262.6 |            99.6 |      0.996 |                    21.382 |           46.8 |      5.61 |
| mobilenet_v3_standard    | fp32_cpu        |            3.97 |        10.11  |       11.347 |  98.9 |            99.6 |      0.996 |                    77.849 |           12.8 |      7.7  |
| mobilenet_v3_standard    | fp32_cuda       |            3.97 |         5.628 |        7.633 | 177.7 |            99.6 |      0.996 |                    34.568 |           28.9 |      6.14 |
| mobilenet_v3_standard    | int8_trt        |            2.25 |         4.398 |        6.707 | 227.4 |            12.4 |      0.092 |                    24.927 |           40.1 |      5.67 |
| mobilenet_v3_standard    | trt_engine_fp16 |            4.08 |         6.478 |        6.87  | 154.4 |            99.6 |      0.996 |                    36.699 |           27.2 |      5.67 |
| mobilenet_v3_standard    | trt_engine_int8 |            3.65 |        10.07  |       10.669 |  99.3 |            13   |      0.098 |                    56.677 |           17.6 |      5.63 |

## Coluna explicada

- **lat_mean_ms / lat_p95_ms**: latencia media e P95 (ms)
- **fps**: throughput (1000 / lat_mean_ms)
- **accuracy_top1**: acuracia Top-1 em 1000 amostras (%)
- **power_W**: potencia media VDD_IN (W) durante o benchmark
- **energy_per_inference_mJ**: power x latency = energia por inferencia
- **fps_per_watt**: eficiencia energetica (maior = melhor)
