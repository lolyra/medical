# Cost accounting (E7), generated 2026-10-16T05:58:38+00:00, code src-110779d433

## Fine-tuning and Fisher-vector pipeline times (E0, seed 0, NVIDIA L4, fp32, batch 16)

| dataset | n_train | fine-tune s (20 ep) | img/s | GMM tokens | GMM fit s | FV encode s (train+val) | classifier s (20 ep) | test infer s (FV) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adrenalmnist3d | 1188 | 874 | 27 | 582120 | 29 | 12 | 12 | 2.9 |
| bloodmnist | 11959 | 1342 | 178 | 1470000 | 103 | 20 | 117 | 4.8 |
| breastmnist | 546 | 67 | 164 | 160524 | 7 | 1 | 7 | 0.3 |
| chestmnist | 78468 | 8617 | 182 | 1470000 | 187 | 119 | 766 | 29.8 |
| covidct | 425 | 94 | 90 | 124950 | 63 | 2 | 10 | 1.0 |
| dermamnist | 7007 | 787 | 178 | 1470000 | 199 | 11 | 69 | 3.0 |
| fracturemnist3d | 1027 | 765 | 27 | 503230 | 31 | 11 | 11 | 2.5 |
| isic2018 | 10015 | 1091 | 184 | 1470000 | 98 | 28 | 97 | 4.4 |
| nodulemnist3d | 1158 | 870 | 27 | 567420 | 31 | 13 | 12 | 3.1 |
| octmnist | 97477 | 10623 | 184 | 1470000 | 174 | 144 | 939 | 1.4 |
| organamnist | 34561 | 3843 | 180 | 1470000 | 117 | 54 | 336 | 23.9 |
| organcmnist | 12975 | 1438 | 180 | 1470000 | 231 | 20 | 127 | 11.6 |
| organmnist3d | 971 | 737 | 26 | 475790 | 23 | 11 | 10 | 5.9 |
| organsmnist | 13932 | 1551 | 180 | 1470000 | 158 | 22 | 135 | 12.1 |
| pathmnist | 89996 | 9957 | 181 | 1470000 | 65 | 143 | 875 | 10.4 |
| retinamnist | 1080 | 126 | 171 | 317520 | 25 | 2 | 11 | 0.6 |
| synapsemnist3d | 1230 | 925 | 27 | 602700 | 27 | 14 | 13 | 3.5 |
| tissuemnist | 165466 | 18206 | 182 | 1470000 | 106 | 253 | 1608 | 63.2 |
| vesselmnist3d | 1335 | 998 | 27 | 654150 | 74 | 15 | 14 | 3.7 |

## GMM fit seconds vs K and sample limit (E4, regime B, mean over datasets, 8 vCPU)

| K | 250 | 500 | 1000 | 2000 | 5000 | 10000 | all |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 4 (n=9) | 5 (n=8) | 7 (n=6) | 21 (n=2) | 26 (n=1) | 43 (n=1) | 16 (n=9) |
| 8 | 4 (n=9) | 7 (n=8) | 12 (n=6) | 16 (n=2) | 40 (n=1) | 75 (n=1) | 30 (n=9) |
| 16 | 10 (n=9) | 10 (n=8) | 22 (n=6) | 31 (n=2) | 69 (n=1) | 203 (n=1) | 44 (n=9) |
| 32 | 18 (n=9) | 24 (n=8) | 40 (n=6) | 85 (n=2) | 151 (n=1) | 614 (n=1) | 159 (n=9) |
| 64 | 33 (n=9) | 54 (n=8) | 120 (n=6) | 179 (n=2) | 655 (n=1) | 980 (n=1) | 298 (n=9) |

## GMM fit seconds vs K and sample limit (E4, regime A, mean over datasets, 8 vCPU)

| K | 250 | 500 | 1000 | 2000 | 5000 | 10000 | all |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 3 (n=8) | 6 (n=8) | 11 (n=6) | 18 (n=2) | 42 (n=1) | 90 (n=1) | 24 (n=8) |
| 8 | 5 (n=8) | 9 (n=8) | 17 (n=6) | 20 (n=2) | 79 (n=1) | 136 (n=1) | 34 (n=8) |
| 16 | 9 (n=8) | 17 (n=8) | 35 (n=6) | 40 (n=2) | 155 (n=1) | 130 (n=1) | 104 (n=8) |
| 32 | 15 (n=8) | 32 (n=8) | 61 (n=6) | 93 (n=2) | 138 (n=1) | 528 (n=1) | 161 (n=8) |
| 64 | 30 (n=8) | 67 (n=8) | 132 (n=6) | 183 (n=2) | 1685 (n=1) | 1942 (n=1) | 315 (n=8) |

## Inference cost, EfficientViT-B2 (fp32, NVIDIA L4): native GAP head vs Fisher-vector head

| input px | head | params (M) | GFLOPs/img | tokens T | ms/img (batch 1) | ms/img (batch 16) | peak GPU MB (batch 16) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 224 | gap | 21.8 | 1.60 | - | 16.87 | 1.15 | 391 |
| 224 | fv | 31.6 | nan | 294 | 20.71 | 1.29 | 391 |
| 448 | gap | 21.8 | 6.38 | - | 17.34 | 5.64 | 916 |
| 448 | fv | 31.6 | nan | 1176 | 25.27 | 6.59 | 917 |

## Other hybrid backbones (frozen feature extractors, 224 px, 3 channels)

| backbone | params (M) | GFLOPs/img | last-two-stage widths | FV dim (K=16) |
| --- | --- | --- | --- | --- |
| efficientvit_b2 | 21.8 | 1.60 | [192, 384] | 6160 |
| efficientformer_l1.snap_dist_in1k | 11.4 | 1.30 | [224, 448] | 7184 |
| maxvit_tiny_tf_224.in1k | 30.1 | 5.42 | [256, 512] | 8208 |

## Monte-Carlo KL divergence between two 192-d, K=16 GMMs (CPU, 8 vCPU)

| samples | seconds |
| --- | --- |
| 200000 | 2.1 |
| 1000000 | 10.7 |
