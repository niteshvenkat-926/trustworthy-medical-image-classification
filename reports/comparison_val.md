# Validation comparison: Baseline CNN vs ResNet18 (fine-tuned)

Validation images: 1712. Baseline accuracy 0.9801, ResNet18 accuracy 0.9877.

Accuracy difference (ResNet18 minus baseline): +0.0076, 95% paired bootstrap CI [+0.0018, +0.0140].
Paired errors: 22 images fixed by ResNet18, 9 regressed, 12 wrong under both models. Exact McNemar p = 0.0294.

## Per-class results (F1 change threshold ±0.01)

| Class | Support | Baseline F1 | ResNet18 F1 | ΔF1 | ΔRecall | Status | Fixed | Regressed |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| basophil | 122 | 0.9798 | 0.9959 | +0.0161 | +0.0000 | improved | 1 | 1 |
| eosinophil | 312 | 0.9984 | 1.0000 | +0.0016 | +0.0032 | similar | 1 | 0 |
| erythroblast | 155 | 0.9684 | 0.9903 | +0.0219 | +0.0000 | improved | 1 | 1 |
| immature granulocytes | 290 | 0.9525 | 0.9740 | +0.0215 | +0.0345 | improved | 14 | 4 |
| lymphocyte | 122 | 0.9918 | 0.9799 | -0.0119 | +0.0082 | worsened | 1 | 0 |
| monocyte | 143 | 0.9895 | 0.9792 | -0.0104 | -0.0070 | worsened | 0 | 1 |
| neutrophil | 333 | 0.9715 | 0.9819 | +0.0104 | +0.0060 | improved | 4 | 2 |
| platelet | 235 | 0.9979 | 1.0000 | +0.0021 | +0.0000 | similar | 0 | 0 |

## Largest confusion-matrix changes (ResNet18 minus baseline)

- true immature granulocytes → predicted neutrophil: -5
- true immature granulocytes → predicted erythroblast: -4
- true immature granulocytes → predicted basophil: -3
- true immature granulocytes → predicted monocyte: +2
- true monocyte → predicted lymphocyte: +2
- true neutrophil → predicted erythroblast: -2
- true basophil → predicted immature granulocytes: -1
- true basophil → predicted lymphocyte: +1
- true eosinophil → predicted basophil: -1
- true erythroblast → predicted lymphocyte: +1

## Caveat

Both checkpoints were selected on this validation split. These results are descriptive. Final claims require the test split in Stage 9.
