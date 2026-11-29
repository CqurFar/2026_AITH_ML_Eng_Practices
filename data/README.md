# Данные

## Источник

- [Kaggle — Humpback Whale Identification](https://www.kaggle.com/competitions/humpback-whale-identification/data)

## data-v1: raw data

```text
data/raw/humpback-whale-identification/
├── train.csv              # Image, Id
├── sample_submission.csv  # Image, Id
├── train/                 # 25361 [jpeg]
└── test/                  # 7960 [jpeg]
```

- **Признаки:** изображения в формате RGB
- **Таргет:** `Id` — идентификатор китов.
- **`new_whale`:** неизвестный кит.

## data-v2: processed data

```text
data/processed/humpback-whale-identification/
├── audit_report.json
├── image_metadata.parquet
├── duplicate_groups.json
├── class_to_index.json
├── splits_manifest.json
└── train/
    ├── preprocessing.json
    └── *.npy                   # 25361 HWC uint8 256×512
```
