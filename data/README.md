# Данные

## Источник

- [Kaggle — Humpback Whale Identification](https://www.kaggle.com/competitions/humpback-whale-identification/data)

## data-v1: исходные данные

```text
data/raw/humpback-whale-identification/
├── train.csv              # Image, Id
├── sample_submission.csv  # Image, Id
├── train/                 # 25361 JPEG
└── test/                  # 7960 JPEG
```

- **Признаки:** изображения RGB.
- **Таргет:** `Id` — идентификатор китов.
- **`new_whale`:** неизвестный кит.

## data-v2: подготовленные данные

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

Подробное описание pipeline: [reports/hw-2.md](../reports/hw-2.md).

## Команды

```bash
uv sync --locked                                                                          # зависимости
uv run --locked dvc remote modify --local storage url "$HOME/.dvc/remotes/humpback-whale" # путь к DVC remote
uv run --locked dvc repro                                                                 # создание исходных и подготовленных данных
uv run --locked dvc push -r storage                                                       # загрузка данных в remote
uv run --locked dvc pull -r storage                                                       # восстановление данных из remote
uv run --locked dvc status                                                                # проверка состояния
```
