# ДЗ 4. Автоматизация ML-пайплайна

## Что сделано

Написан `DVC pipline` (`dvc.yaml`), который объединяет загрузку данных, подготовку, обучение и оценку
- `get_data` - загрузка датасета с Kaggle
- `prepare` - анализ данных, препроцессинг
- `train` - `3-fold CV` + `final refit`
- `evaluate` - метрики `OOF`

Параметры обучения вынесены в `config.yaml` и читаются `TrainingConfig`

## DAG

```mermaid
flowchart LR
    G["get_data<br/>Kaggle → data/raw"] --> P["prepare<br/>audit · folds · bake → data/processed"]
    P --> T["train<br/>3-fold CV + refit → ./artifacts/hw4"]
    T --> E["evaluate<br/>OOF metrics → eval.json"]
```

##  Конфиг

```yaml
training:
  data_dir: data/raw/humpback-whale-identification
  processed_dir: data/processed/humpback-whale-identification
  artifacts_dir: artifacts/hw1-baseline
  seed: 42
  n_folds: 3
  epochs: 5
  batch_size: 64
  num_workers: 8
  head_lr: 0.001
  backbone_lr: 0.0002
  weight_decay: 0.0001
  label_smoothing: 0.05
  grad_clip: 5.0
  dropout: 0.2
  unfrozen_blocks: 3
  pretrained: true
  pin_memory: true
  prefetch_factor: 4
  augment_on_device: true
```

## Метрики

- MAP@5 `0.5973`
- top-1 `0.5421`
- top-5 recall `0.7589`
- known `0.2369`
- unseen_identity `0.7853`
- new_whale `0.8387`

## Cache и пересчёт

Повторный `dvc repro` без изменений:

```text
Stage 'get_data' didn't change, skipping
Stage 'prepare' didn't change, skipping
Stage 'train' didn't change, skipping
Stage 'evaluate' didn't change, skipping
Data and pipelines are up to date.
```

## Команды

```powershell
# Граф пайплайна и список стадий

uv run --locked dvc dag
uv run --locked dvc stage list

# Проверка устаревших стадий и dry-run
uv run --locked dvc status
uv run --locked dvc repro --dry

# Пересчёт только устаревших стадий
uv run --locked dvc repro
```

## Скриншоты

![Console](../assets/hw-4%20DVC.png)
