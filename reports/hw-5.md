# ДЗ 5. GitLab CI

## Что сделано

Настроен GitLab CI (`.gitlab-ci.yml`) для автоматических проверок и smoke-обучения:

- `lint`: `ruff check src tests` и `ruff format --check src tests`
- `test`: `python -m pytest -q`
- `smoke-train`: `python -m src.smoke_train`

Jobs используют те же команды и `uv sync --locked`, что и локальный запуск

## Pipeline

```mermaid
flowchart LR
    L["lint<br/>ruff check + format"] --> T["test<br/>pytest"]
    T --> S["smoke<br/>smoke_train"]
```
- Ошибка любой проверки завершает job с ошибкой, зависимые jobs не запускаются, pipeline получает статус `failed`. После исправления pipeline проходит

## Smoke-обучение

- Для `smoke-train` берется небольшой синтетический датасет в формате как на Kaggle
- Шаги препроцессинга без изменений, обучение на `cpu`
- Поднят локальный GitLab Runner (`shell executor`)
- Он также проходит на `GitLab-hosted runner`

## GitLab MLflow и Model Registry

- `smoke-train` создаёт run в `hw5 experiment`
- params: `TrainingConfig` и окружение
- metrics: OOF-метрики и loss по эпохам
- artifacts: `model.pkl`, `metrics.json`, `oof.json`
связь с CI job по тэгу `gitlab.CI_JOB_ID`

Модель прописана в Model Registry: `humpback-whale-hw5`, версия `0.1.0`. Версия содержит:
- `model.pkl`, `metrics.json`, `oof.json`
- Описание датасета `humpback-whale-identification (data-v2 format)` 
- Метрики `MAP@5`
- Теги `gitlab.version=0.1.0`, `gitlab.CI_JOB_ID`.

`metrics.json` также сохраняется как CI artifact как `artifacts.zip`

```json
{
  "samples": 8,
  "map_at_5": 0.5,
  "top_1_accuracy": 0.25,
  "top_5_recall": 1.0,
  "unknown_first_rate": 0.0,
  "known_samples": 2,
  "known_map_at_5": 1.0,
  "unseen_identity_samples": 4,
  "unseen_identity_map_at_5": 0.3333333333333333,
  "new_whale_samples": 2,
  "new_whale_map_at_5": 0.3333333333333333
}
```

## Команды

```powershell
# Локальная проверка

git clone https://gitlab.com/morans-group/2026_aith_ml_eng_practices.git
cd 2026_aith_ml_eng_practices
git checkout hw-5
uv sync --locked

uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv run --locked python -m pytest -q
uv run --locked python -m src.smoke_train
```


```powershell
# Локальный Runner

$runner = "$env:USERPROFILE\gitlab-runner"
New-Item -ItemType Directory -Force $runner | Out-Null
Invoke-WebRequest "https://gitlab-runner-downloads.s3.amazonaws.com/latest/binaries/gitlab-runner-windows-amd64.exe" -OutFile "$runner\gitlab-runner.exe"

& "$runner\gitlab-runner.exe" register `
  --non-interactive `
  --url https://gitlab.com `
  --token "<project-runner-token>" `
  --executor shell `
  --description "local-windows-shell"

& "$runner\gitlab-runner.exe" run --config "$env:USERPROFILE\.gitlab-runner\config.toml"
```

## Ссылки

- Pipeline: https://gitlab.com/morans-group/2026_aith_ml_eng_practices/-/pipelines/3223441006
- Model experiments: https://gitlab.com/morans-group/2026_aith_ml_eng_practices/-/ml/experiments
- Model registry: https://gitlab.com/morans-group/2026_aith_ml_eng_practices/-/ml/models

## Скриншоты

![Console](../assets/hw-5%20GitLab%20CI.png)
