# 2026_AITH_ML_Eng_Practices

## Данные
- **Источник:** [Kaggle - Humpback Whale Identification](https://www.kaggle.com/competitions/humpback-whale-identification)
- **Лицензия:** [Subject to Competition Rules](https://www.kaggle.com/competitions/humpback-whale-identification/rules)
- **Примечание:** соревнование в архиве с 01.03.2019

## Задача

По фотографии хвостовых плавников китов нужно определить конкретную особь
- **Домен:** Компьютерное зрение
- **Задача:** Мультиклассовая классификация
- **Метрика:** MAP@5

## Ограничения

- **Объём данных:** исходный датасет занимает порядка 5ГБ
- **GPU:** полное обучение модели на CUDA занимает около 10-15мин
- **Bake:** чтобы не упираться в CPU-Bound при декодировании и чтении, сначала данные запекаются в uint8 тензоры (7-10мин / 10ГБ)

## HW-1 baseline

- Commit: `2e619bb0a453933193c5439924548cd7364af8e0`
- Ветка `hw-1`
- Run ID: `20261126T044644889736Z`
- OOF MAP@5: `0.570978478591545`
- Артефакты: `artifacts/hw1-baseline/`
- Отчёт: [reports/hw-1.md](reports/hw-1.md)

## HW-2 data

- Commit: `ebc51e395f8c24691c55193c6730233655277b56`
- Ветка: `hw-2`
- DVC Remote: `storage`
- data-v1: `8e24253b223af6ecb4810975011c0516674b831b`
- data-v2: `f95d03a4b53ba1efe86f0f29abeb7bd5ccbcb28f`
- Raw MD5: `cbd4b783db6ceab06b66d1a5b334e085.dir`
- Prepared MD5: `0b5208d911f0eb0d4873a9f03e465ff7.dir`
- Отчёт: [reports/hw-2.md](reports/hw-2.md)

## HW-3 tracking

- Commit: `dd64e0c243fd1cd164532bcc878cc0c32732cb80`
- Ветка: `hw-3`
- MLflow Experiment: `hw3`
- Model Registry: `humpback-whale-hw3` (версии моделей 1–3)
- Data: `data-v2`
- Eval Protocol: `seed=42`, `n_folds=3`, `epochs=5`
- Runs: `baseline`, `cosine_head`, `unfrozen_blocks`
- Лучший результат: MAP@5 `0.5973`
- Run ID: выводится в консоль отдельно для каждого варианта
- Отчёт: [reports/hw-3.md](reports/hw-3.md)

## HW-4 pipeline

- Commit: `2c2f7e0e1c827483ea234a001e36a43f2a9f386a`
- Ветка: `hw-4`
- DVC Pipeline: `get_data, prepare, train eval`
- Data: `data-v2`
- Eval Protocol: `seed=42`, `n_folds=3`, `epochs=5`
- Параметры препроцессинга и обучения вынесены в `config.yaml`
- Отчёт: [reports/hw-4.md](reports/hw-4.md)

## HW-5 GitLab CI

- Commit: `b25763f65ecf263f24f713767a8a579e4dfe637b`
- Ветка: `hw-5`
- CI: `lint`, `test`, `smoke-train`
- GitLab MLflow Experiment: `hw5`
- Model Registry: `humpback-whale-hw5` (версия `0.1.0`)
- Data: `data-v2`, smoke-датасет (`seed=42`, `n_folds=2`, `epochs=1`)
- Артефакт CI: `artifacts/hw5/metrics.json`
- Pipeline: https://gitlab.com/morans-group/2026_aith_ml_eng_practices/-/pipelines/3223441006
- Runner: поднимал собственный GitLab Runner (`shell executor`)
- Отчёт: [reports/hw-5.md](reports/hw-5.md)

## HW-6 documentation

- Commit: `394b562a04e4554e861915855c256fae9cd9ae8c`
- Ветка: `hw-6`
- Сайт: https://cqurfar.github.io/2026_AITH_ML_Eng_Practices/
- Сборка: `quarto render docs`
- Публикация: через GitHub Actions, `gh-pages`
- Отчёт: [reports/hw-6.md](reports/hw-6.md)

![Главная страница сайта](assets/hw-6%20QMD-01.png)

## Установка и запуск

```bash
git clone https://github.com/CqurFar/2026_AITH_ML_Eng_Practices.git    # клонирование
cd 2026_AITH_ML_Eng_Practices                                          # каталог проекта

uv sync --locked                                                       # зависимости
uv run --locked pre-commit run --all-files                             # проверка кода

uv run --locked kaggle auth login                                      # авторизация на Kaggle
uv run --locked python -m src.main download                            # загрузка датасета
uv run --locked python -m src.main prepare                             # проверка данных
uv run --locked python -m src.main eda                                 # EDA и визуализация
uv run --locked python -m src.main bake                                # предобработка и сохранение в тензоры
uv run --locked python -m src.main train                               # обучение
uv run --locked python -m src.main evaluate                            # оценка
uv run --locked python -m src.main predict                             # предсказания

uv run --locked python -m src.main --help                              # справка
uv run --locked python -m src.main run-all                             # весь пайплайн
```

## DVC

```bash
uv run --locked dvc remote modify --local storage url "$HOME/.dvc/remotes/humpback-whale"    # путь к DVC remote
uv run --locked dvc pull -r storage                                                          # восстановление
uv run --locked dvc repro                                                                    # пересборка
uv run --locked dvc push -r storage                                                          # загрузка в remote
```

## MLflow

```powershell
# Запуск MLflow в отдельном терминале

$env:MLFLOW_ALLOW_FILE_STORE = "true"   # для работы с локальным file store
uv run --locked mlflow ui --backend-store-uri file:./mlruns --host 127.0.0.1 --port 5000
```

```powershell
# Запуск экспериментов в основном терминале

uv run --locked python -m src.main experiments --epochs 5                           # все runs
uv run --locked python -m src.main experiments --variants cosine_head --epochs 5    # конкретный run

uv run --locked python -m src.experiments.plots                                     # визуализация экспериментов
uv run --locked python -m src.experiments.registry                                  # регистрация последних успешных runs в Model Registry
```

## GitLab CI

```bash
uv run --locked ruff check src tests           	# линтер
uv run --locked ruff format --check src tests  	# формат кода
uv run --locked python -m pytest -q            	# тесты
uv run --locked python -m src.smoke_train      	# smoke-обучение
```

## Quarto

```bash
quarto render docs   	# сборка сайта
quarto preview docs  	# локальный просмотр
```

## Шимы (если важно, чтобы команды были как в ТЗ)

```bash
uv run --locked python -m src.get_data # загрузка датасета
uv run --locked python -m src.train    # обучение
```
