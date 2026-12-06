# ДЗ 3. Трекинг экспериментов

## Что сделано

Провёл сравнение нескольких конфигов на `MobileNetV3-Small` и сохранил результаты экспериментов, параметры обучения и др. артефакты в MLflow.

1. **Подготовлены три варианта модели** в `src/experiments/variants.py`:
- `baseline` — текущая модель `MobileNetV3-Small`, линейная голова, 3 обучаемых блока backbone.
- `cosine_head` — cosine-классификатор, L2-нормализация признаков и весов, масштаб логитов `16`, без bias и margin.
- `unfrozen_blocks` — увеличено число обучаемых блоков backbone с 3 до 6.


2. Настроен MLflow Tracking (`src/experiments/`). Для каждого запуска сохраняются:
- **parameters:** параметры `TrainingConfig`, параметры протокола и сведения об окружении.
- **metrics:** `MAP@5`, `top-1 accuracy`, `top-5 recall`, метрики по группам `known`, `unseen_identity` и `new_whale`, итоговый threshold и loss по эпохам.
- **artifacts:** обученная модель (`model/model.pkl`), файл с метриками (`metrics/metrics.json`), манифест данных и разбиений (`data/splits_manifest.json`).
- **tags:** вариант эксперимента, версия и fingerprint данных, DVC MD5.
3. Добавлен Model Registry (`src/experiments/registry.py`). модель `humpback-whale-hw3` с версиями 1-3. У каждой описание и tags (метрики, data version, git commit).

У всех моделей были одинаковые данные и метод оценки. Между конфигами меняются только параметры.

---

## Сравнение экспериментов

Все три запуска выполнены на версии данных `data-v2` с `seed=42`, `n_folds=3` и бюджетом обучения 5 эпох. Использовались одинаковые разбиения; для каждого эксперимента менялся только параметр, указанный в описании варианта.


| Run | Изменения | MAP@5 | Top-1 | Top-5 recall | Known MAP@5 | Unseen identity MAP@5 | New whale MAP@5 | Threshold |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | — | **0.5973** | **0.5421** | **0.7589** | **0.2369** | **0.7853** | 0.8387 | 0.248 |
| `cosine_head` | Cosine head, scale = 16 | 0.5770 | 0.5183 | 0.7552 | 0.2360 | 0.7038 | **0.8790** | 0.043 |
| `unfrozen_blocks` | 6 обучаемых блоков вместо 3 | 0.5850 | 0.5276 | 0.7559 | 0.2312 | 0.7677 | 0.8247 | 0.292 |

`threshold` — медиана порогов, откалиброванных отдельно на calibration-части каждого фолда.


**Выводы:** 
- baseline остаётся лучшим по MAP@5. 
- cosine_head улучшает `new_whale` (0.879 против 0.839), но теряет на `unseen_identity`.
- В unfrozen_blocks дополнительные обучаемые блоки прироста не дают.
- Нужно увеличить бюджет эпох и рассмотреть более тяжелый `ResNet` или стратегии с добавляем масок.

---

## Команды

```powershell
# Запуск MLflow UI
$env:MLFLOW_ALLOW_FILE_STORE = "true"
uv run mlflow ui --backend-store-uri file:./mlruns
# http://127.0.0.1:5000

# Повтор всех экспериментов
uv run python -m src.main experiments --epochs 5

# Только один эксперимент
uv run python -m src.main experiments --variants cosine_head --epochs 5

# Графики из MLflow-метрик
uv run python -m src.experiments.plots

# Версии в Model Registry
uv run python -m src.experiments.registry
```

---

## Скриншоты

![Console](../assets/hw-3%20Mlflow.png)
