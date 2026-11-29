# ДЗ 2. Версионирование данных

## Что сделано

1. `src.get_data` — загружает датасет с Kaggle и сохраняет его как DVC output
2. `src.main prepare` — аудит, метаданные, группы дубликатов, карта классов, фолды и uint8 cache
3. Данные хранятся в DVC remote `storage`
4. Теги `data-v1` и `data-v2` фиксируют версии (raw / processed data)

`src.main prepare`:

- проверка .csv, набора файлов и читаемости изображений
- EXIF orientation, обязательное преобразование в RGB
- SHA-256 файлов и хэш декодированных пикселей с размерами изображения
- dHash и поиск дубликатов
- детерминированные folds: `seed=42`, `n_folds=3`
- билинейный resize с сохранением исходного ratio
- центрирование и padding до `256×512`
- сохранение в `uint8` тензоры без нормализации и аугментации

Случайные аугментации выполняются отдельно и не входят в DVC output.

## Pipeline

```mermaid
flowchart LR
    K["Kaggle"] --> G["get_data<br/>src/data/get_data.py"]
    G --> RAW[("data/raw/<br/>CSV · train/ · test/")]
    RAW --> A["Аудит<br/>CSV · файлы · SHA-256"]
    A --> M["Метаданные<br/>ориентация EXIF · RGB<br/>хэш пикселей · dHash"]
    M --> D["Дубликаты и folds<br/>seed=42 · 3 folds"]
    D --> B["Bake<br/>EXIF → RGB → resize → padding"]
    B --> PROC[("data/processed/<br/>метаданные · train/*.npy")]
```

## Команды

```bash
# Настройка хранилища
uv run --locked dvc remote modify --local storage url "<your-path>"
uv run --locked dvc remote list

# Проверка состояния проекта
uv run --locked dvc status
uv run --locked dvc status --cloud -r storage

# Получение данных из хранилища
uv run --locked dvc pull -r storage

# Запуск pipeline
uv run --locked dvc repro

# Загрузка результатов в хранилище
uv run --locked dvc push -r storage
```

## Скриншоты

![Console](../assets/hw-2%20Console.png)
