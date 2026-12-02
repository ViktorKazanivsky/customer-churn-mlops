# Customer Churn MLOps

## Мета
Прогнозування відтоку клієнтів телеком-компанії (бінарна класифікація).

## Дані
Telco Customer Churn (Kaggle): https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Завантажити CSV, перейменувати на `churn.csv` і покласти в `data/raw/`.

## Структура
- `data/raw` — сирі дані
- `data/processed` — підготовлені дані
- `src` — код
- `models` — збережені моделі (не комітяться в Git)
- `reports` — метрики
- `notebooks` — експерименти
- `tests` — тести

## Встановлення
```
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Запуск навчання
```
python src/train.py
```

## Результати (LogisticRegression)
| Метрика | Значення |
|---|---|
| Accuracy | 0.807 |
| Precision | 0.658 |
| Recall | 0.567 |
| F1 | 0.609 |
| ROC-AUC | 0.842 |


## Валідація та версіонування даних
```
python src/validate_data.py
python src/version_data.py
python src/train.py
```
- `validate_data.py` перевіряє дані за схемою `configs/data_schema.yaml`. Статус **passed** означає, що дані коректні, **failed** — що знайдено помилки, і навчання запускати не можна.
- Звіт валідації: `reports/data_validation_report.json`.
- Версія датасету: `data/processed/churn_v1.csv`, метадані: `churn_v1_metadata.json`.
- Модель навчається на версії даних **v1**.

## Висновок
Базова модель має добру загальну якість (ROC-AUC 0.84), але виявляє лише 57% клієнтів, що йдуть. Вона є точкою відліку для подальших покращень.

## Відстеження експериментів (MLflow)

Запуск MLflow UI (в окремому терміналі):
```
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```
Відкрити: http://127.0.0.1:5000 (режим **Model training**).

Навчання з логуванням в MLflow:
```
python src/train.py --model-type logistic_regression
python src/train.py --model-type random_forest
```

- Runs, параметри, метрики та Model Registry зберігаються в `mlflow.db`, артефакти — у папці `mlruns/` (обидва не комітяться в Git).
- Кожен запуск реєструє нову версію моделі `CustomerChurnClassifier`.
- Model Registry: у MLflow UI → **Model registry** → `CustomerChurnClassifier`. Найкраща версія позначена alias `champion`.
- Обґрунтування вибору моделі: `reports/model_selection.md`.


## Інференс-сервіс

Локальний запуск API:

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Запуск через Docker:

```powershell
docker build -t customer-churn-api .
docker run -p 8000:8000 customer-churn-api
```

Документація API доступна за адресою `http://127.0.0.1:8000/docs`.

## Обмеження

Препроцесинг (`pd.get_dummies`) виконується над одним запитом, тому ознаки вирівнюються під колонки навчання через `reindex`. Препроцесинг не збережено як окремий артефакт.




## CI/CD

Проєкт використовує GitHub Actions workflow `MLOps CI`.

Pipeline виконує:
- встановлення залежностей;
- перевірку Python-коду;
- тести;
- валідацію даних;
- створення версії датасету;
- smoke training;
- Docker build.

![MLOps CI](https://github.com/ViktorKazanivsky/customer-churn-mlops/actions/workflows/mlops-ci.yml/badge.svg)





## Monitoring and retraining

API логує inference-запити в `logs/predictions.jsonl`.

Drift detection запускається командою:

```powershell
python src/detect_drift.py
```

Звіт зберігається у `reports/drift_report.json`.

Політика перенавчання описана у `reports/retraining_policy.md`.