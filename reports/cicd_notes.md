# CI/CD notes

## Поточний стан (CI)
Після кожного push у main GitHub Actions перевіряє синтаксис, запускає тести, валідацію даних, створення версії датасету, smoke training і збірку Docker-образу.

## Наступні кроки (CD)
- Публікація Docker-образу в registry (Docker Hub або GitHub Container Registry).
- Автоматичне оновлення staging-сервісу після успішного CI.
- Ручне approval перед розгортанням у production.
- Перевірка метрик (наприклад, recall) перед promotion нової моделі.