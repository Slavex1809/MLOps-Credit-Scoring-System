# MLOps Кредитный Скоринг

Производственное решение для прогнозирования кредитного риска с полным MLOps-циклом.

## 🚀 Быстрый старт

1. Клонируйте репозиторий:
   ```bash
   git clone https://github.com/Slavex1809/MLOps-Credit-Scoring-System.git
   cd MLOps-Credit-Scoring-System
   pip install -r requirements.txt
   python scripts/train_model.py
   
   Структура проекта
.github/workflows/ — CI/CD пайплайны

dags/ — Airflow DAG для оркестрации

deployment/ — конфигурации развертывания

infrastructure/ — Terraform

scripts/ — вспомогательные скрипты

Технологии
ML: Scikit-learn, XGBoost, MLflow

MLOps: DVC, Evidently, Airflow

Infrastructure: Docker, Kubernetes, Terraform

CI/CD: GitHub Actions

MLOps Pipeline
Разработка и эксперименты (MLflow)

Верификация и тестирование

Развертывание (CI/CD)

Мониторинг и переобучение

Развертывание
# Docker Compose
docker-compose up --build

# Или Kubernetes
kubectl apply -f deployment/kubernetes/

Мониторинг
MLflow Tracking — эксперименты

Evidently — дрейф данных

Grafana/Prometheus — метрики
