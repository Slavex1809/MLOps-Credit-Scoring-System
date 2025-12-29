import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import mlflow
import mlflow.pytorch
import pickle
import json

class CreditScoringNN(nn.Module):
    """3-х слойная нейронная сеть для кредитного скоринга"""
    def __init__(self, input_size=20, hidden_size=64, dropout_rate=0.3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        return self.network(x)

def load_and_preprocess_data():
    """Загрузка и подготовка данных"""
    # Симуляция данных
    np.random.seed(42)
    n_samples = 10000
    n_features = 20
    
    X = np.random.randn(n_samples, n_features)
    y = (np.random.rand(n_samples) > 0.7).astype(int)
    
    # Нормализация
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Сохранение scaler
    with open('../models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    return train_test_split(X_scaled, y, test_size=0.2, random_state=42)

def train_model():
    """Полный цикл обучения модели"""
    mlflow.set_experiment("credit_scoring")
    
    with mlflow.start_run():
        # Загрузка данных
        X_train, X_test, y_train, y_test = load_and_preprocess_data()
        
        # Конвертация в тензоры
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.FloatTensor(y_train).reshape(-1, 1)
        X_test_tensor = torch.FloatTensor(X_test)
        y_test_tensor = torch.FloatTensor(y_test).reshape(-1, 1)
        
        # Инициализация модели
        model = CreditScoringNN(input_size=20, hidden_size=64, dropout_rate=0.3)
        criterion = nn.BCELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
        
        # Обучение
        n_epochs = 50
        batch_size = 32
        train_dataset = torch.utils.data.TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        for epoch in range(n_epochs):
            model.train()
            total_loss = 0
            
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                predictions = model(batch_X)
                loss = criterion(predictions, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            # Валидация
            model.eval()
            with torch.no_grad():
                test_predictions = model(X_test_tensor)
                test_loss = criterion(test_predictions, y_test_tensor)
                accuracy = ((test_predictions > 0.5).float() == y_test_tensor).float().mean()
                
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{n_epochs}, "
                      f"Train Loss: {total_loss/len(train_loader):.4f}, "
                      f"Test Loss: {test_loss:.4f}, "
                      f"Accuracy: {accuracy:.4f}")
                
            # Логирование в MLflow
            mlflow.log_metric("train_loss", total_loss/len(train_loader), step=epoch)
            mlflow.log_metric("test_loss", test_loss.item(), step=epoch)
            mlflow.log_metric("accuracy", accuracy.item(), step=epoch)
        
        # Сохранение модели
        torch.save(model.state_dict(), '../models/credit_scoring_nn.pth')
        
        # Логирование параметров и метрик
        mlflow.log_params({
            "input_size": 20,
            "hidden_size": 64,
            "dropout_rate": 0.3,
            "learning_rate": 0.001,
            "epochs": n_epochs,
            "batch_size": batch_size
        })
        
        mlflow.pytorch.log_model(model, "model")
        
        # Сохранение финальных метрик
        metrics = {
            "final_test_loss": float(test_loss.item()),
            "final_accuracy": float(accuracy.item()),
            "model_size_mb": sum(p.numel() for p in model.parameters()) * 4 / (1024**2)
        }
        
        with open('../models/training_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        
        print(f"Обучение завершено. Модель сохранена в ../models/credit_scoring_nn.pth")
        print(f"Финальные метрики: {metrics}")
        
        return model, metrics

if __name__ == "__main__":
    train_model()