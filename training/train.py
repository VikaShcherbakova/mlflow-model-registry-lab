from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression

BASE_DIR = Path(__file__).resolve().parent

# Загрузка данных.
data = pd.read_csv(BASE_DIR / "titanic.csv")

# Только признаки, указанные в варианте А.
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]

X = data[features].copy()
y = data["Survived"]

# Заполнение пропущенного возраста медианой.
missing_before = int(X["Age"].isna().sum())
age_median = float(X["Age"].median())
X["Age"] = X["Age"].fillna(age_median)

# Преобразование пола в числовые столбцы.
X = pd.get_dummies(X, columns=["Sex"], dtype=int)

# Обучение логистической регрессии.
model = LogisticRegression(max_iter=2000)
model.fit(X, y)

# Сохраняем модель и данные для одинаковой подготовки запросов.
artifact = {
    "model": model,
    "columns": X.columns.tolist(),
    "age_median": age_median,
}

joblib.dump(artifact, BASE_DIR / "model.pkl")

print(f"Количество пассажиров: {len(data)}")
print("Целевая переменная: Survived")
print(f"Исходные признаки: {features}")
print(f"Пропусков Age до заполнения: {missing_before}")
print(f"Медиана Age: {age_median}")
print(f"Пропусков Age после заполнения: {X['Age'].isna().sum()}")
print(f"Столбцы модели: {X.columns.tolist()}")
print("Модель: LogisticRegression")
print("Обучение завершено. Файл model.pkl сохранён.")