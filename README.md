# Лабораторна робота №2 — ТРІС

## Опис проєкту

Розробка алгоритмічного забезпечення для аналізу даних
на основі датасету Digits із бібліотеки Scikit-learn.

Варіант №4 — класифікація рукописних цифр (10 класів).

## Структура проєкту

- `data/` — каталог для даних.
- `src/data_loader.py` — завантаження датасету.
- `src/preprocessor.py` — підготовка даних.
- `src/models.py` — навчання моделей класифікації.
- `src/evaluator.py` — оцінювання та порівняння моделей.
- `src/clustering.py` — кластеризація та візуалізація.
- `tests/` — модульні тести.
- `models/model.pkl` — збережена навчена модель.
- `main.py` — запуск експериментів.
- `requirements.txt` — залежності проєкту.

## Використані алгоритми

- Random Forest.
- Logistic Regression.
- K-means.
- PCA.

## Встановлення залежностей

```bash
python -m pip install -r requirements.txt
```

## Запуск програми

```bash
python main.py
```

## Запуск тестів

```bash
python -m pytest tests/ -v
```

## Результати

| Модель | Гіперпараметр | Accuracy |
|---|---|---:|
| Random Forest | n_estimators=10 | 0.9361 |
| Random Forest | n_estimators=50 | 0.9611 |
| Random Forest | n_estimators=100 | 0.9639 |
| Logistic Regression | C=0.01 | 0.9444 |
| Logistic Regression | C=0.1 | 0.9667 |
| Logistic Regression | C=1 | 0.9722 |

Найкращий результат у проведених експериментах показала
Logistic Regression з C=1 — Accuracy 97.22%.

Кластеризацію досліджено для k від 2 до 20.
Максимальне значення Silhouette Score отримано при k=19.

Усі 4 модульні тести успішно пройдено.

## Збережена модель

Файл `models/model.pkl` містить Pipeline зі
StandardScaler та Logistic Regression для подальшого
використання в лабораторній роботі №3.

## Автор

Юрченко М. Ю.
Група СПРм-25-1
ХНУРЕ, 2026