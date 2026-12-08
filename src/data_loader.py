from sklearn.datasets import load_digits


def load_dataset():
    """Завантажує датасет Digits та повертає ознаки і мітки класів."""
    digits = load_digits()
    return digits.data, digits.target