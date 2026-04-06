# MLP Project

Реализация многослойного перцептрона и градиентного спуска с нуля с использованием библиотеки numpy.

Сеть аппроксимирует функцию:
$f(x_{1},x_{2},x_{3},x_{4})=(x_{1}^{2},3x_{2},5x_{4}-x_{3},3)^{T}$

## Установка

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Запуск

1. Сгенерируйте обучающий датасет:
```bash
python data_gen.py
```

2. Запустите обучение:
```bash
python train.py
```