# Классификация планктона WHOI-Plankton

Исследование влияния числа обучающих изображений, аугментаций, гиперпараметров собственной CNN и глубины fine-tuning ResNet18.

Вариант: первая буква **K** → **51–100** обучающих изображений на класс. В экспериментах используется **80** изображений на класс.

## Данные

Датасет: `../2014`.

Классы:

- Leptocylindrus
- Cylindrotheca
- Rhizosolenia
- Chaetoceros
- Guinardia_delicatula
- Thalassiosira
- Dinobryon
- Pseudonitzschia
- Dactyliosolen

Разбиение на класс: train 80 / val 40 / test 80, seed=42.

## Запуск

```bash
cd plankton_classification
python run_experiments.py
python make_report.py
```

Повторный запуск с уже посчитанными результатами:

```bash
python run_experiments.py --skip-existing
```

Отчёт: `report.pdf`.
