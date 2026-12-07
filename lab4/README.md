# Лабораторная работа 4

Сегментация пешеходов Penn-Fudan с помощью U-Net. На тестовой выборке: **IoU 0,6510; Dice 0,7886**. Код, отчёт и результаты находятся в этой папке.

Обучение и применение к своей фотографии, запуск из корня:

```powershell
python -m lab4.main
python -m lab4.main --predict path/to/photo.png --device cpu
```

![Результаты сегментации](results/result.png)
