# Лабораторная работа 3

Генерация текста на Tiny Shakespeare с помощью посимвольной GRU. Тестовая перплексия: **5,230**. Код, отчёт и примеры находятся в этой папке.

Обучение и генерация из готовых весов, запуск из корня:

```powershell
python -m lab3.main
python -m lab3.main --generate --prompt ROMEO: --length 500
```

![Генерация текста](results/result.png)
