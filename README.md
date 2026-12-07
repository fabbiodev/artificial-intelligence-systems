# Artificial Intelligence Systems

Лабораторные работы по дисциплине **«Системы искусственного интеллекта»**.

| Сведения | Значение |
| --- | --- |
| Студент | Онищук М. С. |
| Группа | ИВТИИбд-41 |
| Преподаватель | И. Д. Хайруллин |
| Учебное заведение | Ульяновский государственный технический университет |
| Год | 2026 |

## Лабораторные работы

В каждой папке находятся исходный код, отчёт Word и результаты обучения с сохранёнными весами.

| Папка | Тема | Результат |
| --- | --- | --- |
| `lab1` | Классификация изображений MNIST, CNN | Accuracy 99,10 % |
| `lab2` | Аугментация и сравнение с первой работой | Accuracy 99,27 %, прирост 0,17 п.п. |
| `lab3` | Генерация текста, посимвольная GRU | Test perplexity 5,230 |
| `lab4` | Сегментация пешеходов, U-Net | IoU 0,6510; Dice 0,7886 |

Все модели обучены с нуля на NVIDIA GeForce RTX 5070 при seed = 42. Во второй работе используется та же CNN и тот же цикл обучения, что и в первой. Общие настройки и функции находятся в `common`.

## Установка

Нужен Python 3.11. Команды выполняются из корня репозитория.

```powershell
git clone https://github.com/fabbiodev/artificial-intelligence-systems.git
cd artificial-intelligence-systems
.\setup.ps1
```

Для компьютера без NVIDIA GPU: `./setup.ps1 -Cpu`.

В Linux и macOS можно создать виртуальное окружение и установить зависимости через `python -m pip install -r requirements.txt`.

## Данные и обучение

```powershell
.\.venv\Scripts\python.exe prepare_data.py
.\.venv\Scripts\python.exe -m lab1.main
.\.venv\Scripts\python.exe -m lab2.main
.\.venv\Scripts\python.exe -m lab3.main
.\.venv\Scripts\python.exe -m lab4.main
```

Либо все работы по очереди: `python run_all.py --skip-download` после подготовки данных. Для CPU добавьте `--device cpu`.

Датасеты загружаются отдельно; обучение читает их с диска. Повторный запуск обучения перезаписывает результаты соответствующей работы. Обучение классификаторов с изменёнными параметрами нужно повторять для обеих работ.

## Применение готовых моделей

```powershell
.\.venv\Scripts\python.exe -m lab1.predict lab1/example_digit.png --lab 2 --device cpu
.\.venv\Scripts\python.exe -m lab3.main --generate --prompt ROMEO: --length 500 --device cpu
.\.venv\Scripts\python.exe -m lab4.main --predict path/to/photo.png --device cpu
```

Для распознавания цифры и генерации текста повторное обучение не требуется. Сегментация принимает собственную фотографию и сохраняет бинарную маску исходного размера.

## Проверка работы

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Проверяются разбиение данных, аугментация, согласованность изображений и масок, обучение моделей на небольших примерах и применение сохранённых весов. Для повторной оценки классификации и сегментации на исходных тестовых выборках сначала нужно подготовить данные.

## Датасеты

- [MNIST](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html).
- [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare).
- [Penn-Fudan](https://www.cis.upenn.edu/~jshi/ped_html/).

[Исходное задание](https://github.com/ulstu/ml/blob/master/ml_course_ru/assignments/ai_systems2/lab_tasks.md).
