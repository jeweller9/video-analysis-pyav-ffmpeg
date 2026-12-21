# Video Analysis with PyAV & FFmpeg

Анализ CFR/VFR, выборка по PTS, декодирование, PSNR/SSIM, Optical Flow и загрузка клипов.

- **Код:** [solve.py](src/solve.py), [flow.py](src/flow.py), [gpu_experiments.py](src/gpu_experiments.py)
- **Замеры и графики:** [results/](results/)
- **GPU-замеры:** [Seminar_1_GPU.ipynb](Seminar_1_GPU.ipynb), [results/gpu/](results/gpu/)
- **Условие:** [Seminar_1.md](docs/Seminar_1.md)

## Запуск

```bash
python -m pip install -r requirements.txt
python src/solve.py
```

Нужны FFmpeg и ffprobe. [Выполненный отчёт](Seminar_1_GPU.ipynb) читает сохранённые GPU-замеры. Для повторения эксперимента на CUDA запустите `python src/gpu_experiments.py`.

## Итоги

- VFR: интервалы 33–67 мс. Ошибка равномерной выборки до 14,3 мс.
- PSNR снизился с 44,5 до 33,0 дБ при CRF 18 → 35.
- Пик Optical Flow — кадры 83–84.
- На T4 передача с закреплённой памятью заняла около 0,27 мс. Замер декодирования включает возврат кадров в RAM.
