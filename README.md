# HiFi-GAN

Обучил HiFi-GAN V1 на LJSpeech. Вокодер собрал по [статье](https://arxiv.org/abs/2010.05646), за основу проекта взял [шаблон курса](https://github.com/Blinorot/pytorch_project_template). Чтобы озвучить текст, сначала получаю мел через [Tacotron2](https://huggingface.co/speechbrain/tts-tacotron2-ljspeech).

## Запуск

[Открыть демо в Colab](https://colab.research.google.com/github/Ryuk124/dla-hw3/blob/main/Demo.ipynb). Включи GPU, вставь ссылку на тестовый zip и запусти ячейки. На выходе будет по wav на каждый текст.

Локально нужен Python 3.10. Веса и архив метрик лежат в `artifacts/` и скачиваются вместе с репозиторием.

```bash
git clone https://github.com/Ryuk124/dla-hw3.git
cd dla-hw3
pip install -r requirements.txt
python synthesize.py 'text="This is a short test."' output_dir=outputs/prompt
```

Для пяти фраз распакуй [архив курса](https://disk.360.yandex.ru/d/Mzh9T9OEZKSsww) так, чтобы тексты лежали в `data/test_data/transcriptions/`.

```bash
python synthesize.py datasets.root=data/test_data output_dir=outputs/test
python analyze.py --generated outputs/test --reference data/test_data/gt_audio --output outputs/test_metrics
python synthesize.py input_audio=data/test_data/gt_audio output_dir=outputs/resyn
```

Для обучения скачай и распакуй [LJSpeech](https://keithito.com/LJ-Speech-Dataset/) в `data/LJSpeech-1.1/`. Внутри должны лежать `metadata.csv` и папка `wavs/`. Запуск через `python train.py`.

## Что получилось

На обучение взял 13 000 записей, ещё 100 оставил на валидацию. Обучал с нуля 200 000 шагов с батчем 16. На 10 000 шагов mel L1 на валидации был 0,460, на 100 000 был 0,326, в конце дошёл до 0,298. После обрыва продолжил с шага 130 000. [Первый запуск](https://www.comet.com/konstantin-stakheev/dla-hw3-nv/85bffc0274814b6784d8bb370b4c8ae5) и [продолжение](https://www.comet.com/konstantin-stakheev/dla-hw3-nv/5dcd3792e67b46c687af9db4c2b092af).

Сравнил оригинал, звук по мелу оригинала и озвучку того же текста. В таблице средний UTMOS, выше лучше.

| Набор | Записей | Оригинал | По мелу | Из текста |
|---|---:|---:|---:|---:|
| LJSpeech, обучение | 20 | 4,40 | 3,99 | 3,87 |
| LJSpeech, валидация | 20 | 4,39 | 3,91 | 3,83 |
| Пять фраз курса | 5 | 3,35 | 1,63 | 3,74 |
| LibriSpeech | 12 | 4,07 | 2,43 | 3,65 |

На LJSpeech оценки на обучении и валидации близкие. При синтезе по мелу паузы и пики громкости в основном остаются на тех же местах. При синтезе из текста меняется темп. На валидации средняя длина записи получилась 6,70 с при 7,03 с в оригинале. На чужих голосах качество по мелу заметно падает. Вокодер учился на одном дикторе, а тут другие голоса и записи. Если подать те же фразы текстом, Tacotron2 читает их знакомым голосом и получается 3,74.

В первых версиях пропадали годы. После перевода чисел в слова распознаватель правильно прочитал и 1915, и 1926. Пробовал ещё менять разбиение длинных фраз, но стабильного выигрыша это не дало. На итоговых пяти фразах ошибка распознавания по словам составила 12,5%. [Послушать фразы и посмотреть метрики в Comet](https://www.comet.com/konstantin-stakheev/dla-hw3-nv/e9276c85c7a04a9a862e3eae164003dc).
