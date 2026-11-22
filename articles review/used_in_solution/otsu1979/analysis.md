# A Threshold Selection Method from Gray-Level Histograms

Nobuyuki Otsu. **A Threshold Selection Method from Gray-Level Histograms**. IEEE Transactions on Systems, Man, and Cybernetics, 9(1), 62–66, 1979. [DOI: 10.1109/TSMC.1979.4310076](https://doi.org/10.1109/TSMC.1979.4310076)

Проверено: 2026-11-22. Доступ: **полный текст проверен**.

Статус в проекте: **исходный детектор / базовый алгоритм**.

## Метод

Otsu выбирает глобальный порог по максимуму межклассовой дисперсии, используя накопленные вероятности и первые моменты гистограммы. Это эквивалентно минимуму внутриклассового разброса; отношение межклассовой дисперсии к общей оценивает разделимость. Статья также выводит расширение на несколько порогов. В проекте критерий реализован в C++ и вызван через OpenCV/scikit-image; выбор компоненты, заполнение полостей и расширение ROI добавлены отдельно и не являются определением физического интерфейса.

## На чём основаны выводы

В оригинале показаны изображения 64×64: печатные символы, текстуры с неудобными гистограммами и клетки с тремя классами. Это иллюстрации порогового разделения, без КТ, пространственного эталона и оценки размерной погрешности.

## Ограничения

Критерий использует распределение интенсивностей без пространственного положения пикселей. Автор предупреждает о снижении убедительности порогов при росте числа классов. В нашем коде состав crop меняет гистограмму: слабая стенка может исчезнуть из опоры ещё до локального анализа профиля.

## Значение для нашей задачи

Это реально использованный baseline и источник маркеров. Объясняет чувствительность ROI к составу изображения и необходимость проверять слабую стенку вне жёсткой Otsu-маски. Ни threshold_otsu, ни дополнительное заполнение отверстий не подтверждают координату поверхности детали.

## Связь с реализацией

Проверка относится к состоянию кода [`803ce7f`](https://github.com/KorroZzion/image_filtration/tree/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283).

- [main.cpp:344](https://github.com/KorroZzion/image_filtration/blob/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283/main.cpp#L344) — Собственный histogram Otsu threshold.
- [main.cpp:418](https://github.com/KorroZzion/image_filtration/blob/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283/main.cpp#L418) — Максимизация between-class variance.
- [main.cpp:908](https://github.com/KorroZzion/image_filtration/blob/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283/main.cpp#L908) — OpenCV THRESH_OTSU для support seed.
- [experiments/surface_research/boundary_study.py:73](https://github.com/KorroZzion/image_filtration/blob/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283/experiments/surface_research/boundary_study.py#L73) — scikit-image threshold_otsu для исходной маски.
- [experiments/surface_research/right_boundary_study.py:27](https://github.com/KorroZzion/image_filtration/blob/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283/experiments/surface_research/right_boundary_study.py#L27) — Полный срез задаёт грубую поисковую опору.

## Оригинал и условия использования

[Источники, лицензия и статус PDF](ORIGINAL_SOURCE.md). Локальная копия оригинала пока отсутствует.

## Примечания проверки

Корпус used. Полностью прочитан оригинальный опубликованный текст, IEEE SMC-9(1), 62–66, в университетском скане Purdue (5 страниц PDF, включая соседние материалы журнала). Первичный текст действительно содержит multithreshold extension; конкретная оптимизация библиотечного multi-Otsu отдельно не воспроизводилась. Явная CC-лицензия не установлена; доступность скана не разрешает его копирование.
