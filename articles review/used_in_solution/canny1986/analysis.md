# A Computational Approach to Edge Detection

John Canny. **A Computational Approach to Edge Detection**. IEEE Transactions on Pattern Analysis and Machine Intelligence, PAMI-8(6), 679–698, 1986. [DOI: 10.1109/TPAMI.1986.4767851](https://doi.org/10.1109/TPAMI.1986.4767851)

Проверено: 2026-11-22. Доступ: **проверен abstract; полный текст не прочитан**.

Статус в проекте: **исходный детектор / базовый алгоритм**.

## Метод

В статье обнаружение и локализация края рассматриваются совместно с требованием единственного отклика; аннотация связывает приближённую реализацию с максимумом градиента Gaussian-smoothed изображения. В проекте реально исполняется собственная объёмная цепочка Gaussian → градиент → подавление немаксимумов → hysteresis. Standard и adaptive варианты используют один градиент и NMS, но разные правила порогов. Это инженерное 3D-продолжение семейства Canny, а не повторение всех экспериментов статьи.

## На чём основаны выводы

Реализацию подтверждают функции computeGradient3D, computeNMS3D и оба hysteresis. В main они вызываются для настоящего объёма; статья 1986 подтверждает семейство метода, но не конкретные percentile/Otsu настройки проекта.

## Ограничения

Глобальная нижняя граница adaptive thresholds и tight ROI могут исключать слабые стенки. Gaussian smoothing меняет тонкие переходы. Маска edge voxels ещё не является замкнутой поверхностью; наличие NMS и hysteresis не доказывает субвоксельную либо абсолютную размерную точность.

## Значение для нашей задачи

Это исходный baseline для сравнения новых методов: проблема переходного сечения возникла уже при работающем Canny. В карточке следует отделять фундаментальные этапы детектора от собственных 3D-порогов, ROI и последующей координатной подгонки, которой в текущем main нет.

## Связь с реализацией

Проверка относится к состоянию кода [`803ce7f`](https://github.com/KorroZzion/image_filtration/tree/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283).

- [main.cpp:1099](https://github.com/KorroZzion/image_filtration/blob/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283/main.cpp#L1099) — Собственный 3D gradient.
- [main.cpp:1279](https://github.com/KorroZzion/image_filtration/blob/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283/main.cpp#L1279) — 3D NMS вдоль нормали.
- [main.cpp:1414](https://github.com/KorroZzion/image_filtration/blob/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283/main.cpp#L1414) — Global hysteresis.
- [main.cpp:1711](https://github.com/KorroZzion/image_filtration/blob/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283/main.cpp#L1711) — Adaptive hysteresis.
- [main.cpp:2818](https://github.com/KorroZzion/image_filtration/blob/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283/main.cpp#L2818) — Реальное выполнение общего gradient/NMS в main.

## Оригинал и условия использования

[Источники, лицензия и статус PDF](ORIGINAL_SOURCE.md). Локальная копия оригинала пока отсутствует.

## Примечания проверки

Корпус used: уже существующий baseline. Проверены аннотация и библиография IEEE, а также локальный код; полный текст статьи в этом аудите не прочитан. Прямая страница IEEE требовала JavaScript, аннотация получена из индексируемой страницы IEEE. CC-лицензия статьи не установлена.
