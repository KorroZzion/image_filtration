# Image Features from Phase Congruency

Peter Kovesi. **Image Features from Phase Congruency**. Videre: Journal of Computer Vision Research, 1(3), 1–26; MIT Press, 1999. DOI не подтверждён; см. первичный источник.

Проверено: 2026-11-22. Доступ: **проверен abstract; полный текст не прочитан**.

Статус в проекте: **исходный детектор / базовый алгоритм**.

## Метод

Доступный абстракт описывает безразмерную фазовую согласованность, wavelets, переход от 1D к 2D и значение частотного разброса для локализации признаков. Конкретный код проекта проверен отдельно по современному авторскому phasecong3.m: Log-Gabor bank, фазовая энергия, Rayleigh noise и frequency-spread weighting. Поэтому источник 1999 объясняет происхождение семейства, но не служит доказательством точного совпадения всех сегодняшних формул, параметров или экспериментов.

## На чём основаны выводы

UWA подтверждает библиографию, индексированный абстракт — общую задачу. В проекте phase congruency реально выполняется по XY-срезам. Современный авторский код содержит изменения 2009–2010; эти подробности нельзя задним числом приписать статье 1999.

## Ограничения

Полный оригинал 1999 не прочитан, поэтому его подробный протокол и результаты независимо не проверены. Наши ROI, stepness penalties и 3D hysteresis являются инженерными надстройками. Объединение XY-откликов соседних срезов не создаёт объёмный фазовый фильтр и не подтверждает физическую границу детали.

## Значение для нашей задачи

Реально применённый фазовый baseline требует двух временных уровней атрибуции: ранняя статья для идеи, современный авторский код для реализации. Для covariance/max-moment отдельно нужна статья 2003. Нормированный отклик полезен при неоднородном контрасте, но в наших данных также выделяет текстуру и полосы.

## Связь с реализацией

Проверка относится к состоянию кода [`803ce7f`](https://github.com/KorroZzion/image_filtration/tree/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283).

- [main.cpp:1818](https://github.com/KorroZzion/image_filtration/blob/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283/main.cpp#L1818) — Собственный Log-Gabor filter bank.
- [main.cpp:1980](https://github.com/KorroZzion/image_filtration/blob/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283/main.cpp#L1980) — Rayleigh noise estimation; комментарий noiseMethod=-1.
- [main.cpp:2015](https://github.com/KorroZzion/image_filtration/blob/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283/main.cpp#L2015) — Реальная 2D phase-congruency функция.
- [main.cpp:2976](https://github.com/KorroZzion/image_filtration/blob/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283/main.cpp#L2976) — Вызов функции отдельно для каждого XY-среза.

## Оригинал и условия использования

[Источники, лицензия и статус PDF](ORIGINAL_SOURCE.md). Локальная копия оригинала пока отсутствует.

## Примечания проверки

Корпус used: baseline с инженерной адаптацией. Библиография и индексированный abstract проверены UWA; полный PDF1999 не получен (журнальная ссылка 403, другие legacy links404/недоступны). access_level=abstract не заявляет полного чтения. Полностью прочитан отдельный современный исходник https://www.peterkovesi.com/matlabfns/PhaseCongruency/phasecong3.m : cosine spread, noise compensation и frequency width менялись в 2009–2010. DOI не указан в UWA. Разрешение на авторский software не является лицензией статьи; CC статьи не установлена.
