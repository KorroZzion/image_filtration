# Contrast Limited Adaptive Histogram Equalization

Karel Zuiderveld. **Contrast Limited Adaptive Histogram Equalization**. Graphics Gems IV, chapter VIII.5, 474–485; Academic Press; book chapter, 1994. DOI не подтверждён; см. первичный источник.

Проверено: 2026-11-22. Доступ: **полный текст проверен**.

Статус в проекте: **вызов библиотечной реализации**.

## Метод

CLAHE строит отображения по гистограммам прямоугольных contextual regions, ограничивает высоту bins и перераспределяет избыток, затем билинейно интерполирует соседние отображения. Глава содержит подробный ANSI-C/C++ листинг для 8/12-bit изображений. Проект использует адаптацию scikit-image отдельно на XY-срезах после NLM. Clip limit автора задан относительно средней наполненности bin; его численное значение нельзя напрямую отождествлять с нормированным clip_limit=0.01 нашей библиотеки.

## На чём основаны выводы

В главе показаны качественные сравнения AHE/CLAHE на MRI колена и приведено время для 512×512 изображения на HP9000/720. Это демонстрация контрастирования и реализации, без измерительного эталона КТ или координатной погрешности.

## Ограничения

Автор прямо предупреждает: преобразование теряет однозначную связь с исходными gray values и непригодно для количественных измерений, опирающихся на их физический смысл; на больших градиентах возможны артефакты. Поэтому улучшение вида кандидатов нельзя переносить на точность или измерять профиль по CLAHE-интенсивностям.

## Значение для нашей задачи

Прямая атрибуция реально вызванного CLAHE. В нашем эксперименте equalize_adapthist меняет только предложение; adaptive_refine получает исходный fit_raw. Это разделение особенно важно у слабой правой стенки, где контрастирование может нарисовать убедительный отклик без подтверждённого исходного перехода.

## Связь с реализацией

Проверка относится к состоянию кода [`803ce7f`](https://github.com/KorroZzion/image_filtration/tree/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283).

- [experiments/surface_research/right_boundary_study.py:92](https://github.com/KorroZzion/image_filtration/blob/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283/experiments/surface_research/right_boundary_study.py#L92) — 2D equalize_adapthist после NLM; kernel_size=64, clip_limit=.01.
- [experiments/surface_research/right_boundary_study.py:98](https://github.com/KorroZzion/image_filtration/blob/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283/experiments/surface_research/right_boundary_study.py#L98) — Raw-profile refinement остаётся на исходном fit_raw.

## Оригинал и условия использования

[Источники, лицензия и статус PDF](ORIGINAL_SOURCE.md). Локальная копия оригинала пока отсутствует.

## Примечания проверки

Корпус used. Полностью прочитана оригинальная глава Graphics Gems IV, VIII.5, pp.474–485, включая листинг; университетский скан UNR, 12 страниц. Это глава книги, не журнальная статья. DOI оставлен null: точное значение через доступный официальный resolver не подтверждено. Скан явно содержит copyright Academic Press 1994 и запрет воспроизведения. BSD-лицензия адаптированного кода scikit-image не является лицензией главы; CC не установлена.
