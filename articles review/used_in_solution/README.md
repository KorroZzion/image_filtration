# Уже использованные методы: обзор и аудит

Здесь 12 публикаций, включая одну главу книги CLAHE. «Использован» означает связь с кодом: исходный алгоритм, библиотечный вызов или адаптация идеи. Это не заявление о точном повторении авторской реализации. Привязки фиксированы к commit 803ce7f.

[Общий обзор](../REVIEW.md) · [Главная страница](../README.md)

| Публикация | Роль / приоритет | Проверенный материал | Оригинал |
|---|---|---|---|
| [Canny и др., 1986: A Computational Approach to Edge Detection](canny1986/analysis.md) | исходный детектор / базовый алгоритм | проверен abstract; полный текст не прочитан | [Источник](canny1986/ORIGINAL_SOURCE.md): ссылка; условия перепубликации не подтверждены |
| [Otsu и др., 1979: A Threshold Selection Method from Gray-Level Histograms](otsu1979/analysis.md) | исходный детектор / базовый алгоритм | полный текст проверен | [Источник](otsu1979/ORIGINAL_SOURCE.md): ссылка; условия перепубликации не подтверждены |
| [Soille и др., 1990: Automated basin delineation from digital elevation models using mathematical morphology](soille_ansoult1990/analysis.md) | вызов библиотечной реализации | полный текст проверен | [Источник](soille_ansoult1990/ORIGINAL_SOURCE.md): ссылка; условия перепубликации не подтверждены |
| [Grady и др., 2006: Random Walks for Image Segmentation](grady2006/analysis.md) | вызов библиотечной реализации | полный текст проверен | [Источник](grady2006/ORIGINAL_SOURCE.md): ссылка; условия перепубликации не подтверждены |
| [Darbon и др., 2008: Fast nonlocal filtering applied to electron cryomicroscopy](darbon2008/analysis.md) | вызов библиотечной реализации | полный текст проверен | [Источник](darbon2008/ORIGINAL_SOURCE.md): ссылка; условия перепубликации не подтверждены |
| [Zuiderveld и др., 1994: Contrast Limited Adaptive Histogram Equalization](zuiderveld1994/analysis.md) | вызов библиотечной реализации | полный текст проверен | [Источник](zuiderveld1994/ORIGINAL_SOURCE.md): ссылка; условия перепубликации не подтверждены |
| [Kovesi и др., 1999: Image Features from Phase Congruency](kovesi1999/analysis.md) | исходный детектор / базовый алгоритм | проверен abstract; полный текст не прочитан | [Источник](kovesi1999/ORIGINAL_SOURCE.md): ссылка; условия перепубликации не подтверждены |
| [Kovesi и др., 2003: Phase Congruency Detects Corners and Edges](kovesi2003/analysis.md) | исходный детектор / базовый алгоритм | полный текст проверен | [Источник](kovesi2003/ORIGINAL_SOURCE.md): ссылка; условия перепубликации не подтверждены |
| [Busch и др., 2022: Application of an edge detection algorithm for surface determination in industrial X-ray computed tomography](busch_hausotte_2022/analysis.md) | инженерная адаптация идеи | полный текст проверен | [Источник](busch_hausotte_2022/ORIGINAL_SOURCE.md): разрешён; добавить позже |
| [Pirillo и др., 2024: A Surface Determination Technique for Dimensional and Geometrical Analysis in Industrial X-ray Computed Tomography](pirillo_et_al_2024/analysis.md) | инженерная адаптация идеи | полный текст проверен | [Источник](pirillo_et_al_2024/ORIGINAL_SOURCE.md): разрешён; добавить позже |
| [Lindeberg и др., 1998: Edge Detection and Ridge Detection with Automatic Scale Selection](lindeberg_1998/analysis.md) | инженерная адаптация идеи | проверен abstract; полный текст не прочитан | [Источник](lindeberg_1998/ORIGINAL_SOURCE.md): ссылка; условия перепубликации не подтверждены |
| [Buades и др., 2011: Non-Local Means Denoising](buades_coll_morel_2011/analysis.md) | вызов библиотечной реализации | полный текст проверен | [Источник](buades_coll_morel_2011/ORIGINAL_SOURCE.md): ссылка; условия перепубликации не подтверждены |

## Границы атрибуции

- Busch: перенесена идея градиентной инициализации; цепочка Prewitt–median–VGStudio не воспроизведена.
- Pirillo 2024: свой cubic fit профиля вместо авторской дискретизации 19 частных производных.
- Lindeberg: четыре дискретных масштаба и свой DP-путь; полного scale-space detector нет.
- NLM: библиотечная 3D реализация; Buades — семейство метода, Darbon — ссылка fast-mode в документации skimage.
- Watershed: библиотечный алгоритм с нашими маркерами; Yang 2022/2024 не воспроизведён целиком и находится во второй группе.
- CLAHE: реальный источник реализации — глава Zuiderveld 1994, поэтому это явно обозначенное исключение из журнальных статей.
- Single/double-erf, адаптивные окна и фильтры доверия — наши инженерные модели. Их нельзя приписывать Jiménez 2020 или объявлять опубликованным методом авторов.

Список фиксирует доказанные связи, а не каждую косвенную ссылку зависимостей NumPy/SciPy/OpenCV. Непроверенный полный текст всегда отмечен в карточке.
