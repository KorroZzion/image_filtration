# Fast nonlocal filtering applied to electron cryomicroscopy

Jérôme Darbon; Alexandre Cunha; Tony F. Chan; Stanley Osher; Grant J. Jensen. **Fast nonlocal filtering applied to electron cryomicroscopy**. 2008 5th IEEE International Symposium on Biomedical Imaging: From Nano to Macro, 1331–1334, 2008. [DOI: 10.1109/ISBI.2008.4541250](https://doi.org/10.1109/ISBI.2008.4541250)

Проверено: 2026-11-22. Доступ: **полный текст проверен**.

Статус в проекте: **вызов библиотечной реализации**.

## Метод

Ускорение NLM основано на равномерно взвешенных квадратных патчах: для каждого сдвига накопленные суммы квадратов разностей позволяют вычислять расстояния между патчами за постоянное относительно их размера время. Авторская реализация дополнительно использует рациональную функцию весов, SIMD и разбиение на параллельные задачи. Проект вызывает fast NLM из scikit-image на 3D-блоке для предложения границ, а окончательные профили проверяет на raw.

## На чём основаны выводы

Полный текст показывает качественную фильтрацию 2D-срезов криотомограмм бактерий/вирусов и таблицы времени, включая SIMD/parallel ускорение. Расширение авторской реализации на 3D прямо оставлено будущей работой; метрологическая КТ-проверка отсутствует.

## Ограничения

Нельзя приписывать статье наш 3D-эксперимент или полное совпадение рациональных весов с библиотекой. Изменение патчей и весов меняет фильтрацию; количественная размерная точность не исследована. Для наших коррелированных полос NLM может сохранить артефакт либо изменить слабый переход, поэтому raw проверяется отдельно.

## Значение для нашей задачи

Точная реализационная ссылка для фактически выбранного fast_mode=True дополняет общую историю NLM. Поддерживает вычислительную целесообразность fast patch distances, но не утверждение о точности извлечённой поверхности. Параметры patch=3, distance=3 и h=0.9noise принадлежат нашему эксперименту.

## Связь с реализацией

Проверка относится к состоянию кода [`803ce7f`](https://github.com/KorroZzion/image_filtration/tree/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283).

- [experiments/surface_research/right_boundary_study.py:89](https://github.com/KorroZzion/image_filtration/blob/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283/experiments/surface_research/right_boundary_study.py#L89) — denoise_nl_means с явно заданным fast_mode=True.
- [experiments/surface_research/right_boundary_study.py:98](https://github.com/KorroZzion/image_filtration/blob/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283/experiments/surface_research/right_boundary_study.py#L98) — После предложения вызывается adaptive_refine на fit_raw.

## Оригинал и условия использования

[Источники, лицензия и статус PDF](ORIGINAL_SOURCE.md). Локальная копия оригинала пока отсутствует.

## Примечания проверки

Корпус used: библиотечная адаптация быстрого NLM. Полностью прочитан авторский UCLA CAM Report 08-01, 4 страницы; название и состав авторов совпадают с ISBI 2008, DOI 10.1109/ISBI.2008.4541250. Официальная библиотечная ссылка: https://scikit-image.org/docs/stable/api/skimage.restoration.html#skimage.restoration.denoise_nl_means . Работа описывает собственный 2D fast implementation; 3D extension scikit-image не считается его буквальным воспроизведением. CC не установлена.
