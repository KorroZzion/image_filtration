# Random Walks for Image Segmentation

Leo Grady. **Random Walks for Image Segmentation**. IEEE Transactions on Pattern Analysis and Machine Intelligence, 28(11), 1768–1783, 2006. [DOI: 10.1109/TPAMI.2006.233](https://doi.org/10.1109/TPAMI.2006.233)

Проверено: 2026-11-22. Доступ: **полный текст проверен**.

Статус в проекте: **вызов библиотечной реализации**.

## Метод

Изображение задаётся взвешенным графом с маркерами классов. Для каждого немаркированного узла вычисляется вероятность первым достигнуть маркер данного класса; затем выбирается максимальная. Вместо моделирования множества случайных траекторий решается дискретная задача Дирихле через разреженный лапласиан графа. Вес рёбер экспоненциально зависит от разности интенсивностей. Наш библиотечный baseline использует этот подход на отдельных 2D-срезах с beta=200 и решателем cg_j.

## На чём основаны выводы

Оригинал содержит неполные синтетические контуры, 100 повторов опытов с шумными спиралями, реальные изображения и 3D сегментацию аорты на cardiac CT с 6-связным графом. Наше сравнение random walker ограничено 2D.

## Ограничения

Маркеры и интенсивностные веса определяют решение в неоднозначных областях. Теоретические шумовые условия не совпадают автоматически с коррелированными КТ-артефактами: автор отдельно различает независимый шум пикселей и независимость весов рёбер. Вероятности принадлежности классу не являются калиброванной неопределённостью координаты физической поверхности.

## Значение для нашей задачи

Это реально исполненный конкурент watershed в старом сравнении. Статья подтверждает возможность объёмного алгоритма, однако проект не запускал эту ветку в 3D: объёмная функция использует watershed. Оценивать полноту переходного канала следует по фактическим маскам и маркерам, без расширения экспериментальной области.

## Связь с реализацией

Проверка относится к состоянию кода [`803ce7f`](https://github.com/KorroZzion/image_filtration/tree/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283).

- [experiments/surface_research/boundary_study.py:262](https://github.com/KorroZzion/image_filtration/blob/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283/experiments/surface_research/boundary_study.py#L262) — random_walker(beta=200, mode=cg_j, tol=1e-5).
- [experiments/surface_research/boundary_study.py:271](https://github.com/KorroZzion/image_filtration/blob/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283/experiments/surface_research/boundary_study.py#L271) — Результат включён в список сравнительных вариантов.
- [experiments/surface_research/boundary_study.py:356](https://github.com/KorroZzion/image_filtration/blob/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283/experiments/surface_research/boundary_study.py#L356) — Объёмная ветка использует watershed, не random walker.

## Оригинал и условия использования

[Источники, лицензия и статус PDF](ORIGINAL_SOURCE.md). Локальная копия оригинала пока отсутствует.

## Примечания проверки

Корпус used: библиотечный baseline. Полностью прочитан авторский 16-страничный manuscript с leogrady.net, включая методы, эксперименты, выводы и библиографию; это не издательская PDF-версия. Точная ссылка подтверждена scikit-image/segmentation/random_walker_segmentation.py:4 и :462–464, https://scikit-image.org/docs/stable/api/skimage.segmentation.html#skimage.segmentation.random_walker . DOI 10.1109/TPAMI.2006.233. Явная CC-лицензия статьи не установлена.
