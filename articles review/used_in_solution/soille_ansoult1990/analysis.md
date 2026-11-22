# Automated basin delineation from digital elevation models using mathematical morphology

P. J. Soille; M. M. Ansoult. **Automated basin delineation from digital elevation models using mathematical morphology**. Signal Processing, 20(2), 171–182, 1990. [DOI: 10.1016/0165-1684(90)90127-K](https://doi.org/10.1016/0165-1684(90)90127-K)

Проверено: 2026-11-22. Доступ: **полный текст проверен**.

Статус в проекте: **вызов библиотечной реализации**.

## Метод

Работа выделяет водосборные бассейны цифрового рельефа средствами математической морфологии. Искусственные впадины удаляются условной эрозией маркерной функции до устойчивости; затем водоразделы получаются чередованием гомотопических утончений и удаления ветвей скелета, также до устойчивости. Это не буквально современная очередь scikit-image: библиотека ссылается лишь на часть идей статьи. Наши маркеры воздуха/материала и 3D elevation являются самостоятельной адаптацией к КТ.

## На чём основаны выводы

Авторы сравнивают бассейн реки Mentue, полученный по DEM с шагом 50 м, с картами и наземными обследованиями. Различия обсуждаются через дискретизацию и сокращение диапазона высот; КТ-измерений в статье нет.

## Ограничения

Удаление всех впадин допустимо лишь при предположении, что они искусственны; естественные впадины надо сохранять маркером. Авторы подчёркивают избыточную сегментацию из-за малых минимумов и сложность выбора маркеров. Для нашей детали реальную полость нельзя автоматически считать артефактом и заполнять.

## Значение для нашей задачи

Первичная ссылка реально вызванного библиотечного watershed. Обосновывает внимание к маркерам и топологии, но не приписывает статье наши edge-side/envelope seeds. Правильное flooding не восстанавливает канал, уже помеченный материалом; результат остаётся сегментацией с заданными предположениями.

## Связь с реализацией

Проверка относится к состоянию кода [`803ce7f`](https://github.com/KorroZzion/image_filtration/tree/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283).

- [experiments/surface_research/boundary_study.py:81](https://github.com/KorroZzion/image_filtration/blob/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283/experiments/surface_research/boundary_study.py#L81) — Старый 2D marker-controlled watershed.
- [experiments/surface_research/boundary_study.py:356](https://github.com/KorroZzion/image_filtration/blob/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283/experiments/surface_research/boundary_study.py#L356) — Старый 3D watershed на объёме.
- [experiments/surface_research/edge_seed_study.py:142](https://github.com/KorroZzion/image_filtration/blob/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283/experiments/surface_research/edge_seed_study.py#L142) — Новые маркеры, библиотечный watershed.
- [experiments/surface_research/envelope_method.py:63](https://github.com/KorroZzion/image_filtration/blob/803ce7f71ee49d1c5b8d38c45fcebc74bda6d283/experiments/surface_research/envelope_method.py#L63) — Watershed для локальных envelope markers.

## Оригинал и условия использования

[Источники, лицензия и статус PDF](ORIGINAL_SOURCE.md). Локальная копия оригинала пока отсутствует.

## Примечания проверки

Корпус used: библиотечный алгоритм. Полностью прочитан оригинальный 12-страничный текст Signal Processing 20(2), 171–182, в коллекции Mines Paris. Точная library citation проверена в scikit-image/segmentation/_watershed.py:178 и https://scikit-image.org/docs/stable/api/skimage.segmentation.html#skimage.segmentation.watershed . Vincent–Soille 1991 в этих references отсутствует. Это не заявление о буквальном воспроизведении морфологических процедур статьи современным priority-queue кодом. Copyright Elsevier 1990; CC не установлена.
