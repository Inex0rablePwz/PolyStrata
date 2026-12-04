# Установка — фикс автоопределения блока Clover (`clover_moe`)

**Что исправляет.** GGUF архитектуры `clover_moe` бывают двух видов: с «блоком догадок» в GDN-блоке
(`ssm_conv1d.weight_right`, `ssm_bd_logit_scale.weight`, `ssm_bd_history.*`) и без него. С включённым
`--clover-masks` движок безусловно требовал эти тензоры и падал при загрузке файла, в котором их нет.
Патч проверяет наличие `ssm_conv1d.weight_right` послойно: bd-тензоры грузятся только если он есть, а
запрос `--clover-masks` на файле без них сам себя отключает (блок работает как обычный GDN) вместо
падения.

Вторая половина прежнего Clover-фикса — чтение `ssm_a` как `A_log` (`-exp(A_log)`) для `clover_moe` —
уже есть в `main`; этот патч её не повторяет.

**Базовый коммит.** `df2c3ff30` (текущий `main`). `git apply --check` проверен 04.12.2026; дерево
собирается без ошибок и с патчем, и без него (цель `strata-poly`, Linux CUDA).

## Применение

```bash
cd <копия PolyStrata>               # чистый main
git apply patches/qwen35-clover/qwen35-clover.patch
cmake --build terminal/build-poly --target strata-poly -j 10
```

## Откат

```bash
git apply -R patches/qwen35-clover/qwen35-clover.patch
cmake --build terminal/build-poly --target strata-poly -j 10
```

(или просто `git checkout -- engine/src/poly/qwen35.cpp` и пересобрать.)

## Как проверить, что помогло

Загрузите GGUF `clover_moe` без `ssm_conv1d.weight_right` с `--clover-masks <id>`:

* до патча: загрузка падает с ошибкой отсутствующего тензора, называющей `ssm_conv1d.weight_right`;
* после патча: модель загружается и работает, маска просто остаётся выключенной.

Clover-файл **с** bd-тензорами не затрагивается: с `--clover-masks` блок сохраняет «сторону догадок»
ровно как раньше.
