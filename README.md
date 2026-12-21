# Волновое уравнение, вариант 7

Ветка `serial` содержит последовательную версию, взятую за базу для расчёта
ускорений. Ветка `main` содержит все реализации и [итоговый отчёт](report.pdf).

## Сборка

```bash
make                              # последовательная версия и OpenMP
make wave_mpi wave_mpi_openmp       # MPI и MPI + OpenMP
make -B wave_mpi_cuda ARCH=sm_60 HOST_COMP=mpicc
```

Для MPI нужен загруженный модуль MPI. На Полюсе использовался `SpectrumMPI`.
Для MPI + CUDA также нужен `nvcc` с поддержкой выбранной архитектуры.
Для GPU с compute capability 3.5 укажите `ARCH=sm_35`.
Ключ `-B` принудительно пересобирает бинарник при смене архитектуры.

## Примеры запуска

```bash
./wave_serial --n 128 --steps 20 --mode check
./wave_openmp --n 128 --steps 20 --threads 4 --mode check
mpiexec -n 4 ./wave_mpi --n 128 --steps 20 --mode check
mpiexec -n 2 ./wave_mpi_openmp --n 128 --steps 20 --threads 2 --mode check
mpiexec -gpu -n 1 ./wave_mpi_cuda --n 128 --steps 20 --mode check --overlap on
```

Последняя команда рассчитана на Полюс с выделенным GPU. MPI + CUDA использует
один ранг на GPU. Режим `check` выводит погрешность по шагам, а `bench` измеряет
время без расчёта диагностики.