# Hybrid Parallel Genetic Algorithm for the Traveling Salesman Problem

A hybrid **MPI + OpenMP** implementation of a Genetic Algorithm (GA) for solving the Traveling Salesman Problem (TSP), built as a project for a Parallel and Distributed Systems course. The project combines an **island-model** distributed GA (MPI, inter-node) with **multithreaded fitness evaluation** (OpenMP, intra-node) to make large-scale TSP instances tractable and to study the scalability of hybrid parallel metaheuristics.

> 📄 Full project writeup and results: [`Presentation.pdf`](./Presentation.pdf)

---

## Table of Contents

- [Problem Overview](#problem-overview)
- [Why Parallelism?](#why-parallelism)
- [Genetic Algorithm Design](#genetic-algorithm-design)
- [Parallel Architecture](#parallel-architecture)
  - [Level 1 — MPI Island Model](#level-1--mpi-island-model)
  - [Level 2 — OpenMP Threads](#level-2--openmp-threads)
- [Performance Analysis](#performance-analysis)
- [Bottlenecks & Proposed Optimizations](#bottlenecks--proposed-optimizations)
- [Future Work](#future-work)
- [Build & Run](#build--run)
- [Team](#team)
- [License](#license)

---

## Problem Overview

The **Traveling Salesman Problem** asks: given a set of cities, find the shortest possible route that visits every city exactly once and returns to the starting city.

- Cities are modeled as nodes and candidate routes as edges in a fully connected graph.
- TSP is **NP-hard** — the search space grows factorially with the number of cities, `(n-1)!/2` possible routes:

| Cities (n) | Possible Routes |
|---|---|
| 5 | 12 |
| 10 | 181,440 |
| 15 | 43,589,145,600 |
| 20 | ~6.08 × 10¹⁶ |
| 50 | ~3.04 × 10⁶² |

Beyond a few dozen cities, brute-force search is physically impossible, which motivates the use of a **heuristic search method** — a Genetic Algorithm — and the need to **parallelize** it.

### Real-world applications
TSP-style routing shows up across many domains: courier/delivery logistics, public transit and airline network design, drone/warehouse robot path planning, PCB drilling tool paths, telecom packet routing, and municipal waste-collection/utility route planning.

## Why Parallelism?

- **Scalability issue:** traditional single-core execution can't keep up with the exponential search space of large TSP instances.
- **Heuristic cost:** GAs explore the space far more efficiently than brute force, but still require massive numbers of iterations (generations) to converge.
- **The case for parallelism:** distributing fitness evaluation and evolution across cores and nodes significantly reduces wall-clock time — making parallelism the only practical path for large-scale optimization.

## Genetic Algorithm Design

The core evolutionary loop follows the standard GA cycle: **Population → Fitness → Selection → Crossover → Mutation**, repeated for multiple generations until a stopping criterion is met.

- **Chromosome representation:** a route is encoded as a permutation of city IDs, where each city appears exactly once (e.g., `1 → 4 → 2 → 5 → 3 → 1`).
- **Fitness function:** `Fitness = 1 / Total Distance` — the goal is to minimize total route distance, so lower distance yields higher fitness.
- **Selection:** the best-performing routes are chosen as parents for reproduction.
- **Crossover:** parent routes are combined to produce offspring routes.
- **Mutation:** cities are randomly swapped within a route to preserve genetic diversity and avoid premature convergence.

### Sequential baseline

A single-threaded implementation (initialize population → evaluate fitness → select parents → crossover/mutate → generate next population → repeat) serves as the performance baseline. Its main limitations:

- Leaves modern multi-core hardware underutilized.
- Fitness evaluation cost grows quickly with population size and city count.
- Slow convergence on large-scale TSP instances.

## Parallel Architecture

The project uses a **two-level hybrid parallelism strategy** to maximize hardware utilization on multi-core clusters while minimizing communication overhead.

### Level 1 — MPI Island Model

- **Inter-node** parallelism. The total population is partitioned into independent **islands** (sub-populations), one per MPI process/rank.
- Each MPI process evolves its local island **concurrently** and independently.
- **Migration:** the islands form a ring. Every 50 generations each one sends a copy of its best route to the next island with `MPI_Sendrecv`, where it replaces the worst route. This spreads good solutions without making every island the same.
- **Final result:** `MPI_Allreduce` with `MPI_MINLOC` finds the island with the shortest route, so the reported answer is the best of all islands.
- Migration frequency and volume are **tunable** parameters that trade off search quality against communication overhead.

### Level 2 — OpenMP Threads

- **Intra-node** (shared-memory) parallelism. Within each MPI process, multiple OpenMP threads accelerate fitness evaluation and genetic operators.
- Fitness evaluation — computing the total route distance for thousands of chromosomes — is the most computationally expensive phase of the GA, making it the primary target for thread-level parallelism:

```cpp
#pragma omp parallel
{
    mt19937& rng = rngs[omp_get_thread_num()];
    #pragma omp for schedule(static)
    for (int i = 1; i < islandSize; i++) breed(now, next, i, cities, rng);
}
```

- Selection, crossover, mutation and scoring all happen inside this loop. Each thread keeps its own random generator.
- Routes live in one block of memory, and two populations are swapped each generation. Nothing is allocated or copied while the threads work, which is what used to limit the speedup.

## Performance Analysis

Two standard metrics are used to quantify parallel performance:

- **Speedup:** `S = T_seq / T_par` — how much faster the parallel version is versus the sequential baseline (ideal speedup is linear).
- **Efficiency:** `E = S / N` — the fraction of processing power usefully utilized across `N` processors (ideal efficiency is 1.0 / 100%).

### Measured results

200 cities, population 4000, 1000 generations, on a laptop with an Intel Core i5-12450HX (8 cores: 4 fast, 4 efficient). Median of 2 rounds, compared with `sequential.cpp`, which runs the same algorithm code. Reproduce with `./benchmark.sh`.

| Islands x threads | Workers | Time (s) | Speedup | Efficiency | Best distance |
|---|---|---|---|---|---|
| Sequential | 1 | 9.63 | 1.0x | 100% | 13638 |
| 1 x 1 | 1 | 9.50 | 1.0x | 101% | 14115 |
| 1 x 2 | 2 | 4.71 | 2.0x | 102% | 14018 |
| 1 x 4 | 4 | 2.78 | 3.5x | 87% | 13521 |
| 1 x 8 | 8 | 2.78 | 3.5x | 43% | 13159 |
| 2 x 4 | 8 | 2.60 | 3.7x | 46% | 14108 |
| 4 x 2 | 8 | 1.66 | 5.8x | 72% | 14487 |
| 8 x 1 | 8 | 1.62 | **6.0x** | 74% | 15893 |

- **Islands scale better than threads here.** Threads must wait for each other every generation, so the slower cores hold back the fast ones. Islands only meet every 50 generations.
- **More islands gave longer routes.** Eight islands have only 500 routes each, so each one explores less. Four islands with two threads are a good balance: 5.8x faster, with a route about 6% longer than the sequential one.
- Best distances come from a single seed per setup, so small differences between them are chance.
- All runs used one machine. Runs across several machines have not been measured.

## Bottlenecks & Proposed Optimizations

| Bottleneck | Proposed Optimization |
|---|---|
| **Communication overhead** — frequent migration can saturate network bandwidth and increase latency | **Migration tuning** — optimize frequency/volume of exchanged individuals |
| **Load imbalance** — islands converge at different rates, leaving processors idle during synchronization | **Asynchronous communication** — overlap MPI migration with local GA computation to hide latency |
| **Synchronization costs** — global barriers during migration limit scalability | **Vectorization** — use SIMD instructions to accelerate fitness/distance calculations |

## Future Work

- **GPU acceleration:** explore CUDA to parallelize fitness evaluation across thousands of cores.
- **Adaptive parameters:** implement dynamic mutation and crossover rates to improve convergence.
- **Advanced migration models:** test asynchronous migration strategies to further reduce MPI communication overhead.

## Build & Run

### Repository structure

| File | Description |
|---|---|
| [`ga.hpp`](./ga.hpp) | The genetic algorithm itself, shared by both programs |
| [`sequential.cpp`](./sequential.cpp) | Single-threaded GA baseline used to measure speedup |
| [`hybrid_mpi_openmp.cpp`](./hybrid_mpi_openmp.cpp) | Hybrid MPI (island model + migration) + OpenMP (parallel fitness evaluation) GA |
| [`benchmark.sh`](./benchmark.sh) | Runs every setup and prints the results table |
| [`Presentation.pdf`](./Presentation.pdf) | Design, methodology and performance results |

Default parameters (set as constants at the top of `ga.hpp`): **200 cities**, population **4000**, **1000 generations**, tournament size 5, migration every 50 generations.

### Requirements

- A C++ compiler with OpenMP support (GCC / MinGW-w64)
- An MPI implementation: **MS-MPI** on Windows (e.g. via MSYS2), or **OpenMPI** / **MPICH** on Linux

### Sequential baseline

```bash
g++ -O2 -std=c++17 sequential.cpp -o sequential
./sequential
```

### Hybrid MPI + OpenMP

```bash
mpicxx -O2 -std=c++17 -fopenmp hybrid_mpi_openmp.cpp -o hybrid_mpi_openmp

# e.g. 4 MPI islands, 4 OpenMP threads each
export OMP_NUM_THREADS=4
mpirun -np 4 ./hybrid_mpi_openmp
```

On Windows with MS-MPI, run with `mpiexec -n 4 hybrid_mpi_openmp.exe` (set `OMP_NUM_THREADS` first). Add the sequential time in seconds as an argument to print speedup and efficiency.

## Team

Project for the **Parallel and Distributed Systems** course.

- Ahmed Ashraf
- Rawan Hossam

**Instructor:** Rewaa Awaad

## License

No license file is currently present in this repository. Add a `LICENSE` file (e.g., MIT) if you intend for others to reuse this code.
