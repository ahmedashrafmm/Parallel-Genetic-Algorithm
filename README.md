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
  - [Level 2 — OpenMP Fitness Evaluation](#level-2--openmp-fitness-evaluation)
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
- **Migration:** islands periodically exchange their best individuals via `MPI_Send`/`MPI_Recv`, preventing premature convergence and maintaining genetic diversity across the global population.
- Migration frequency and volume are **tunable** parameters that trade off search quality against communication overhead.

### Level 2 — OpenMP Fitness Evaluation

- **Intra-node** (shared-memory) parallelism. Within each MPI process, multiple OpenMP threads accelerate fitness evaluation and genetic operators.
- Fitness evaluation — computing the total route distance for thousands of chromosomes — is the most computationally expensive phase of the GA, making it the primary target for thread-level parallelism:

```c
#pragma omp parallel for
for (int i = 0; i < pop_size; i++) {
    pop[i].fitness = calc_dist(pop[i]);
}
```

- This eliminates idle cores within a node, accelerates crossover/mutation, and reduces the time spent per generation.

## Performance Analysis

Two standard metrics are used to quantify parallel performance:

- **Speedup:** `S = T_seq / T_par` — how much faster the parallel version is versus the sequential baseline (ideal speedup is linear).
- **Efficiency:** `E = S / N` — the fraction of processing power usefully utilized across `N` processors (ideal efficiency is 1.0 / 100%).

**Key observation:** the hybrid MPI + OpenMP model shows strong scalability — speedup increases as more processors are added, though efficiency drops slightly at higher processor counts due to inter-node communication overhead from MPI migration.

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
| [`sequential.cpp`](./sequential.cpp) | Single-threaded GA baseline used to measure speedup |
| [`hybrid_mpi_openmp.cpp`](./hybrid_mpi_openmp.cpp) | Hybrid MPI (island model + migration) + OpenMP (parallel fitness evaluation) GA |
| [`Presentation.pdf`](./Presentation.pdf) | Design, methodology and performance results |

Default parameters (set as constants at the top of each file): **200 cities**, population **4000**, **1000 generations**, tournament size 5, migration every 50 generations.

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

On Windows with MS-MPI, run with `mpiexec -n 4 hybrid_mpi_openmp.exe` (set `OMP_NUM_THREADS` first).

## Team

Project for the **Parallel and Distributed Systems** course.

- Ahmed Ashraf
- Rawan Hossam

**Instructor:** Rewaa Awaad

## License

No license file is currently present in this repository. Add a `LICENSE` file (e.g., MIT) if you intend for others to reuse this code.
