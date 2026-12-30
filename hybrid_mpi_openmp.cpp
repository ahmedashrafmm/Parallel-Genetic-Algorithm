// Hybrid genetic algorithm. Each MPI process is an island with its own share of the
// population, and OpenMP threads breed that island's routes.
#include <cstdlib>
#include <iostream>
#include <utility>

#include <mpi.h>
#include <omp.h>

#include "ga.hpp"

using namespace std;

// Islands form a ring. Each one sends a copy of its best route to the next island, and the
// route arriving from the previous island replaces its own worst route.
void migrate(Population& pop, const vector<City>& cities, int rank, int size) {
    int to = (rank + 1) % size, from = (rank + size - 1) % size;
    vector<int> arriving(NUM_CITIES);
    MPI_Sendrecv(pop.route(pop.best()), NUM_CITIES, MPI_INT, to, 0,
                 arriving.data(), NUM_CITIES, MPI_INT, from, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    int w = pop.worst();
    copy(arriving.begin(), arriving.end(), pop.route(w));
    pop.distance[w] = routeDistance(cities, pop.route(w));
}

// Usage: hybrid_mpi_openmp [sequential time in seconds]
// With the sequential time measured on the same machine, it also prints speedup and efficiency.
int main(int argc, char** argv) {
    int provided; // only the main thread talks to MPI
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const vector<City> cities = generateCities();
    const int threads = omp_get_max_threads();

    // One random generator per thread, each with its own seed, kept for the whole run.
    vector<mt19937> rngs;
    for (int t = 0; t < threads; t++) {
        seed_seq seed{42, rank, t};
        rngs.emplace_back(seed);
    }

    // Share out the population; the first islands take any remainder.
    const int islandSize = GLOBAL_POP_SIZE / size + (rank < GLOBAL_POP_SIZE % size ? 1 : 0);
    Population now(islandSize), next(islandSize);
    randomize(now, cities, rngs[0]);

    double commTime = 0.0;
    MPI_Barrier(MPI_COMM_WORLD); // start the clock together
    const double start = MPI_Wtime();

    for (int generation = 1; generation <= GENERATIONS; generation++) {
        keepBest(now, next);
        #pragma omp parallel
        {
            mt19937& rng = rngs[omp_get_thread_num()];
            #pragma omp for schedule(static)
            for (int i = 1; i < islandSize; i++) breed(now, next, i, cities, rng);
        }
        swap(now, next);

        if (size > 1 && generation % MIGRATION_INTERVAL == 0 && generation < GENERATIONS) {
            double t = MPI_Wtime();
            migrate(now, cities, rank, size);
            commTime += MPI_Wtime() - t;
        }
    }

    // Find which island has the shortest route, and give that route to everyone.
    struct { double distance; int rank; } mine = {now.distance[now.best()], rank}, winner;
    MPI_Allreduce(&mine, &winner, 1, MPI_DOUBLE_INT, MPI_MINLOC, MPI_COMM_WORLD);
    vector<int> bestRoute(now.route(now.best()), now.route(now.best()) + NUM_CITIES);
    MPI_Bcast(bestRoute.data(), NUM_CITIES, MPI_INT, winner.rank, MPI_COMM_WORLD);

    // The run is only as fast as its slowest island.
    double times[2] = {MPI_Wtime() - start, commTime}, slowest[2];
    MPI_Reduce(times, slowest, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    vector<double> islands(size);
    MPI_Gather(&mine.distance, 1, MPI_DOUBLE, islands.data(), 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        cout << "Hybrid Genetic Algorithm for TSP: " << size << " islands x " << threads << " threads" << endl;
        for (int r = 0; r < size; r++) cout << "Island " << r << " | Best Distance = " << islands[r] << endl;
        cout << "\nFinal Best Distance: " << winner.distance << " (island " << winner.rank << ")" << endl;
        bool ok = isValidRoute(bestRoute.data()) && abs(routeDistance(cities, bestRoute.data()) - winner.distance) < 1e-6;
        cout << "Valid Route: " << (ok ? "yes" : "NO") << endl;
        cout << "Execution Time: " << slowest[0] << " seconds" << endl;
        cout << "Communication Time: " << slowest[1] << " seconds (includes waiting for slower islands)" << endl;
        if (argc > 1) {
            double speedup = atof(argv[1]) / slowest[0];
            cout << "Speedup: " << speedup << "x" << endl;
            cout << "Efficiency: " << 100 * speedup / (size * threads) << "%" << endl;
        }
    }

    MPI_Finalize();
    return 0;
}
