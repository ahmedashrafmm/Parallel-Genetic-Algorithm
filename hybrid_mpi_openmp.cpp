#include <iostream>
#include <vector>
#include <algorithm>
#include <random>
#include <cmath>
#include <limits>
#include <mpi.h>
#include <omp.h>

using namespace std;

struct City { double x, y; };

const int NUM_CITIES = 200;
const int GLOBAL_POP_SIZE = 4000;
const int GENERATIONS = 1000;
const double MUTATION_RATE = 0.05;
const int TOURNAMENT_SIZE = 5;
const int MIGRATION_INTERVAL = 50;

vector<City> cities;
mt19937 rng;

double distanceBetween(const City& a, const City& b) {
    double dx = a.x - b.x, dy = a.y - b.y;
    return sqrt(dx*dx + dy*dy);
}

double routeDistance(const vector<int>& route) {
    double total = 0.0;
    for (int i = 0; i < NUM_CITIES - 1; i++)
        total += distanceBetween(cities[route[i]], cities[route[i+1]]);
    total += distanceBetween(cities[route[NUM_CITIES-1]], cities[route[0]]);
    return total;
}

void generateCities() {
    mt19937 cityRng(42);
    uniform_real_distribution<double> dist(0.0, 1000.0);
    cities.resize(NUM_CITIES);
    for (int i = 0; i < NUM_CITIES; i++)
        cities[i] = {dist(cityRng), dist(cityRng)};
}

vector<int> createRandomRoute() {
    vector<int> route(NUM_CITIES);
    for (int i = 0; i < NUM_CITIES; i++) route[i] = i;
    shuffle(route.begin(), route.end(), rng);
    return route;
}

vector<vector<int>> initializePopulation(int popSize) {
    vector<vector<int>> population(popSize);
    for (int i = 0; i < popSize; i++)
        population[i] = createRandomRoute();
    return population;
}

vector<double> evaluatePopulation(const vector<vector<int>>& population) {
    int popSize = population.size();
    vector<double> distances(popSize);
    #pragma omp parallel for
    for (int i = 0; i < popSize; i++)
        distances[i] = routeDistance(population[i]);
    return distances;
}

int tournamentSelection(const vector<double>& distances, mt19937& localRng) {
    uniform_int_distribution<int> indexDist(0, distances.size() - 1);
    int bestIndex = indexDist(localRng);
    double bestDistance = distances[bestIndex];
    for (int i = 1; i < TOURNAMENT_SIZE; i++) {
        int candidate = indexDist(localRng);
        if (distances[candidate] < bestDistance) {
            bestIndex = candidate;
            bestDistance = distances[candidate];
        }
    }
    return bestIndex;
}

vector<int> crossover(const vector<int>& p1, const vector<int>& p2, mt19937& localRng) {
    uniform_int_distribution<int> cutDist(0, NUM_CITIES - 1);
    int start = cutDist(localRng), end = cutDist(localRng);
    if (start > end) swap(start, end);
    vector<int> child(NUM_CITIES, -1);
    vector<bool> used(NUM_CITIES, false);
    for (int i = start; i <= end; i++) { child[i] = p1[i]; used[p1[i]] = true; }
    int cur = (end + 1) % NUM_CITIES;
    for (int i = 0; i < NUM_CITIES; i++) {
        int city = p2[(end + 1 + i) % NUM_CITIES];
        if (!used[city]) { child[cur] = city; used[city] = true; cur = (cur+1)%NUM_CITIES; }
    }
    return child;
}

void mutate(vector<int>& route, mt19937& localRng) {
    uniform_real_distribution<double> prob(0.0, 1.0);
    if (prob(localRng) < MUTATION_RATE) {
        uniform_int_distribution<int> idx(0, NUM_CITIES - 1);
        swap(route[idx(localRng)], route[idx(localRng)]);
    }
}

int findBestIndex(const vector<double>& distances) {
    return min_element(distances.begin(), distances.end()) - distances.begin();
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    rng.seed(42 + rank);
    generateCities();

    int localPopSize = GLOBAL_POP_SIZE / size;
    vector<vector<int>> population = initializePopulation(localPopSize);

    double globalBestDistance = numeric_limits<double>::max();
    vector<int> globalBestRoute(NUM_CITIES); // Initialize with space to prevent crash

    double commTime = 0.0;
    double startTime = MPI_Wtime();

    for (int generation = 0; generation < GENERATIONS; generation++) {
        vector<double> distances = evaluatePopulation(population);
        int bestIdx = findBestIndex(distances);

        if (distances[bestIdx] < globalBestDistance) {
            globalBestDistance = distances[bestIdx];
            globalBestRoute = population[bestIdx];
        }

        // Migration every MIGRATION_INTERVAL generations
        if (generation % MIGRATION_INTERVAL == 0 && size > 1) {
            double commStart = MPI_Wtime();
            MPI_Bcast(globalBestRoute.data(), NUM_CITIES, MPI_INT, 0, MPI_COMM_WORLD);
            population[0] = globalBestRoute;
            commTime += MPI_Wtime() - commStart;
        }

        // Create new generation
        int threads = omp_get_max_threads();
        vector<mt19937> threadRngs(threads);
        for (int t = 0; t < threads; t++) threadRngs[t].seed(42 + rank + generation * 100 + t);

        vector<vector<int>> newPopulation(localPopSize);
        newPopulation[0] = population[bestIdx];

        #pragma omp parallel for
        for (int i = 1; i < localPopSize; i++) {
            int tid = omp_get_thread_num();
            int p1 = tournamentSelection(distances, threadRngs[tid]);
            int p2 = tournamentSelection(distances, threadRngs[tid]);
            vector<int> child = crossover(population[p1], population[p2], threadRngs[tid]);
            mutate(child, threadRngs[tid]);
            newPopulation[i] = child;
        }
        population = newPopulation;

        if (rank == 0 && generation % 50 == 0)
            cout << "Generation " << generation << " | Best Distance = " << globalBestDistance << endl;
    }

    double endTime = MPI_Wtime();
    MPI_Barrier(MPI_COMM_WORLD); // Synchronize all ranks before printing

    if (rank == 0) {
        double execTime = endTime - startTime;
        double sequentialTime = 6.86521; // Baseline from your sequential run
        
        int totalCores = size * omp_get_max_threads(); 
        double speedup = sequentialTime / execTime;
        double efficiency = speedup / totalCores;

        cout << "\n===================================" << endl;
        cout << "Final Best Distance: " << globalBestDistance << endl;
        cout << "Execution Time: " << execTime << " seconds" << endl;
        cout << "Communication Time: " << commTime << " seconds" << endl;
        cout << "-----------------------------------" << endl;
        cout << "Speedup: " << speedup << "x" << endl;
        cout << "Efficiency: " << efficiency * 100 << "%" << endl;
        cout << "===================================" << endl;
    }

    MPI_Finalize();
    return 0;
}