// Single-threaded genetic algorithm: the baseline that speedup is measured against.
#include <chrono>
#include <iostream>
#include <utility>

#include "ga.hpp"

using namespace std;

int main() {
    cout << "Sequential Genetic Algorithm for TSP" << endl;
    const vector<City> cities = generateCities();
    mt19937 rng(42);

    Population now(GLOBAL_POP_SIZE), next(GLOBAL_POP_SIZE);
    randomize(now, cities, rng);

    auto start = chrono::steady_clock::now();
    for (int generation = 1; generation <= GENERATIONS; generation++) {
        keepBest(now, next);
        for (int i = 1; i < now.size; i++) breed(now, next, i, cities, rng);
        swap(now, next);

        if (generation % 100 == 0)
            cout << "Generation " << generation << " | Best Distance = " << now.distance[now.best()] << endl;
    }
    double seconds = chrono::duration<double>(chrono::steady_clock::now() - start).count();

    cout << "\nFinal Best Distance: " << now.distance[now.best()] << endl;
    cout << "Valid Route: " << (isValidRoute(now.route(now.best())) ? "yes" : "NO") << endl;
    cout << "Execution Time: " << seconds << " seconds" << endl;
    return 0;
}
