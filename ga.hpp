// The genetic algorithm itself, shared by the sequential and the hybrid program,
// so that a speedup measurement compares the same work.
#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

const int NUM_CITIES = 200;
const int GLOBAL_POP_SIZE = 4000;
const int GENERATIONS = 1000;
const double MUTATION_RATE = 0.05;
const int TOURNAMENT_SIZE = 5;
const int MIGRATION_INTERVAL = 50;

struct City { double x, y; };

inline std::vector<City> generateCities() {
    std::mt19937 rng(42); // same map in every run and on every process
    std::uniform_real_distribution<double> dist(0.0, 1000.0);
    std::vector<City> cities(NUM_CITIES);
    for (City& c : cities) { c.x = dist(rng); c.y = dist(rng); }
    return cities;
}

inline double routeDistance(const std::vector<City>& cities, const int* route) {
    double total = 0.0;
    for (int i = 0; i < NUM_CITIES; i++) {
        const City& a = cities[route[i]];
        const City& b = cities[route[(i + 1) % NUM_CITIES]];
        total += std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y));
    }
    return total;
}

// All routes sit in one block of memory, one after another. Two populations are kept and
// swapped each generation, so no route is allocated or copied while the threads are working.
struct Population {
    int size;
    std::vector<int> genes;
    std::vector<double> distance;

    explicit Population(int n) : size(n), genes((size_t)n * NUM_CITIES), distance(n) {}
    int* route(int i) { return genes.data() + (size_t)i * NUM_CITIES; }
    const int* route(int i) const { return genes.data() + (size_t)i * NUM_CITIES; }
    int best() const { return std::min_element(distance.begin(), distance.end()) - distance.begin(); }
    int worst() const { return std::max_element(distance.begin(), distance.end()) - distance.begin(); }
};

inline void randomize(Population& pop, const std::vector<City>& cities, std::mt19937& rng) {
    for (int i = 0; i < pop.size; i++) {
        std::iota(pop.route(i), pop.route(i) + NUM_CITIES, 0);
        std::shuffle(pop.route(i), pop.route(i) + NUM_CITIES, rng);
        pop.distance[i] = routeDistance(cities, pop.route(i));
    }
}

inline int tournament(const Population& pop, std::mt19937& rng) {
    std::uniform_int_distribution<int> pick(0, pop.size - 1);
    int best = pick(rng);
    for (int i = 1; i < TOURNAMENT_SIZE; i++) {
        int candidate = pick(rng);
        if (pop.distance[candidate] < pop.distance[best]) best = candidate;
    }
    return best;
}

// Order crossover: keep a slice of the first parent, fill the rest in the second parent's order.
inline void crossover(const int* p1, const int* p2, int* child, std::mt19937& rng) {
    std::uniform_int_distribution<int> cut(0, NUM_CITIES - 1);
    int start = cut(rng), end = cut(rng);
    if (start > end) std::swap(start, end);

    bool used[NUM_CITIES] = {};
    for (int i = start; i <= end; i++) { child[i] = p1[i]; used[p1[i]] = true; }

    int cur = (end + 1) % NUM_CITIES;
    for (int i = 0; i < NUM_CITIES; i++) {
        int city = p2[(end + 1 + i) % NUM_CITIES];
        if (!used[city]) { child[cur] = city; cur = (cur + 1) % NUM_CITIES; }
    }
}

inline void mutate(int* route, std::mt19937& rng) {
    if (std::uniform_real_distribution<double>(0.0, 1.0)(rng) < MUTATION_RATE) {
        std::uniform_int_distribution<int> pick(0, NUM_CITIES - 1);
        std::swap(route[pick(rng)], route[pick(rng)]);
    }
}

// Breeds route i of the next generation and scores it.
inline void breed(const Population& now, Population& next, int i, const std::vector<City>& cities, std::mt19937& rng) {
    crossover(now.route(tournament(now, rng)), now.route(tournament(now, rng)), next.route(i), rng);
    mutate(next.route(i), rng);
    next.distance[i] = routeDistance(cities, next.route(i));
}

// The best route always survives unchanged, as route 0 of the next generation.
inline void keepBest(const Population& now, Population& next) {
    int b = now.best();
    std::copy(now.route(b), now.route(b) + NUM_CITIES, next.route(0));
    next.distance[0] = now.distance[b];
}

// Every city exactly once.
inline bool isValidRoute(const int* route) {
    std::vector<bool> seen(NUM_CITIES, false);
    for (int i = 0; i < NUM_CITIES; i++) {
        if (route[i] < 0 || route[i] >= NUM_CITIES || seen[route[i]]) return false;
        seen[route[i]] = true;
    }
    return true;
}
