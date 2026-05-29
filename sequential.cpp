#include <iostream>
#include <vector>
#include <algorithm>
#include <random>
#include <cmath>
#include <chrono>
#include <limits>

using namespace std;

struct City {
    double x, y;
};

const int NUM_CITIES = 200;
const int POP_SIZE = 4000;
const int GENERATIONS = 1000;
const double MUTATION_RATE = 0.05;
const int TOURNAMENT_SIZE = 5;

vector<City> cities;
mt19937 rng(42);

double distanceBetween(const City& a, const City& b) {
    double dx = a.x - b.x;
    double dy = a.y - b.y;
    return sqrt(dx * dx + dy * dy);
}

double routeDistance(const vector<int>& route) {
    double total = 0.0;
    for (int i = 0; i < NUM_CITIES - 1; i++)
        total += distanceBetween(cities[route[i]], cities[route[i + 1]]);
    total += distanceBetween(cities[route[NUM_CITIES - 1]], cities[route[0]]);
    return total;
}

void generateCities() {
    uniform_real_distribution<double> dist(0.0, 1000.0);
    cities.resize(NUM_CITIES);
    for (int i = 0; i < NUM_CITIES; i++)
        cities[i] = {dist(rng), dist(rng)};
}

vector<int> createRandomRoute() {
    vector<int> route(NUM_CITIES);
    for (int i = 0; i < NUM_CITIES; i++) route[i] = i;
    shuffle(route.begin(), route.end(), rng);
    return route;
}

vector<vector<int>> initializePopulation() {
    vector<vector<int>> population(POP_SIZE);
    for (int i = 0; i < POP_SIZE; i++)
        population[i] = createRandomRoute();
    return population;
}

vector<double> evaluatePopulation(const vector<vector<int>>& population) {
    vector<double> distances(POP_SIZE);
    for (int i = 0; i < POP_SIZE; i++)
        distances[i] = routeDistance(population[i]);
    return distances;
}

int tournamentSelection(const vector<double>& distances) {
    uniform_int_distribution<int> indexDist(0, POP_SIZE - 1);
    int bestIndex = indexDist(rng);
    double bestDistance = distances[bestIndex];
    for (int i = 1; i < TOURNAMENT_SIZE; i++) {
        int candidate = indexDist(rng);
        if (distances[candidate] < bestDistance) {
            bestIndex = candidate;
            bestDistance = distances[candidate];
        }
    }
    return bestIndex;
}

vector<int> crossover(const vector<int>& parent1, const vector<int>& parent2) {
    uniform_int_distribution<int> cutDist(0, NUM_CITIES - 1);
    int start = cutDist(rng);
    int end = cutDist(rng);
    if (start > end) swap(start, end);
    vector<int> child(NUM_CITIES, -1);
    vector<bool> used(NUM_CITIES, false);
    for (int i = start; i <= end; i++) {
        child[i] = parent1[i];
        used[parent1[i]] = true;
    }
    int currentIndex = (end + 1) % NUM_CITIES;
    for (int i = 0; i < NUM_CITIES; i++) {
        int city = parent2[(end + 1 + i) % NUM_CITIES];
        if (!used[city]) {
            child[currentIndex] = city;
            used[city] = true;
            currentIndex = (currentIndex + 1) % NUM_CITIES;
        }
    }
    return child;
}

void mutate(vector<int>& route) {
    uniform_real_distribution<double> probDist(0.0, 1.0);
    if (probDist(rng) < MUTATION_RATE) {
        uniform_int_distribution<int> indexDist(0, NUM_CITIES - 1);
        int i = indexDist(rng);
        int j = indexDist(rng);
        swap(route[i], route[j]);
    }
}

int findBestIndex(const vector<double>& distances) {
    int bestIndex = 0;
    double bestDistance = distances[0];
    for (int i = 1; i < POP_SIZE; i++) {
        if (distances[i] < bestDistance) {
            bestDistance = distances[i];
            bestIndex = i;
        }
    }
    return bestIndex;
}

int main() {
    cout << "Sequential Genetic Algorithm for TSP" << endl;
    generateCities();
    vector<vector<int>> population = initializePopulation();
    auto startTime = chrono::high_resolution_clock::now();
    double globalBestDistance = numeric_limits<double>::max();
    vector<int> globalBestRoute;

    for (int generation = 0; generation < GENERATIONS; generation++) {
        vector<double> distances = evaluatePopulation(population);
        int bestIndex = findBestIndex(distances);
        if (distances[bestIndex] < globalBestDistance) {
            globalBestDistance = distances[bestIndex];
            globalBestRoute = population[bestIndex];
        }
        vector<vector<int>> newPopulation;
        newPopulation.push_back(population[bestIndex]);
        while ((int)newPopulation.size() < POP_SIZE) {
            int p1 = tournamentSelection(distances);
            int p2 = tournamentSelection(distances);
            vector<int> child = crossover(population[p1], population[p2]);
            mutate(child);
            newPopulation.push_back(child);
        }
        population = newPopulation;
        if (generation % 50 == 0)
            cout << "Generation " << generation << " | Best Distance = " << globalBestDistance << endl;
    }

    auto endTime = chrono::high_resolution_clock::now();
    double executionTime = chrono::duration<double>(endTime - startTime).count();
    cout << "\nFinal Best Distance: " << globalBestDistance << endl;
    cout << "Execution Time: " << executionTime << " seconds" << endl;
    return 0;
}