//runs on one CPU core 


#include <iostream>
#include <vector>
#include <algorithm>
#include <random>
#include <cmath>
#include <chrono>
#include <limits>

using namespace std;

struct City {
    double x, y;       // Defines a City as a coordinate pair on a 2D plane
};

const int NUM_CITIES = 200;   // Number of cities in the TSP route
const int POP_SIZE = 4000;     // Total candidate routes (chromosomes) in memory
const int GENERATIONS = 1000;  // Number of iterations the algorithm will run
const double MUTATION_RATE = 0.05; // 5% chance a child route will mutate
const int TOURNAMENT_SIZE = 5;  // Number of parent candidates picked for selection battles

vector<City> cities;    // Global container storing the coordinates of all cities
mt19937 rng(42);       // Mersenne Twister random engine seeded with a fixed number (42)

double distanceBetween(const City& a, const City& b) {
    double dx = a.x - b.x;
    double dy = a.y - b.y;
    return sqrt(dx * dx + dy * dy);  // Calculates standard Euclidean distance between two cities
}

double routeDistance(const vector<int>& route) {
    double total = 0.0;
    // Sums the distances between sequential cities in the route vector
    for (int i = 0; i < NUM_CITIES - 1; i++)
        total += distanceBetween(cities[route[i]], cities[route[i + 1]]);
        // Adds the distance back from the final city to the starting city to complete the loop
    total += distanceBetween(cities[route[NUM_CITIES - 1]], cities[route[0]]);
    return total;
}

void generateCities() {
    uniform_real_distribution<double> dist(0.0, 1000.0);  // Sets bounds for random city coordinates
    cities.resize(NUM_CITIES); // Resizes the global cities vector to hold the specified number of cities
    for (int i = 0; i < NUM_CITIES; i++) 
        cities[i] = {dist(rng), dist(rng)};   // Spawns 200 cities randomly inside a 1000x1000 grid
          // The random number generator is seeded with a fixed value to ensure reproducibility of results
        
}

vector<int> createRandomRoute() {
    vector<int> route(NUM_CITIES); // Initializes a vector to hold the city IDs for a route
    for (int i = 0; i < NUM_CITIES; i++) route[i] = i;  // Fills vector with sequential IDs (0, 1, 2...)
    shuffle(route.begin(), route.end(), rng); // Randomly shuffles the city IDs to create a random route (tell the algorithm in what range it hould huffle randomly uing rng enuring every city i viited only once )
    return route; // Returns a new random route (chromosome) for the TSP solution
}

vector<vector<int>> initializePopulation() {
    vector<vector<int>> population(POP_SIZE);  // Pre-allocates space for 4000 total routes
    for (int i = 0; i < POP_SIZE; i++)  // Fills the population vector with random routes by calling createRandomRoute() for each entry
        population[i] = createRandomRoute(); // Each route is a random permutation of city IDs, representing a candidate solution to the TSP
    return population;
}

vector<double> evaluatePopulation(const vector<vector<int>>& population) {
    vector<double> distances(POP_SIZE); // Initializes a vector to hold the total distance for each route in the population
    for (int i = 0; i < POP_SIZE; i++) // Iterates through each route in the population and calculates its total distance using the routeDistance() function
        distances[i] = routeDistance(population[i]); // Measures the total distance for all 4000 routes
    return distances;
}

int tournamentSelection(const vector<double>& distances) {
    uniform_int_distribution<int> indexDist(0, POP_SIZE - 1); // Creates a distribution to randomly select indices from the population
    int bestIndex = indexDist(rng); // Pick a random route index as the initial favorite
    double bestDistance = distances[bestIndex]; // Retrieves the distance of the initially selected route to compare against others in the tournament
     // Conducts a tournament by randomly selecting a few more routes and comparing their distances to find the best one
    for (int i = 1; i < TOURNAMENT_SIZE; i++) {
        int candidate = indexDist(rng); // Randomly selects another route index to compete in the tournament
         // If the candidate route has a shorter distance than the current best, it becomes the new best    
        if (distances[candidate] < bestDistance) {  
            bestIndex = candidate;
            bestDistance = distances[candidate]; // Updates the best index and distance if a better candidate is found in the tournament
        }
    }
    return bestIndex;
} 

// Ordered Crossover (OX1) to avoid duplicate cities in a child's route
vector<int> crossover(const vector<int>& parent1, const vector<int>& parent2) { // Takes two parent routes and produces a child route by combining segments of the parents
    uniform_int_distribution<int> cutDist(0, NUM_CITIES - 1);  // Creates a distribution to randomly select crossover points within the route
    int start = cutDist(rng);     // Randomly selects the starting index for the crossover segment
    int end = cutDist(rng);      // Randomly selects the ending index for the crossover segment
     // Ensures that the start index is less than the end index to define a valid segment of the route
    if (start > end) swap(start, end);
    vector<int> child(NUM_CITIES, -1);        // Initializes a child route with -1 to indicate unassigned cities
    vector<bool> used(NUM_CITIES, false);    // Tracks which cities have already been included in the child route to prevent duplicates
     // Copies a segment from parent1 into the child route and marks those cities as used
    for (int i = start; i <= end; i++) {
        child[i] = parent1[i];  // Copies the city from parent1 at index i into the child route
        used[parent1[i]] = true; // Marks the cities from the copied segment as used
    }
    int currentIndex = (end + 1) % NUM_CITIES; // Starts filling the child route from the position immediately after the copied segment
     // Fills the remaining positions in the child route with cities from parent2 in the order they appear, skipping any cities that have already been used to maintain a valid TSP route without duplicates
    for (int i = 0; i < NUM_CITIES; i++) { 
        int city = parent2[(end + 1 + i) % NUM_CITIES]; // Iterates through parent2 starting from the position after the copied segment, wrapping around to the beginning of the route
        if (!used[city]) {
            child[currentIndex] = city;  // If the city from parent2 has not already been used in the child route, it is added to the child at the current index
            used[city] = true;  
            currentIndex = (currentIndex + 1) % NUM_CITIES; // Moves to the next index in the child route, wrapping around to the beginning if necessary
        }
    }
    return child;
}

void mutate(vector<int>& route) { // Mutates a route by randomly swapping two cities with a certain probability defined by MUTATION_RATE
     // Creates a distribution to determine whether a mutation should occur based on the defined mutation rate
    uniform_real_distribution<double> probDist(0.0, 1.0); // Generates a random number between 0 and 1 to decide if mutation should happen
    if (probDist(rng) < MUTATION_RATE) { // If the generated random number is less than the mutation rate, a mutation will occur
         // Creates a distribution to randomly select two indices in the route for swapping cities
        uniform_int_distribution<int> indexDist(0, NUM_CITIES - 1); // Randomly selects two indices in the route to swap cities for mutation
         // Swaps the cities at the two randomly selected indices to create a mutation in the route that may help escape local minima in the search space
        int i = indexDist(rng); // Randomly selects the first index for mutation
        int j = indexDist(rng); // Randomly selects the second index for mutation
         // Swaps the cities at indices i and j in the route to create a new variation of the route 
        swap(route[i], route[j]);
    } // If the generated random number is greater than or equal to the mutation rate, no mutation occurs and the route remains unchanged 
}

int findBestIndex(const vector<double>& distances) {  // Finds the index of the route with the shortest distance in the population by iterating through the distances vector
     // Initializes variables to track the best index and its corresponding distance    
    int bestIndex = 0;  // Starts with the assumption that the first route is the best
    double bestDistance = distances[0];  // Initializes the best distance to the distance of the first route for comparison
     // Iterates through the distances of all routes in the population to find the one with the shortest distance   
    for (int i = 1; i < POP_SIZE; i++) {  // Starts from index 1 since index 0 is already considered as the initial best
         // If a route with a shorter distance is found, updates the best index and best distance accordingly
        if (distances[i] < bestDistance) {  // Compares the distance of the current route with the best distance found so far
            bestDistance = distances[i];
            bestIndex = i;
        }
    }
    return bestIndex; 
}

int main() {
    cout << "Sequential Genetic Algorithm for TSP" << endl; // Generates random cities and initializes the population of routes before starting the genetic algorithm loop
     // Generates random cities with coordinates and initializes the population of candidate routes before starting the genetic algorithm
    generateCities();
    vector<vector<int>> population = initializePopulation(); // Initializes the population with random routes and starts the timer to measure execution time of the genetic algorithm loop
     // Starts the timer to measure the execution time of the genetic algorithm loop
    auto startTime = chrono::high_resolution_clock::now(); // Initializes variables to track the best distance and route found during the genetic algorithm iterations
    double globalBestDistance = numeric_limits<double>::max(); // Initializes the best distance to the maximum possible value to ensure any valid route found will be better
    vector<int> globalBestRoute;  // Main loop of the genetic algorithm that iterates for a specified number of generations, performing selection, crossover, and mutation to evolve the population of routes towards better solutions
     // Main loop of the genetic algorithm that iterates for a specified number of generations to evolve

    for (int generation = 0; generation < GENERATIONS; generation++) {
        vector<double> distances = evaluatePopulation(population); // Evaluates the current population of routes to calculate their total distances, which will be used for selection and tracking the best solution
         // Finds the index of the best route in the current population and updates the global best distance and route if a better solution is found    
        int bestIndex = findBestIndex(distances);
        if (distances[bestIndex] < globalBestDistance) {
            globalBestDistance = distances[bestIndex];
            globalBestRoute = population[bestIndex];  // Updates the global best route if a better solution is found in the current generation
        }
        vector<vector<int>> newPopulation;  // Initializes a new population vector to hold the next generation of routes after selection, crossover, and mutation
         // Elitism: directly carries the best route from the current generation to the new population to ensure the best solution is not lost in the next generation   
        newPopulation.push_back(population[bestIndex]);  // Fills the new population by repeatedly selecting parents through tournament selection, performing crossover to create a child route, and applying mutation to introduce variation until the new population is fully populated with the specified number of routes
        while ((int)newPopulation.size() < POP_SIZE) {  //  Continues to fill the new population until it reaches the defined population size by creating new child routes through selection, crossover, and mutation
             // Selects two parent routes using tournament selection based on their distances to create a child route through crossover and mutation    
            int p1 = tournamentSelection(distances);  // Selects the first parent index using tournament selection based on the distances of the current population
            int p2 = tournamentSelection(distances);  // Selects the second parent index using tournament selection based on the distances of the current population
             // Creates a child route by performing crossover between the two selected parent routes and then applies mutation to introduce variation in the child route before adding it to the new population 
            vector<int> child = crossover(population[p1], population[p2]);
            mutate(child);
            newPopulation.push_back(child);  // Adds the newly created child route to the new population vector, which will replace the old population for the next generation
        }
        population = newPopulation;
        if (generation % 50 == 0)  // Prints the current generation number and the best distance found so far every 50 generations to track the progress of the genetic algorithm
            cout << "Generation " << generation << " | Best Distance = " << globalBestDistance << endl;  // Outputs the current generation and the best distance found so far every 50 generations to monitor the progress of the algorithm
    }

    auto endTime = chrono::high_resolution_clock::now();  // Stops the timer after the genetic algorithm loop has completed and calculates the total execution time by taking the difference between the end time and start time, then outputs the final best distance found and the total execution time in seconds
     // Calculates the total execution time of the genetic algorithm by taking the difference between the end time and start time, and outputs the final best distance found along with the execution time in seconds   
    double executionTime = chrono::duration<double>(endTime - startTime).count();
    cout << "\nFinal Best Distance: " << globalBestDistance << endl;  // Outputs the final best distance found after all generations have been processed
    cout << "Execution Time: " << executionTime << " seconds" << endl;  // Outputs the total execution time of the genetic algorithm in seconds to provide insight into the performance of the sequential implementation
    return 0;
}