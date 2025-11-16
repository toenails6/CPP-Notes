#include <iostream>
#include <vector>
#include <thread>
#include <mutex>
#include <chrono>

using Matrix = std::vector<std::vector<double>>; 

// Function that initializes a matrix with random values. 
Matrix initMatrix(size_t rows, size_t cols){
    Matrix matrix(rows, std::vector<double>(cols, 0)); 
    for (size_t i = 0; i < rows; i++){
        for(size_t j = 0; j < cols; j++){
            matrix[i][j] = static_cast<double>(rand()) / RAND_MAX;
        }
    }
    return matrix; 
}

// Single-Threaded Matrix Multiplication (Baseline). 
Matrix matrixMultiply_singleThread(const Matrix& A, const Matrix& B){
    size_t m = A.size(); 
    size_t n = A[0].size(); 
    size_t p = B[0].size(); 
    Matrix C(m, std::vector<double>(p, 0.0)); 

    for (size_t i = 0; i < m; i++){
        for (size_t j = 0; j < p; j++){
            for (size_t k = 0; k < n; k++){
                C[i][j] += A[i][k] * B[k][j]; 
            }
        }
    }
    return C; 
}

// Multiply a range of rows of a matrix. 
void multiplyRows(
    const Matrix& A, 
    const Matrix& B, 
    Matrix& C, 
    size_t startRow, 
    size_t endRow, 
    std::mutex& mtx){

    size_t n = A[0].size();
    size_t p = B[0].size();

    for (size_t i = startRow; i < endRow; ++i) {
        for (size_t j = 0; j < p; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < n; ++k) {
                sum += A[i][k] * B[k][j];
            }
            // Lock only if necessary; here, since rows are independent, it's optional but included for safety
            std::lock_guard<std::mutex> lock(mtx);
            C[i][j] = sum;
        }
    }
}

Matrix matrixMultiply_multiThread(const Matrix& A, const Matrix& B, size_t numThreads) {
    size_t m = A.size();
    size_t p = B[0].size();
    Matrix C(m, std::vector<double>(p, 0.0));

    std::vector<std::thread> threads;
    std::mutex mtx;

    size_t rowsPerThread = m / numThreads;
    size_t remainingRows = m % numThreads;

    size_t startRow = 0;
    for (size_t t = 0; t < numThreads; ++t) {
        size_t endRow = startRow + rowsPerThread + (t < remainingRows ? 1 : 0);

        threads.emplace_back(
            multiplyRows, 
            std::cref(A), 
            std::cref(B), 
            std::ref(C), 
            startRow, 
            endRow, 
            std::ref(mtx));

        startRow = endRow;
    }

    // Join all threads to ensure completion (checks for completion). 
    for (auto& th : threads) {
        th.join();
    }

    return C;
}

// Check if two matrices are equal. 
bool areMatricesEqual(const Matrix& A, const Matrix& B, double epsilon = 1e-9) {
    if (A.size() != B.size()) return false;  // Check number of rows
    if (A.empty() || B.empty()) return A.empty() && B.empty();  // Handle empty matrices

    size_t rows = A.size();
    size_t cols = A[0].size();

    for (size_t i = 0; i < rows; ++i) {
        if (A[i].size() != cols || B[i].size() != cols) return false;  // Ensure consistent column sizes
        for (size_t j = 0; j < cols; ++j) {
            if (std::abs(A[i][j] - B[i][j]) > epsilon) return false;  // Element-wise comparison with tolerance
        }
    }
    return true;
}

int main()
{
    std::cout << "Testing multi-threading using Matrix multiplication: " << std::endl; 
    
    // Seed random number generator
    srand(static_cast<unsigned>(time(nullptr)));

    size_t m = 200, n = 400, p = 800;  // Matrix dimensions (adjust for testing)
    Matrix A = initMatrix(m, n);
    Matrix B = initMatrix(n, p);

    // Single-threaded
    auto start = std::chrono::high_resolution_clock::now();
    Matrix C_single = matrixMultiply_singleThread(A, B);
    auto end = std::chrono::high_resolution_clock::now();
    std::cout << "Single-threaded time: " << std::chrono::duration<double>(end - start).count() << " seconds\n";

    // Multi-threaded (e.g., 4 threads)
    start = std::chrono::high_resolution_clock::now();
    Matrix C_multi = matrixMultiply_multiThread(A, B, 4);
    end = std::chrono::high_resolution_clock::now();
    std::cout << "Multi-threaded time: " << std::chrono::duration<double>(end - start).count() << " seconds\n";

    if (areMatricesEqual(C_single, C_multi)) {
        std::cout << "The matrices are equal.\n";
    } else {
        std::cout << "The matrices are not equal.\n";
    }

    return 0;
}
