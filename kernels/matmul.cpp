#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

struct Shape {
    std::size_t rows;
    std::size_t inner;
    std::size_t cols;
};

using Matrix = std::vector<float>;
using Kernel = void (*)(Shape, const Matrix&, const Matrix&, Matrix&);

void matmul_ijk(Shape shape, const Matrix& left, const Matrix& right, Matrix& output) {
    for (std::size_t row = 0; row < shape.rows; ++row) {
        for (std::size_t col = 0; col < shape.cols; ++col) {
            for (std::size_t k = 0; k < shape.inner; ++k) {
                output[row * shape.cols + col] +=
                    left[row * shape.inner + k] * right[k * shape.cols + col];
            }
        }
    }
}

void matmul_ikj(Shape shape, const Matrix& left, const Matrix& right, Matrix& output) {
    for (std::size_t row = 0; row < shape.rows; ++row) {
        for (std::size_t k = 0; k < shape.inner; ++k) {
            const float value = left[row * shape.inner + k];
            for (std::size_t col = 0; col < shape.cols; ++col) {
                output[row * shape.cols + col] += value * right[k * shape.cols + col];
            }
        }
    }
}

Matrix make_matrix(std::size_t size, std::size_t stride) {
    Matrix matrix(size);
    for (std::size_t i = 0; i < size; ++i) {
        matrix[i] = static_cast<float>(static_cast<int>((i * stride + 11) % 101) - 50) / 32.0f;
    }
    return matrix;
}

std::vector<double> reference_result(Shape shape, const Matrix& left, const Matrix& right) {
    std::vector<double> result(shape.rows * shape.cols, 0.0);
    for (std::size_t row = 0; row < shape.rows; ++row) {
        for (std::size_t col = 0; col < shape.cols; ++col) {
            double sum = 0.0;
            for (std::size_t k = 0; k < shape.inner; ++k) {
                sum += static_cast<double>(left[row * shape.inner + k]) *
                    right[k * shape.cols + col];
            }
            result[row * shape.cols + col] = sum;
        }
    }
    return result;
}

double validate(const Matrix& output, const std::vector<double>& reference) {
    constexpr double abs_tolerance = 1e-4;
    constexpr double rel_tolerance = 1e-4;
    double max_error = 0.0;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        const double error = std::abs(static_cast<double>(output[i]) - reference[i]);
        if (!std::isfinite(error) || error > abs_tolerance + rel_tolerance * std::abs(reference[i])) {
            throw std::runtime_error("Output differs from the double-precision reference");
        }
        max_error = std::max(max_error, error);
    }
    return max_error;
}

void check_rectangular_example() {
    constexpr Shape shape{2, 3, 2};
    const Matrix left{1, 2, 3, 4, 5, 6};
    const Matrix right{7, 8, 9, 10, 11, 12};
    const std::vector<double> expected{58, 64, 139, 154};
    validate(Matrix{58, 64, 139, 154}, reference_result(shape, left, right));
    Matrix output(shape.rows * shape.cols);
    for (Kernel kernel : {matmul_ijk, matmul_ikj}) {
        std::fill(output.begin(), output.end(), 0.0f);
        kernel(shape, left, right, output);
        validate(output, expected);
    }
}

struct Measurements {
    const char* name;
    Kernel kernel;
    std::vector<double> times_ms;
    double checksum = 0.0;
    double max_error = 0.0;
};

void measure_once(
    Measurements& result, Shape shape, const Matrix& left, const Matrix& right,
    Matrix& output, const std::vector<double>& reference
) {
    std::fill(output.begin(), output.end(), 0.0f);
    const auto start = std::chrono::steady_clock::now();
    result.kernel(shape, left, right, output);
    const auto stop = std::chrono::steady_clock::now();
    result.times_ms.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
    result.max_error = std::max(result.max_error, validate(output, reference));
    result.checksum += std::accumulate(output.begin(), output.end(), 0.0);
}

void run_case(Shape shape) {
    constexpr int warmups = 2;
    constexpr int trials = 7;
    const Matrix left = make_matrix(shape.rows * shape.inner, 17);
    const Matrix right = make_matrix(shape.inner * shape.cols, 29);
    const auto reference = reference_result(shape, left, right);
    Matrix output(shape.rows * shape.cols);
    Measurements ijk{"ijk", matmul_ijk, {}};
    Measurements ikj{"ikj", matmul_ikj, {}};

    for (int i = 0; i < warmups; ++i) {
        measure_once(ijk, shape, left, right, output, reference);
        measure_once(ikj, shape, left, right, output, reference);
    }
    for (Measurements* result : {&ijk, &ikj}) {
        result->times_ms.clear();
        result->checksum = 0.0;
        result->max_error = 0.0;
    }
    for (int trial = 0; trial < trials; ++trial) {
        Measurements& first = trial % 2 == 0 ? ijk : ikj;
        Measurements& second = trial % 2 == 0 ? ikj : ijk;
        measure_once(first, shape, left, right, output, reference);
        measure_once(second, shape, left, right, output, reference);
    }
    const double operations = 2.0 * shape.rows * shape.inner * shape.cols;
    for (Measurements* result : {&ijk, &ikj}) {
        std::sort(result->times_ms.begin(), result->times_ms.end());
        const double median_ms = result->times_ms[result->times_ms.size() / 2];
        if (median_ms <= 0.0) {
            throw std::runtime_error("Timing resolution was insufficient");
        }
        std::cout << shape.rows << ',' << shape.inner << ',' << shape.cols << ','
                  << result->name << ',' << warmups << ',' << trials << ',' << median_ms << ','
                  << operations / (median_ms * 1e6) << ',' << result->max_error << ','
                  << result->checksum << '\n';
    }
}

int main() {
    try {
        check_rectangular_example();
        std::cout << "rows,inner,cols,kernel,warmups,trials,median_ms,gflops,max_abs_error,checksum\n";
        std::cout << std::setprecision(9);
        for (Shape shape : {Shape{96, 128, 64}, Shape{128, 128, 128},
                            Shape{256, 256, 256}, Shape{512, 512, 512}}) {
            run_case(shape);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
