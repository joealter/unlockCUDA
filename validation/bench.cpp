// Compare two dispatches with a fused pass using identical input and output.
#include <algorithm>
#include <chrono>
#include <iostream>
#include <vector>
extern "C" void squareArray(const float*, float*, int);
extern "C" void negateArray(const float*, float*, int);
extern "C" void negativeSquare(const float*, float*, int);
int main() {
    constexpr int n = 1048576;
    std::vector<float> x(n), tmp(n), separate(n), fused(n);
    for (int i = 0; i < n; ++i) x[i] = (i % 257 - 128) / 16.f;
    std::vector<double> timings[2];
    for (int j = 0; j < 32; ++j) {
        for (int k = 0; k < 2; ++k) {
            int mode = (j+k)%2;
            auto start = std::chrono::steady_clock::now();
            if (mode) negativeSquare(x.data(), fused.data(), n);
            else {
                squareArray(x.data(), tmp.data(), n);
                negateArray(tmp.data(), separate.data(), n);
            }
            auto elapsed = std::chrono::steady_clock::now()-start;
            if (j) timings[mode].push_back(std::chrono::duration<double,std::micro>(elapsed).count());
        }
        if (separate != fused) return 1;
    }
    for (auto& times : timings) {
        std::sort(times.begin(), times.end());
        std::cout << times[15] << " us median\n";
    }
}
