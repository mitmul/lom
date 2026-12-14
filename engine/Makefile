CXX := clang++
CXXFLAGS := -std=c++17 -O3 -fobjc-arc
FRAMEWORKS := -framework Metal -framework MetalPerformanceShaders -framework Foundation

.PHONY: all clean

all: libqwen4_metal.dylib bench_bw tune_kernels

libqwen4_metal.dylib: qwen4_engine.mm qwen4_vision.mm qwen4_vision.h qwen4_api.h
	$(CXX) $(CXXFLAGS) -shared $(FRAMEWORKS) qwen4_engine.mm qwen4_vision.mm -o $@

bench_bw: bench_bw.mm
	$(CXX) $(CXXFLAGS) $(FRAMEWORKS) $< -o $@

tune_kernels: tune_kernels.mm
	$(CXX) $(CXXFLAGS) $(FRAMEWORKS) $< -o $@

clean:
	rm -f libqwen4_metal.dylib bench_bw tune_kernels
