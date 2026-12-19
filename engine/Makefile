# LOM — LLMs Optimized for Metal (Multi-Model Engine Build)
CXX        := clang++
CXXFLAGS   := -std=c++17 -O3 -fobjc-arc -Icommon -Iqwen4
FRAMEWORKS := -framework Metal -framework MetalPerformanceShaders -framework Foundation

.PHONY: all lom qwen4 benchmarks clean

all: qwen4 lom benchmarks

qwen4:
	$(MAKE) -C qwen4

lom: liblom.dylib

liblom.dylib: common/lom_registry.mm common/lom_api.h qwen4/qwen4_engine.mm qwen4/qwen4_vision.mm qwen4/qwen4_vision.h qwen4/qwen4_api.h
	$(CXX) $(CXXFLAGS) -shared $(FRAMEWORKS) common/lom_registry.mm qwen4/qwen4_engine.mm qwen4/qwen4_vision.mm -o $@

benchmarks: common/bench_bw common/tune_kernels

common/bench_bw: common/bench_bw.mm
	$(CXX) $(CXXFLAGS) $(FRAMEWORKS) $< -o $@

common/tune_kernels: common/tune_kernels.mm
	$(CXX) $(CXXFLAGS) $(FRAMEWORKS) $< -o $@

clean:
	rm -f liblom.dylib common/bench_bw common/tune_kernels
	$(MAKE) -C qwen4 clean
