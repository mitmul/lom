# LOM — LLMs Optimized for Metal (Multi-Model Engine Build)
CXX        := clang++
CXXFLAGS   := -std=c++17 -O3 -fobjc-arc -Icommon -Iqwen4 -Imuse_glimmer
FRAMEWORKS := -framework Metal -framework MetalPerformanceShaders -framework Foundation

.PHONY: all lom qwen4 muse_glimmer benchmarks clean

all: qwen4 muse_glimmer lom benchmarks

qwen4:
	$(MAKE) -C qwen4

muse_glimmer:
	$(MAKE) -C muse_glimmer

lom: liblom.dylib

liblom.dylib: common/lom_registry.mm common/lom_api.h \
              qwen4/qwen4_engine.mm qwen4/qwen4_vision.mm qwen4/qwen4_vision.h qwen4/qwen4_api.h \
              muse_glimmer/muse_glimmer_engine.mm muse_glimmer/muse_glimmer_vision.mm muse_glimmer/muse_glimmer_vision.h muse_glimmer/muse_glimmer_api.h muse_glimmer/muse_glimmer_dflash.h
	$(CXX) $(CXXFLAGS) -shared $(FRAMEWORKS) \
		common/lom_registry.mm \
		qwen4/qwen4_engine.mm qwen4/qwen4_vision.mm \
		muse_glimmer/muse_glimmer_engine.mm muse_glimmer/muse_glimmer_vision.mm \
		-o $@

benchmarks: common/bench_bw common/tune_kernels

common/bench_bw: common/bench_bw.mm
	$(CXX) $(CXXFLAGS) $(FRAMEWORKS) $< -o $@

common/tune_kernels: common/tune_kernels.mm
	$(CXX) $(CXXFLAGS) $(FRAMEWORKS) $< -o $@

clean:
	rm -f liblom.dylib common/bench_bw common/tune_kernels
	$(MAKE) -C qwen4 clean
	$(MAKE) -C muse_glimmer clean
