CXX := clang++
CXXFLAGS := -std=c++17 -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter -I../common
FRAMEWORKS := -framework Metal -framework MetalPerformanceShaders -framework Foundation

all: libmuse_glimmer_metal.dylib

libmuse_glimmer_metal.dylib: muse_glimmer_engine.mm muse_glimmer_vision.mm muse_glimmer_api.h muse_glimmer_vision.h muse_glimmer_dflash.h ../common/lom_api.h
	$(CXX) $(CXXFLAGS) -shared $(FRAMEWORKS) muse_glimmer_engine.mm muse_glimmer_vision.mm -o $@

# Statistical losslessness test of the speculative accept path (no model needed). Phony: every call builds and runs it.
test_dflash_accept: test_dflash_accept.mm muse_glimmer_dflash.h muse_glimmer_kernels.metal
	$(CXX) $(CXXFLAGS) $(FRAMEWORKS) -Wno-unused-function test_dflash_accept.mm -o $@
	./$@ muse_glimmer_kernels.metal

.PHONY: all clean test_dflash_accept

clean:
	rm -f libmuse_glimmer_metal.dylib test_dflash_accept
