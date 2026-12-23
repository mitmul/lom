CXX := clang++
CXXFLAGS := -std=c++17 -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter -I../common
FRAMEWORKS := -framework Metal -framework MetalPerformanceShaders -framework Foundation

all: libmuse_glimmer_metal.dylib

libmuse_glimmer_metal.dylib: muse_glimmer_engine.mm muse_glimmer_vision.mm muse_glimmer_api.h muse_glimmer_vision.h muse_glimmer_dflash.h ../common/lom_api.h
	$(CXX) $(CXXFLAGS) -shared $(FRAMEWORKS) muse_glimmer_engine.mm muse_glimmer_vision.mm -o $@

clean:
	rm -f libmuse_glimmer_metal.dylib
