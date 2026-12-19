# LOM — Qwen4-35B-A3B Optimized Metal Backend
CXX        := clang++
CXXFLAGS   := -std=c++17 -O3 -fobjc-arc -I../common
FRAMEWORKS := -framework Metal -framework MetalPerformanceShaders -framework Foundation

.PHONY: all clean

all: libqwen4_metal.dylib

libqwen4_metal.dylib: qwen4_engine.mm qwen4_vision.mm qwen4_vision.h qwen4_api.h ../common/lom_api.h
	$(CXX) $(CXXFLAGS) -shared $(FRAMEWORKS) qwen4_engine.mm qwen4_vision.mm -o $@

clean:
	rm -f libqwen4_metal.dylib
