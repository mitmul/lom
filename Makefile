# Qwen4 Metal — Zero-Overhead Native macOS Chat App & Custom Metal Engine
CXX      := clang++
SWIFTC   := swiftc
CXXFLAGS := -std=c++17 -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter -Iengine -Iapp/Sources/Core

BUILD_DIR := build
OBJ_DIR   := $(BUILD_DIR)/obj
MOD_CACHE := $(BUILD_DIR)/modcache
SWIFTFLAGS := -O -whole-module-optimization -module-cache-path $(MOD_CACHE) -import-objc-header app/Sources/Core/Qwen4Bridge.h
APP_NAME  := Qwen4Metal
APP_DIR   := $(BUILD_DIR)/$(APP_NAME).app
APP_MACOS := $(APP_DIR)/Contents/MacOS
APP_RES   := $(APP_DIR)/Contents/Resources

OBJ_FILES := \
	$(OBJ_DIR)/qwen4_engine.o \
	$(OBJ_DIR)/qwen4_vision.o \
	$(OBJ_DIR)/Qwen4Tokenizer.o \
	$(OBJ_DIR)/Qwen4SessionRunner.o

SWIFT_SOURCES := \
	app/Sources/Models/ChatModels.swift \
	app/Sources/Models/AttachmentProcessor.swift \
	app/Sources/Rendering/MarkdownRenderer.swift \
	app/Sources/UI/MessageCellView.swift \
	app/Sources/UI/SidebarViewController.swift \
	app/Sources/UI/ChatViewController.swift \
	app/Sources/UI/InspectorPopovers.swift \
	app/Sources/UI/MainWindowController.swift \
	app/Sources/UI/AppDelegate.swift \
	app/Sources/main.swift

.PHONY: all app engine tests run clean icon

all: engine app

engine:
	$(MAKE) -C engine

icon: app/Resources/AppIcon.icns

app/Resources/AppIcon.icns: app/Resources/generate_icon.swift
	@mkdir -p $(MOD_CACHE)
	swift -module-cache-path $(MOD_CACHE) app/Resources/generate_icon.swift $@

$(OBJ_DIR):
	@mkdir -p $(OBJ_DIR)

$(OBJ_DIR)/qwen4_engine.o: engine/qwen4_engine.mm engine/qwen4_api.h engine/qwen4_vision.h | $(OBJ_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/qwen4_vision.o: engine/qwen4_vision.mm engine/qwen4_vision.h engine/qwen4_api.h | $(OBJ_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/Qwen4Tokenizer.o: app/Sources/Core/Qwen4Tokenizer.mm app/Sources/Core/Qwen4Tokenizer.h | $(OBJ_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/Qwen4SessionRunner.o: app/Sources/Core/Qwen4SessionRunner.mm app/Sources/Core/Qwen4SessionRunner.h app/Sources/Core/Qwen4Tokenizer.h engine/qwen4_api.h | $(OBJ_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

app: $(APP_MACOS)/$(APP_NAME)

$(APP_MACOS)/$(APP_NAME): $(OBJ_FILES) $(SWIFT_SOURCES) app/Sources/Core/Qwen4Bridge.h app/Resources/Info.plist engine/qwen4_kernels.metal app/Resources/AppIcon.icns
	@mkdir -p $(APP_MACOS) $(APP_RES) $(MOD_CACHE)
	$(SWIFTC) $(SWIFTFLAGS) \
		$(SWIFT_SOURCES) \
		$(OBJ_FILES) \
		-Xlinker -lc++ \
		-framework Metal -framework MetalPerformanceShaders -framework Foundation -framework AppKit -framework PDFKit -framework UniformTypeIdentifiers \
		-o $@
	cp app/Resources/Info.plist $(APP_DIR)/Contents/Info.plist
	cp engine/qwen4_kernels.metal $(APP_RES)/qwen4_kernels.metal
	cp app/Resources/AppIcon.icns $(APP_RES)/AppIcon.icns
	codesign --force --deep --sign - $(APP_DIR) >/dev/null 2>&1 || true
	@echo "Built native app bundle: $(APP_DIR)"

tests: $(BUILD_DIR)/test_tokenizer_parity $(BUILD_DIR)/test_engine_accuracy $(BUILD_DIR)/bench_zero_overhead

$(BUILD_DIR)/test_tokenizer_parity: app/Tests/test_tokenizer_parity.mm $(OBJ_DIR)/Qwen4Tokenizer.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -framework Foundation $< $(OBJ_DIR)/Qwen4Tokenizer.o -o $@

$(BUILD_DIR)/test_engine_accuracy: app/Tests/test_engine_accuracy.mm $(OBJ_DIR)/qwen4_engine.o $(OBJ_DIR)/qwen4_vision.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -framework Metal -framework MetalPerformanceShaders -framework Foundation $< $(OBJ_DIR)/qwen4_engine.o $(OBJ_DIR)/qwen4_vision.o -o $@

$(BUILD_DIR)/bench_zero_overhead: app/Tests/bench_zero_overhead.mm $(OBJ_FILES)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -framework Metal -framework MetalPerformanceShaders -framework Foundation $< $(OBJ_FILES) -o $@

run: app
	open $(APP_DIR)

clean:
	rm -rf $(BUILD_DIR)
	$(MAKE) -C engine clean
