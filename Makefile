# LOM — LLMs Optimized for Metal
# Zero-Overhead Multi-Model Custom Metal Engine & Native macOS AppKit Chat App
CXX      := clang++
SWIFTC   := swiftc
CXXFLAGS := -std=c++17 -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter \
            -Iengine/common -Iengine/qwen4 -Iengine/muse_glimmer -Iapp/Sources/Core

BUILD_DIR := build
OBJ_DIR   := $(BUILD_DIR)/obj
MOD_CACHE := $(BUILD_DIR)/modcache
SWIFTFLAGS := -O -whole-module-optimization -module-cache-path $(MOD_CACHE) \
              -import-objc-header app/Sources/Core/LomBridge.h

APP_NAME  := LOM
APP_DIR   := $(BUILD_DIR)/$(APP_NAME).app
APP_MACOS := $(APP_DIR)/Contents/MacOS
APP_RES   := $(APP_DIR)/Contents/Resources

# Model backend object files (add new optimized model backends here!)
ENGINE_OBJ_FILES := \
	$(OBJ_DIR)/lom_registry.o \
	$(OBJ_DIR)/qwen4_engine.o \
	$(OBJ_DIR)/qwen4_vision.o \
	$(OBJ_DIR)/muse_glimmer_engine.o \
	$(OBJ_DIR)/muse_glimmer_vision.o

# Model Metal shaders bundled into LOM.app/Contents/Resources/
SHADER_FILES := \
	engine/qwen4/qwen4_kernels.metal \
	engine/muse_glimmer/muse_glimmer_kernels.metal

APP_CORE_OBJ_FILES := \
	$(OBJ_DIR)/LomTokenizer.o \
	$(OBJ_DIR)/LomSessionRunner.o

OBJ_FILES := $(ENGINE_OBJ_FILES) $(APP_CORE_OBJ_FILES)

SWIFT_SOURCES := \
	app/Sources/Models/ChatModels.swift \
	app/Sources/Models/AttachmentProcessor.swift \
	app/Sources/Core/LomToolCallParser.swift \
	app/Sources/Core/LomLocalAPIServer.swift \
	app/Sources/Core/AgentHarnessRunner.swift \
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

$(OBJ_DIR)/lom_registry.o: engine/common/lom_registry.mm engine/common/lom_api.h engine/qwen4/qwen4_api.h engine/muse_glimmer/muse_glimmer_api.h | $(OBJ_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/qwen4_engine.o: engine/qwen4/qwen4_engine.mm engine/qwen4/qwen4_api.h engine/qwen4/qwen4_vision.h engine/common/lom_api.h | $(OBJ_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/qwen4_vision.o: engine/qwen4/qwen4_vision.mm engine/qwen4/qwen4_vision.h engine/qwen4/qwen4_api.h | $(OBJ_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/muse_glimmer_engine.o: engine/muse_glimmer/muse_glimmer_engine.mm engine/muse_glimmer/muse_glimmer_api.h engine/muse_glimmer/muse_glimmer_dflash.h engine/muse_glimmer/muse_glimmer_vision.h engine/common/lom_api.h | $(OBJ_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/muse_glimmer_vision.o: engine/muse_glimmer/muse_glimmer_vision.mm engine/muse_glimmer/muse_glimmer_vision.h engine/muse_glimmer/muse_glimmer_api.h | $(OBJ_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/LomTokenizer.o: app/Sources/Core/LomTokenizer.mm app/Sources/Core/LomTokenizer.h | $(OBJ_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/LomSessionRunner.o: app/Sources/Core/LomSessionRunner.mm app/Sources/Core/LomSessionRunner.h app/Sources/Core/LomTokenizer.h engine/common/lom_api.h | $(OBJ_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

app: $(APP_MACOS)/$(APP_NAME)

$(APP_MACOS)/$(APP_NAME): $(OBJ_FILES) $(SWIFT_SOURCES) app/Sources/Core/LomBridge.h app/Resources/Info.plist $(SHADER_FILES) app/Resources/AppIcon.icns
	@mkdir -p $(APP_MACOS) $(APP_RES) $(MOD_CACHE)
	$(SWIFTC) $(SWIFTFLAGS) \
		$(SWIFT_SOURCES) \
		$(OBJ_FILES) \
		-Xlinker -lc++ \
		-framework Metal -framework MetalPerformanceShaders -framework Foundation -framework AppKit -framework PDFKit -framework UniformTypeIdentifiers \
		-o $@
	cp app/Resources/Info.plist $(APP_DIR)/Contents/Info.plist
	@for s in $(SHADER_FILES); do cp "$$s" "$(APP_RES)/$$(basename "$$s")"; done
	cp app/Resources/AppIcon.icns $(APP_RES)/AppIcon.icns
	codesign --force --deep --sign - $(APP_DIR) >/dev/null 2>&1 || true
	@echo "Built native app bundle: $(APP_DIR)"

tests: $(BUILD_DIR)/test_lom_registry $(BUILD_DIR)/test_tokenizer_parity $(BUILD_DIR)/test_tool_templates $(BUILD_DIR)/test_engine_accuracy $(BUILD_DIR)/test_long_context $(BUILD_DIR)/test_runner_speculation $(BUILD_DIR)/bench_zero_overhead

$(BUILD_DIR)/test_lom_registry: app/Tests/test_lom_registry.mm $(ENGINE_OBJ_FILES)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -framework Metal -framework MetalPerformanceShaders -framework Foundation $< $(ENGINE_OBJ_FILES) -o $@

$(BUILD_DIR)/test_tokenizer_parity: app/Tests/test_tokenizer_parity.mm $(OBJ_DIR)/LomTokenizer.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -framework Foundation $< $(OBJ_DIR)/LomTokenizer.o -o $@

$(BUILD_DIR)/test_tool_templates: app/Tests/test_tool_templates.mm $(OBJ_DIR)/LomTokenizer.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -framework Foundation $< $(OBJ_DIR)/LomTokenizer.o -o $@

$(BUILD_DIR)/test_engine_accuracy: app/Tests/test_engine_accuracy.mm $(ENGINE_OBJ_FILES)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -framework Metal -framework MetalPerformanceShaders -framework Foundation $< $(ENGINE_OBJ_FILES) -o $@

$(BUILD_DIR)/test_long_context: app/Tests/test_long_context.mm $(ENGINE_OBJ_FILES) $(OBJ_DIR)/LomTokenizer.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -framework Metal -framework MetalPerformanceShaders -framework Foundation $< $(ENGINE_OBJ_FILES) $(OBJ_DIR)/LomTokenizer.o -o $@

$(BUILD_DIR)/bench_zero_overhead: app/Tests/bench_zero_overhead.mm $(OBJ_FILES)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -framework Metal -framework MetalPerformanceShaders -framework Foundation $< $(OBJ_FILES) -o $@

$(BUILD_DIR)/test_runner_speculation: app/Tests/test_runner_speculation.mm $(OBJ_FILES)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -framework Metal -framework MetalPerformanceShaders -framework Foundation $< $(OBJ_FILES) -o $@

run: app
	open $(APP_DIR)

clean:
	rm -rf $(BUILD_DIR)
	$(MAKE) -C engine clean
