import AppKit

private extension NSToolbarItem.Identifier {
    static let modelPicker    = NSToolbarItem.Identifier("LOM.ModelPicker")
    static let effortControl  = NSToolbarItem.Identifier("LOM.EffortControl")
    static let telemetryPill  = NSToolbarItem.Identifier("LOM.TelemetryPill")
    static let settingsButton = NSToolbarItem.Identifier("LOM.SettingsButton")
}

final class MainWindowController: NSWindowController, NSToolbarDelegate {
    private var runner: OpaquePointer?
    private let store = SessionStore()
    private var settings: AppSettings
    private var discoveredModels: [DiscoveredModel] = []
    private var activeModelArch: String = "qwen4"
    private var activeModelCapabilities: UInt32 = 0
    private var sessions: [ChatSession] = []
    private var currentSessionId: UUID

    private let splitVC = NSSplitViewController()
    private let sidebarVC = SidebarViewController()
    private let chatVC = ChatViewController()

    // Toolbar controls
    private let modelPopup = NSPopUpButton(frame: .zero, pullsDown: false)
    private let effortSeg = NSSegmentedControl(labels: ["Off", "Low", "High", "XHigh"], trackingMode: .selectOne, target: nil, action: nil)
    private let telemetryBtn = NSButton()
    private let settingsBtn = NSButton()

    // Popovers
    private var telemetryPopover: NSPopover?
    private let telemetryVC = TelemetryPopoverViewController()
    private var settingsPopover: NSPopover?

    // Zero-overhead timers (stopped when idle -> 0.0% idle CPU!)
    private var statusTimer: DispatchSourceTimer?
    private var streamTimer: DispatchSourceTimer?

    // Active generation state
    private var activeGenId: Int32 = 0
    private var activeAssistantMsgId: UUID?
    private var activeThinkBuffer: String = ""
    private var activeContentBuffer: String = ""
    private var activeRawTokens: [Int32] = []
    private var activeGenThinkOff: Bool = true
    private var uiTicksCount: Int = 0
    private var lastTelemetryUpdateTick: Int = 0

    // Optional automated UI self-test mode
    private var selfTestMode = false
    private var selfTestScreenshotPath: String?
    private var selfTestAttachPath: String?
    private var selfTestStage = 0
    private var isPreparingAttachments = false

    init(
        selfTest: Bool = false,
        screenshotPath: String? = nil,
        overrideEffort: ReasoningEffort? = nil,
        overrideModelPath: String? = nil,
        selfTestAttachPath: String? = nil
    ) {
        self.selfTestMode = selfTest
        self.selfTestScreenshotPath = screenshotPath
        self.selfTestAttachPath = selfTestAttachPath
        self.runner = lom_runner_create()
        var loadedSettings = AppSettings.load()
        if let mPath = overrideModelPath, !mPath.isEmpty {
            loadedSettings.selectedModelPath = mPath
            if let mArch = ModelDiscovery.detectArch(at: mPath) {
                loadedSettings.applyRecommendedDefaults(forArch: mArch)
            }
        }
        if let eff = overrideEffort {
            loadedSettings.reasoningEffort = eff
        }
        self.settings = loadedSettings
        self.activeModelArch = ModelDiscovery.detectArch(at: loadedSettings.selectedModelPath) ?? "qwen4"
        self.discoveredModels = ModelDiscovery.discoverModels()
        if selfTest {
            let fresh = ChatSession()
            self.sessions = [fresh]
            self.currentSessionId = fresh.id
        } else {
            self.sessions = store.load()
            if let first = sessions.first {
                self.currentSessionId = first.id
            } else {
                let fresh = ChatSession()
                self.sessions = [fresh]
                self.currentSessionId = fresh.id
            }
        }

        let win = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1240, height: 780),
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        win.minSize = NSSize(width: 860, height: 540)
        win.title = "LOM — LLMs Optimized for Metal"
        win.titleVisibility = .hidden
        win.toolbarStyle = .unified
        win.isMovableByWindowBackground = false
        win.center()

        super.init(window: win)
        setupSplitView()
        setupToolbar()
        wireCallbacks()
        refreshSidebar()
        if let s = currentSession {
            chatVC.loadSession(s)
        }
        startModelLoad()
    }

    required init?(coder: NSCoder) { fatalError() }

    deinit {
        shutdown()
    }

    func shutdown() {
        stopTimers()
        if !selfTestMode {
            store.save(sessions)
            settings.save()
        }
        if let r = runner {
            runner = nil
            lom_runner_destroy(r)
        }
    }

    private var currentSessionIndex: Int? {
        sessions.firstIndex(where: { $0.id == currentSessionId })
    }

    private var currentSession: ChatSession? {
        currentSessionIndex.map { sessions[$0] }
    }

    private func setupSplitView() {
        let sideItem = NSSplitViewItem(sidebarWithViewController: sidebarVC)
        sideItem.minimumThickness = 210
        sideItem.maximumThickness = 320
        sideItem.canCollapse = true
        sideItem.holdingPriority = .defaultHigh

        let mainItem = NSSplitViewItem(viewController: chatVC)
        mainItem.minimumThickness = 520
        mainItem.holdingPriority = .defaultLow

        splitVC.addSplitViewItem(sideItem)
        splitVC.addSplitViewItem(mainItem)
        window?.contentViewController = splitVC
        window?.setContentSize(NSSize(width: 1180, height: 760))
        window?.center()
    }

    private func setupToolbar() {
        let tb = NSToolbar(identifier: "LOMMainToolbar")
        tb.delegate = self
        tb.displayMode = .iconOnly
        tb.allowsUserCustomization = false

        // Configure controls
        modelPopup.controlSize = .regular
        modelPopup.font = NSFont.systemFont(ofSize: 12.5, weight: .medium)
        modelPopup.target = self
        modelPopup.action = #selector(modelSelected(_:))
        rebuildModelMenu()

        effortSeg.controlSize = .regular
        effortSeg.segmentStyle = .automatic
        effortSeg.setWidth(44, forSegment: 0)
        effortSeg.setWidth(46, forSegment: 1)
        effortSeg.setWidth(48, forSegment: 2)
        effortSeg.setWidth(54, forSegment: 3)
        effortSeg.target = self
        effortSeg.action = #selector(effortChanged(_:))
        updateEffortControl(forArch: activeModelArch)

        telemetryBtn.bezelStyle = .rounded
        telemetryBtn.controlSize = .regular
        telemetryBtn.font = NSFont.monospacedDigitSystemFont(ofSize: 11.5, weight: .medium)
        telemetryBtn.title = " Loading..."
        telemetryBtn.image = NSImage(systemSymbolName: "gauge.with.dots.needle.67percent", accessibilityDescription: "Hardware Telemetry")
        telemetryBtn.imagePosition = .imageLeading
        telemetryBtn.target = self
        telemetryBtn.action = #selector(toggleTelemetryPopover(_:))
        telemetryBtn.toolTip = "Live Metal Hardware Telemetry & Benchmark"

        settingsBtn.bezelStyle = .rounded
        settingsBtn.controlSize = .regular
        settingsBtn.title = ""
        settingsBtn.image = NSImage(systemSymbolName: "slider.horizontal.3", accessibilityDescription: "Settings")
        settingsBtn.imagePosition = .imageOnly
        settingsBtn.target = self
        settingsBtn.action = #selector(toggleSettingsPopover(_:))
        settingsBtn.toolTip = "Inference & Hardware Settings (⌘,)"

        window?.toolbar = tb
    }

    private func rebuildModelMenu() {
        modelPopup.removeAllItems()
        for m in discoveredModels {
            modelPopup.addItem(withTitle: m.name)
            modelPopup.lastItem?.toolTip = "[\(m.arch)] \(m.path) (\(m.sizeDescription))"
        }
        if !discoveredModels.contains(where: { $0.path == settings.selectedModelPath }) {
            let folderName = (settings.selectedModelPath as NSString).lastPathComponent
            modelPopup.addItem(withTitle: folderName.isEmpty ? "Custom Model" : folderName)
        }
        modelPopup.menu?.addItem(.separator())
        modelPopup.addItem(withTitle: "Choose Model Folder...")

        if let idx = discoveredModels.firstIndex(where: { $0.path == settings.selectedModelPath }) {
            modelPopup.selectItem(at: idx)
        } else {
            modelPopup.selectItem(at: 0)
        }
        modelPopup.sizeToFit()
    }

    private func updateEffortControl(forArch arch: String) {
        let labels = ReasoningEffort.segmentLabels(forArch: arch)
        for (i, lbl) in labels.enumerated() where i < effortSeg.segmentCount {
            effortSeg.setLabel(lbl, forSegment: i)
        }
        effortSeg.toolTip = ReasoningEffort.segmentToolTip(forArch: arch)
        effortSeg.selectedSegment = settings.reasoningEffort.segmentIndex(forArch: arch)
    }

    private func wireCallbacks() {
        sidebarVC.onNewChat = { [weak self] in self?.createNewChat() }
        sidebarVC.onSelectSession = { [weak self] id in self?.selectSession(id) }
        sidebarVC.onDeleteSession = { [weak self] id in self?.deleteSession(id) }
        sidebarVC.onRenameSession = { [weak self] id, name in self?.renameSession(id, name: name) }

        chatVC.onSendMessage = { [weak self] text, attachments in self?.sendUserMessage(text, attachments: attachments) }
        chatVC.onStopGeneration = { [weak self] in self?.stopGeneration() }
        chatVC.onRegenerateLast = { [weak self] in self?.regenerateLastResponse() }

        telemetryVC.onRunBenchmark = { [weak self] in self?.runHardwareBenchmark() }
    }

    // MARK: - Engine Lifecycle

    func startModelLoad() {
        stopGeneration()
        let arch = ModelDiscovery.detectArch(at: settings.selectedModelPath) ?? "qwen4"
        activeModelArch = arch
        chatVC.currentModelArch = arch
        updateEffortControl(forArch: arch)
        let shader = ModelDiscovery.shaderPath(forArch: arch)
        let cache = ModelDiscovery.shaderCacheDir()
        let tokDir = ModelDiscovery.discoverTokenizerDir(forArch: arch, preferredModelDir: settings.selectedModelPath) ?? settings.tokenizerPath
        settings.tokenizerPath = tokDir

        chatVC.setEngineReady(false, hardwareLine: "Loading \((settings.selectedModelPath as NSString).lastPathComponent)...")
        chatVC.updateLoadingState(visible: true, progress: 0.02, stage: "Initializing LOM Metal engine...")
        telemetryBtn.title = " Loading..."

        arch.withCString { aPtr in
            settings.selectedModelPath.withCString { mPtr in
                tokDir.withCString { tPtr in
                    shader.withCString { sPtr in
                        cache.withCString { cPtr in
                            lom_runner_load_async(
                                runner, aPtr, mPtr, tPtr, sPtr, cPtr,
                                settings.contextLength,
                                settings.warmWeightsOnLaunch ? 1 : 0
                            )
                        }
                    }
                }
            }
        }
        startStatusPolling()
    }

    func runHardwareBenchmark() {
        guard activeGenId == 0 else { return }
        lom_runner_benchmark_async(runner, 10, 100)
        telemetryBtn.title = " Benchmarking..."
        startStatusPolling()
    }

    // MARK: - Sessions

    @objc func createNewChat() {
        stopGeneration()
        if let cur = currentSession, cur.messages.isEmpty {
            chatVC.focusComposer()
            return
        }
        let fresh = ChatSession()
        sessions.insert(fresh, at: 0)
        currentSessionId = fresh.id
        store.save(sessions)
        refreshSidebar()
        chatVC.loadSession(fresh)
        lom_runner_reset_async(runner)
        chatVC.focusComposer()
    }

    func clearCurrentConversation() {
        stopGeneration()
        guard let idx = currentSessionIndex else { return }
        sessions[idx].messages.removeAll()
        sessions[idx].title = "New Chat"
        sessions[idx].updatedAt = Date()
        store.save(sessions)
        refreshSidebar()
        chatVC.loadSession(sessions[idx])
        lom_runner_reset_async(runner)
        chatVC.focusComposer()
    }

    private func selectSession(_ id: UUID) {
        guard id != currentSessionId else { return }
        stopGeneration()
        currentSessionId = id
        if let s = currentSession {
            chatVC.loadSession(s)
        }
        refreshSidebar()
        chatVC.focusComposer()
    }

    private func deleteSession(_ id: UUID) {
        if id == currentSessionId { stopGeneration() }
        sessions.removeAll { $0.id == id }
        if sessions.isEmpty {
            let fresh = ChatSession()
            sessions = [fresh]
            currentSessionId = fresh.id
            chatVC.loadSession(fresh)
            lom_runner_reset_async(runner)
        } else if id == currentSessionId {
            currentSessionId = sessions[0].id
            chatVC.loadSession(sessions[0])
        }
        store.save(sessions)
        refreshSidebar()
    }

    private func renameSession(_ id: UUID, name: String) {
        if let idx = sessions.firstIndex(where: { $0.id == id }) {
            sessions[idx].title = name
            store.save(sessions)
            refreshSidebar()
        }
    }

    private func refreshSidebar() {
        sidebarVC.update(sessions: sessions, selectedId: currentSessionId)
    }

    @objc func openAttachmentPicker() {
        chatVC.presentAttachmentPicker()
    }

    // MARK: - Chat Generation (Zero-Overhead Pipelined Streaming!)

    func sendUserMessage(_ text: String, attachments: [ChatAttachment] = []) {
        guard activeGenId == 0 && !isPreparingAttachments, let sIdx = currentSessionIndex else { return }

        let userMsg = ChatMessage(role: .user, content: text, attachments: attachments)
        sessions[sIdx].messages.append(userMsg)
        if sessions[sIdx].title == "New Chat" {
            let clean = text.replacingOccurrences(of: "\n", with: " ").trimmingCharacters(in: .whitespacesAndNewlines)
            if !clean.isEmpty {
                sessions[sIdx].title = String(clean.prefix(38))
            } else if let firstAtt = attachments.first {
                sessions[sIdx].title = String(firstAtt.fileName.prefix(38))
            }
        }
        sessions[sIdx].updatedAt = Date()
        chatVC.appendUserMessage(userMsg)
        refreshSidebar()

        launchGeneration(forSessionIndex: sIdx)
    }

    private func regenerateLastResponse() {
        guard activeGenId == 0 && !isPreparingAttachments, let sIdx = currentSessionIndex else { return }
        if sessions[sIdx].messages.last?.role == .assistant {
            sessions[sIdx].messages.removeLast()
        }
        guard !sessions[sIdx].messages.isEmpty else { return }
        chatVC.loadSession(sessions[sIdx])
        launchGeneration(forSessionIndex: sIdx)
    }

    private func launchGeneration(forSessionIndex sIdx: Int) {
        // Build prompt message array (optional user system prompt + conversation history)
        var promptMessages: [ChatMessage] = []
        let sys = settings.systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if !sys.isEmpty {
            promptMessages.append(ChatMessage(role: .system, content: sys))
        }
        promptMessages.append(contentsOf: sessions[sIdx].messages)

        // Append placeholder assistant message
        let thinkOff = (settings.reasoningEffort == .off)
        let asstMsg = ChatMessage(role: .assistant, content: "", reasoning: "", generatedThinkOff: thinkOff)
        sessions[sIdx].messages.append(asstMsg)
        activeAssistantMsgId = asstMsg.id
        activeThinkBuffer = ""
        activeContentBuffer = ""
        activeRawTokens.removeAll(keepingCapacity: true)
        activeGenThinkOff = thinkOff
        chatVC.beginAssistantStreaming(asstMsg)

        let hasAnyAttachments = promptMessages.contains { !$0.attachments.isEmpty }
        if !hasAnyAttachments {
            dispatchGenerationToRunner(sIdx: sIdx, promptMessages: promptMessages, preparedImages: [], extraTexts: [:])
            return
        }

        // Rasterize PDF pages & images off the main thread so the macOS UI stays 60fps responsive!
        isPreparingAttachments = true
        let visionAvail = lom_runner_vision_available(runner) != 0
        let arch = activeModelArch
        chatVC.setGenerating(true, kvHint: "Preparing images / PDF pages for Metal Vision...")
        telemetryBtn.title = " Vision..."

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            var allImages: [(Int32, PreparedRGBImage)] = []
            var extraTexts: [Int: String] = [:]
            for (idx, m) in promptMessages.enumerated() where !m.attachments.isEmpty {
                let media = AttachmentProcessor.shared.preparePayload(
                    for: m.attachments,
                    arch: arch,
                    visionAvailable: visionAvail
                )
                for img in media.images {
                    allImages.append((Int32(idx), img))
                }
                if !media.supplementaryText.isEmpty {
                    extraTexts[idx] = media.supplementaryText
                }
            }
            DispatchQueue.main.async {
                guard let self = self else { return }
                self.isPreparingAttachments = false
                self.dispatchGenerationToRunner(
                    sIdx: sIdx,
                    promptMessages: promptMessages,
                    preparedImages: allImages,
                    extraTexts: extraTexts
                )
            }
        }
    }

    private func dispatchGenerationToRunner(
        sIdx: Int,
        promptMessages: [ChatMessage],
        preparedImages: [(Int32, PreparedRGBImage)],
        extraTexts: [Int: String]
    ) {
        // Prepare C structs safely
        var genParams = LomGenParams()
        genParams.max_new_tokens    = settings.maxNewTokens
        genParams.temperature       = settings.temperature
        genParams.top_p             = settings.topP
        genParams.top_k             = settings.topK
        genParams.seed              = UInt64.random(in: 1...UInt64.max)
        genParams.mtp_k             = settings.mtpK
        genParams.preserve_thinking = settings.preserveThinking ? 1 : 0
        let effortBytes = Array(settings.reasoningEffort.rawValue.utf8)
        withUnsafeMutableBytes(of: &genParams.reasoning_effort) { buf in
            buf.initializeMemory(as: UInt8.self, repeating: 0)
            for (i, b) in effortBytes.prefix(15).enumerated() { buf[i] = b }
        }

        // Convert Swift messages to temporary C strings + raw_tokens pointers
        var rolePtrs: [UnsafeMutablePointer<CChar>] = []
        var contentPtrs: [UnsafeMutablePointer<CChar>] = []
        var reasonPtrs: [UnsafeMutablePointer<CChar>?] = []
        var tokPtrs: [UnsafeMutablePointer<Int32>?] = []
        var cMsgs: [LomChatMessageC] = []
        cMsgs.reserveCapacity(promptMessages.count)

        for (idx, m) in promptMessages.enumerated() {
            let fullContent: String
            if let extra = extraTexts[idx], !extra.isEmpty {
                fullContent = m.content.isEmpty ? extra : "\(m.content)\n\n\(extra)"
            } else {
                fullContent = m.content
            }
            let rPtr = strdup(m.role.rawValue)!
            let cPtr = strdup(fullContent)!
            let rsPtr = m.reasoning.isEmpty ? nil : strdup(m.reasoning)
            var tPtr: UnsafeMutablePointer<Int32>? = nil
            var tCnt: Int32 = 0
            if let rtoks = m.rawTokenIds, !rtoks.isEmpty {
                let p = UnsafeMutablePointer<Int32>.allocate(capacity: rtoks.count)
                rtoks.withUnsafeBufferPointer { src in
                    p.initialize(from: src.baseAddress!, count: rtoks.count)
                }
                tPtr = p
                tCnt = Int32(rtoks.count)
            }
            rolePtrs.append(rPtr)
            contentPtrs.append(cPtr)
            reasonPtrs.append(rsPtr)
            tokPtrs.append(tPtr)
            cMsgs.append(LomChatMessageC(
                role: rPtr,
                content: cPtr,
                reasoning_content: rsPtr,
                raw_tokens: tPtr,
                n_raw_tokens: tCnt,
                generated_think_off: m.generatedThinkOff ? 1 : 0
            ))
        }

        var imgDataPtrs: [UnsafeMutablePointer<UInt8>] = []
        var imgKeyPtrs: [UnsafeMutablePointer<CChar>] = []
        var cImgs: [LomAttachImageC] = []
        cImgs.reserveCapacity(preparedImages.count)
        for (msgIdx, im) in preparedImages {
            let nBytes = im.rgbBytes.count
            let dPtr = UnsafeMutablePointer<UInt8>.allocate(capacity: max(1, nBytes))
            im.rgbBytes.copyBytes(to: dPtr, count: nBytes)
            let kPtr = strdup(im.cacheKey)!
            imgDataPtrs.append(dPtr)
            imgKeyPtrs.append(kPtr)
            cImgs.append(LomAttachImageC(
                message_index: msgIdx,
                rgb_data: dPtr,
                width: im.width,
                height: im.height,
                max_pixels: im.maxPixels,
                cache_key: kPtr
            ))
        }

        let gid: Int32 = cMsgs.withUnsafeBufferPointer { mBuf in
            withUnsafePointer(to: &genParams) { pPtr in
                if cImgs.isEmpty {
                    return lom_runner_generate_async(runner, mBuf.baseAddress, Int32(mBuf.count), pPtr)
                } else {
                    return cImgs.withUnsafeBufferPointer { iBuf in
                        lom_runner_generate_async_mm(
                            runner, mBuf.baseAddress, Int32(mBuf.count),
                            iBuf.baseAddress, Int32(iBuf.count), pPtr
                        )
                    }
                }
            }
        }

        for p in rolePtrs { free(p) }
        for p in contentPtrs { free(p) }
        for p in reasonPtrs { if let p = p { free(p) } }
        for p in tokPtrs { p?.deallocate() }
        for p in imgDataPtrs { p.deallocate() }
        for p in imgKeyPtrs { free(p) }

        if gid <= 0 {
            if sIdx < sessions.count, let last = sessions[sIdx].messages.last, last.id == activeAssistantMsgId {
                sessions[sIdx].messages.removeLast()
            }
            activeAssistantMsgId = nil
            chatVC.setGenerating(false, kvHint: "Ready")
            if sIdx < sessions.count { chatVC.loadSession(sessions[sIdx]) }
            return
        }

        activeGenId = gid
        uiTicksCount = 0
        lastTelemetryUpdateTick = 0
        let hint = cImgs.isEmpty
            ? "Generating on Metal GPU... (Esc or ⌘. to stop)"
            : "Encoding \(cImgs.count) visual frame\(cImgs.count == 1 ? "" : "s") & generating on Metal GPU... (Esc or ⌘. to stop)"
        chatVC.setGenerating(true, kvHint: hint)
        startStreamTimer()
    }

    @objc func stopGeneration() {
        guard activeGenId != 0 else { return }
        lom_runner_cancel(runner)
    }

    // MARK: - Zero-Overhead Timers

    private func stopTimers() {
        statusTimer?.cancel(); statusTimer = nil
        streamTimer?.cancel(); streamTimer = nil
    }

    private func startStatusPolling() {
        if statusTimer != nil { return }
        let t = DispatchSource.makeTimerSource(queue: .main)
        t.schedule(deadline: .now(), repeating: 0.2, leeway: .milliseconds(30))
        t.setEventHandler { [weak self] in self?.pollStatus() }
        t.resume()
        statusTimer = t
    }

    private func pollStatus() {
        var tel = LomLiveTelemetry()
        lom_runner_get_telemetry(runner, &tel)

        var bench = LomBenchResult()
        let hasBench = lom_runner_get_last_bench(runner, &bench) != 0

        let stage      = lomCString(tel.load_stage)
        let devName    = lomCString(tel.device_name)
        let modelName  = lomCString(tel.model_display_name)
        let quantDesc  = lomCString(tel.quant_desc)
        let modelArch  = lomCString(tel.model_arch)

        switch tel.state {
        case Int32(LOM_RUNNER_LOADING.rawValue):
            let pct = Int((tel.load_progress * 100.0).rounded())
            chatVC.updateLoadingState(visible: true, progress: tel.load_progress, stage: "\(stage) (\(pct)%)")
            telemetryBtn.title = " Loading \(pct)%..."
        case Int32(LOM_RUNNER_ERROR.rawValue):
            let errStr = lomCString(tel.error_msg)
            chatVC.updateLoadingState(visible: true, progress: 0, stage: "Error: \(errStr)", isError: true)
            telemetryBtn.title = " Engine Error"
            statusTimer?.cancel(); statusTimer = nil
            if selfTestMode {
                fputs("[SELF_TEST_ERROR] \(errStr)\n", stderr)
                fflush(stderr)
                exit(1)
            }
        case Int32(LOM_RUNNER_BENCH.rawValue):
            telemetryBtn.title = " Benchmarking..."
        case Int32(LOM_RUNNER_READY.rawValue):
            chatVC.updateLoadingState(visible: false, progress: 1.0, stage: "Ready")
            if !modelArch.isEmpty {
                activeModelArch = modelArch
                chatVC.currentModelArch = modelArch
                updateEffortControl(forArch: modelArch)
            }
            activeModelCapabilities = tel.capabilities
            effortSeg.isEnabled = (tel.capabilities & LOM_CAP_REASONING_EFFORT.rawValue) != 0

            let visTag = (tel.vision_available != 0) ? " · Native Vision" : ""
            let qTag = quantDesc.isEmpty ? "Metal" : quantDesc
            let hwLine = String(format: "%@ · %.1f / %.0f GB Unified Memory · %@%@ · %dK Ctx",
                                devName.isEmpty ? "Apple Silicon" : devName,
                                tel.gpu_alloc_gb, tel.gpu_max_gb, qTag, visTag, Int(tel.max_seq / 1024))
            let subtitle: String
            if !modelName.isEmpty {
                subtitle = "LLMs Optimized for Metal · \(modelName)\(tel.vision_available != 0 ? " · Images & PDFs Ready" : "")"
            } else {
                subtitle = "LLMs Optimized for Metal · Zero-Overhead Native Apple Silicon Engine"
            }
            chatVC.setEngineReady(true, hardwareLine: hwLine, modelSubtitle: subtitle)
            sidebarVC.updateHardwareCaption("\(devName.isEmpty ? "Apple Silicon" : devName) · \(String(format: "%.1f GB", tel.gpu_alloc_gb))")
            updateTelemetryPill(tel)
            chatVC.updateFooterHint("KV Cache: \(tel.seq_pos) / \(tel.max_seq) tokens · Ready")
            if telemetryPopover?.isShown != true {
                statusTimer?.cancel(); statusTimer = nil
            }
            if selfTestMode && selfTestStage == 0 {
                selfTestStage = 1
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) { [weak self] in
                    self?.runNextSelfTestStep()
                }
            }
        default:
            break
        }

        if telemetryPopover?.isShown == true {
            telemetryVC.update(telemetry: tel, benchResult: hasBench ? bench : nil)
        }
    }

    private func startStreamTimer() {
        streamTimer?.cancel()
        let interval = settings.uiRefreshMode.intervalSeconds
        let t = DispatchSource.makeTimerSource(queue: .main)
        t.schedule(deadline: .now() + interval, repeating: interval, leeway: .milliseconds(2))
        t.setEventHandler { [weak self] in self?.drainStreamTick() }
        t.resume()
        streamTimer = t
    }

    private func drainStreamTick() {
        var batch = LomDrainBatch()
        lom_runner_drain(runner, &batch)
        defer { lom_runner_free_drain(&batch) }

        guard batch.generation_id == activeGenId else { return }

        let thinkDelta: String
        if let p = batch.thinking_utf8, batch.thinking_len > 0 {
            thinkDelta = String(decoding: UnsafeBufferPointer(start: UnsafeRawPointer(p).assumingMemoryBound(to: UInt8.self), count: batch.thinking_len), as: UTF8.self)
        } else {
            thinkDelta = ""
        }

        let contentDelta: String
        if let p = batch.content_utf8, batch.content_len > 0 {
            contentDelta = String(decoding: UnsafeBufferPointer(start: UnsafeRawPointer(p).assumingMemoryBound(to: UInt8.self), count: batch.content_len), as: UTF8.self)
        } else {
            contentDelta = ""
        }

        if let rp = batch.raw_tokens, batch.n_raw_tokens > 0 {
            activeRawTokens.append(contentsOf: UnsafeBufferPointer(start: rp, count: Int(batch.n_raw_tokens)))
        }

        uiTicksCount += 1
        var tel = LomLiveTelemetry()
        let wantTelUpdate = (batch.finished != 0) || (uiTicksCount - lastTelemetryUpdateTick >= 6)
        if wantTelUpdate || !thinkDelta.isEmpty {
            lom_runner_get_telemetry(runner, &tel)
        }

        if !thinkDelta.isEmpty || !contentDelta.isEmpty {
            activeThinkBuffer += thinkDelta
            activeContentBuffer += contentDelta
            chatVC.appendStreamingDelta(
                thinking: thinkDelta,
                content: contentDelta,
                isThinkingNow: tel.is_thinking != 0,
                thinkingTokens: Int(tel.thinking_tokens),
                thinkingSec: tel.thinking_sec
            )
        }

        if wantTelUpdate {
            lastTelemetryUpdateTick = uiTicksCount
            updateTelemetryPill(tel)
            if telemetryPopover?.isShown == true {
                var bench = LomBenchResult()
                let hasB = lom_runner_get_last_bench(runner, &bench) != 0
                telemetryVC.update(telemetry: tel, benchResult: hasB ? bench : nil)
            }
        }

        if batch.finished != 0 {
            streamTimer?.cancel(); streamTimer = nil
            finishActiveGeneration(tel: tel, cancelled: batch.cancelled != 0)
        }
    }

    private func finishActiveGeneration(tel: LomLiveTelemetry, cancelled: Bool) {
        let metrics = MessageMetrics(
            wallTps: tel.decode_wall_tps,
            gpuTps: tel.decode_gpu_tps,
            hostOverheadPct: tel.host_overhead_pct,
            ttftMs: tel.ttft_ms,
            prefillTps: tel.prefill_tps,
            effBwGbs: tel.eff_bw_gbs,
            pctCeiling: tel.pct_hw_ceiling,
            generatedTokens: Int(tel.generated_tokens),
            thinkingTokens: Int(tel.thinking_tokens),
            thinkingSec: tel.thinking_sec,
            cacheHitTokens: Int(tel.cache_hit_tokens),
            prefilledTokens: Int(tel.prefilled_tokens)
        )

        if let sIdx = currentSessionIndex,
           let mId = activeAssistantMsgId,
           let mIdx = sessions[sIdx].messages.firstIndex(where: { $0.id == mId }) {
            sessions[sIdx].messages[mIdx].content = activeContentBuffer
            sessions[sIdx].messages[mIdx].reasoning = activeThinkBuffer
            sessions[sIdx].messages[mIdx].rawTokenIds = activeRawTokens
            sessions[sIdx].messages[mIdx].generatedThinkOff = activeGenThinkOff
            sessions[sIdx].messages[mIdx].metrics = metrics
            sessions[sIdx].updatedAt = Date()
            if !selfTestMode { store.save(sessions) }
        }

        chatVC.finalizeAssistantStreaming(
            content: activeContentBuffer,
            reasoning: activeThinkBuffer,
            metrics: metrics
        )

        activeGenId = 0
        activeAssistantMsgId = nil
        updateTelemetryPill(tel)
        let cancelTag = cancelled ? " · Stopped" : ""
        chatVC.setGenerating(false, kvHint: "KV Cache: \(tel.seq_pos) / \(tel.max_seq) tokens\(cancelTag)")
        refreshSidebar()

        if selfTestMode {
            print(String(
                format: "[SELF_TEST_TURN_%d] wall=%.2f tok/s | gpu=%.2f tok/s | overhead=%.2f%% | bw=%.1f GB/s (%.1f%%) | ttft=%.1f ms | gen=%d tok | cache_hit=%d tok | prefilled=%d tok",
                selfTestStage, metrics.wallTps, metrics.gpuTps, metrics.hostOverheadPct,
                metrics.effBwGbs, metrics.pctCeiling, metrics.ttftMs,
                metrics.generatedTokens, metrics.cacheHitTokens, metrics.prefilledTokens
            ))
            fflush(stdout)
            selfTestStage += 1
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.4) { [weak self] in
                self?.runNextSelfTestStep()
            }
        }
    }

    private func runNextSelfTestStep() {
        if selfTestStage == 1 {
            if let path = selfTestAttachPath,
               let att = AttachmentProcessor.shared.importFile(url: URL(fileURLWithPath: path), arch: activeModelArch) {
                sendUserMessage(
                    "この添付資料に書かれているタイトル、主な数値・金額、および含まれている図や項目の内容を簡潔に教えてください。",
                    attachments: [att]
                )
            } else {
                // Turn 1: Rich Japanese + Swift code prompt to test streaming speed, Japanese UTF-8, & Markdown rendering!
                sendUserMessage("Apple Silicon M1 MaxのUnified MemoryがLLM推論で高速な理由を3つの箇条書きで簡潔に解説し、最後に簡単なSwiftの関数例をコードブロックで1つ示してください。")
            }
        } else if selfTestStage == 2 {
            // Turn 2: Follow-up to prove 100% live Multi-Turn KV Prefix Cache Hit!
            if selfTestAttachPath != nil {
                sendUserMessage("ありがとう！先ほどの資料の中で最も重要な数値を1つだけ挙げて、1文で要約してください。")
            } else {
                sendUserMessage("ありがとう！ではその仕組みにおいてメモリ帯域幅が推論速度にどう影響するか、2文で簡潔に補足してください。")
            }
        } else if selfTestStage == 3 {
            // Print final assistant replies in self-test mode for verification
            if let s = currentSession {
                for (i, m) in s.messages.enumerated() where m.role == .assistant {
                    if !m.reasoning.isEmpty {
                        print("[SELF_TEST_THINK_\(i)] \(m.reasoning.prefix(180))")
                    }
                    print("[SELF_TEST_REPLY_\(i)] \(m.content)")
                }
                fflush(stdout)
            }
            // Capture Retina screenshot of the full live window (including unified toolbar!) if requested, then exit cleanly!
            if let path = selfTestScreenshotPath, let win = self.window, let targetView = win.contentView?.superview ?? win.contentView {
                win.displayIfNeeded()
                let bounds = targetView.bounds
                if let rep = targetView.bitmapImageRepForCachingDisplay(in: bounds) {
                    targetView.cacheDisplay(in: bounds, to: rep)
                    if let png = rep.representation(using: .png, properties: [:]) {
                        try? png.write(to: URL(fileURLWithPath: path))
                        print("[SELF_TEST] Saved live UI screenshot to \(path)")
                        fflush(stdout)
                    }
                }
            }
            print("[SELF_TEST] COMPLETE")
            fflush(stdout)
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.2) {
                NSApp.terminate(nil)
            }
        }
    }

    private func updateTelemetryPill(_ t: LomLiveTelemetry) {
        if t.encoding_images > 0 {
            telemetryBtn.title = " Vision (\(t.encoding_images))..."
        } else if t.decode_wall_tps > 0 {
            telemetryBtn.title = String(format: " %.1f tok/s · %.0f GB/s", t.decode_wall_tps, t.eff_bw_gbs)
        } else {
            telemetryBtn.title = " Ready · KV \(t.seq_pos)"
        }
    }

    // MARK: - Toolbar Actions

    @objc private func modelSelected(_ sender: NSPopUpButton) {
        let idx = sender.indexOfSelectedItem
        if idx < discoveredModels.count {
            let chosen = discoveredModels[idx]
            if chosen.path != settings.selectedModelPath {
                let prevArch = activeModelArch
                settings.selectedModelPath = chosen.path
                if chosen.arch.caseInsensitiveCompare(prevArch) != .orderedSame {
                    settings.applyRecommendedDefaults(forArch: chosen.arch)
                }
                settings.save()
                startModelLoad()
            }
        } else if sender.selectedItem?.title == "Choose Model Folder..." {
            let panel = NSOpenPanel()
            panel.canChooseDirectories = true
            panel.canChooseFiles = false
            panel.allowsMultipleSelection = false
            panel.message = "Select a converted LOM model directory containing manifest.json"
            panel.directoryURL = URL(fileURLWithPath: ModelDiscovery.defaultModelsRoot)
            if panel.runModal() == .OK, let url = panel.url {
                let prevArch = activeModelArch
                settings.selectedModelPath = url.path
                if let newArch = ModelDiscovery.detectArch(at: url.path),
                   newArch.caseInsensitiveCompare(prevArch) != .orderedSame {
                    settings.applyRecommendedDefaults(forArch: newArch)
                }
                settings.save()
                discoveredModels = ModelDiscovery.discoverModels()
                rebuildModelMenu()
                startModelLoad()
            } else {
                rebuildModelMenu()
            }
        }
    }

    @objc private func effortChanged(_ sender: NSSegmentedControl) {
        settings.reasoningEffort = ReasoningEffort.fromSegment(sender.selectedSegment, forArch: activeModelArch)
        settings.save()
    }

    @objc func toggleTelemetryPopover(_ sender: Any?) {
        if let pop = telemetryPopover, pop.isShown {
            pop.performClose(sender)
            return
        }
        let pop = NSPopover()
        pop.contentViewController = telemetryVC
        pop.behavior = .transient
        telemetryPopover = pop

        var tel = LomLiveTelemetry()
        lom_runner_get_telemetry(runner, &tel)
        var bench = LomBenchResult()
        let hasB = lom_runner_get_last_bench(runner, &bench) != 0
        telemetryVC.update(telemetry: tel, benchResult: hasB ? bench : nil)

        pop.show(relativeTo: telemetryBtn.bounds, of: telemetryBtn, preferredEdge: .minY)
        startStatusPolling()
    }

    @objc func toggleSettingsPopover(_ sender: Any?) {
        if let pop = settingsPopover, pop.isShown {
            pop.performClose(sender)
            return
        }
        let vc = SettingsPopoverViewController(settings: settings)
        vc.onSettingsChanged = { [weak self] newSettings, needsReload in
            guard let self = self else { return }
            self.settings = newSettings
            self.settings.save()
            if needsReload {
                self.startModelLoad()
            }
        }
        let pop = NSPopover()
        pop.contentViewController = vc
        pop.behavior = .transient
        settingsPopover = pop
        pop.show(relativeTo: settingsBtn.bounds, of: settingsBtn, preferredEdge: .minY)
    }

    @objc func toggleSidebar(_ sender: Any?) {
        splitVC.toggleSidebar(sender)
    }

    // MARK: - NSToolbarDelegate

    func toolbarAllowedItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        [.toggleSidebar, .modelPicker, .flexibleSpace, .effortControl, .telemetryPill, .settingsButton]
    }

    func toolbarDefaultItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        [.toggleSidebar, .modelPicker, .flexibleSpace, .effortControl, .telemetryPill, .settingsButton]
    }

    func toolbar(_ toolbar: NSToolbar, itemForItemIdentifier itemIdentifier: NSToolbarItem.Identifier, willBeInsertedIntoToolbar flag: Bool) -> NSToolbarItem? {
        let item = NSToolbarItem(itemIdentifier: itemIdentifier)
        switch itemIdentifier {
        case .modelPicker:
            item.label = "Model"
            item.view = modelPopup
            item.visibilityPriority = .high
        case .effortControl:
            item.label = "Reasoning"
            item.view = effortSeg
            item.visibilityPriority = .standard
        case .telemetryPill:
            item.label = "Telemetry"
            item.view = telemetryBtn
            item.visibilityPriority = .high
        case .settingsButton:
            item.label = "Settings"
            item.view = settingsBtn
            item.visibilityPriority = .high
        default:
            return nil
        }
        return item
    }
}
