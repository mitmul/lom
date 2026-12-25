import AppKit

// MARK: - Live Hardware Telemetry Inspector Popover (with built-in Hardware Benchmark!)

final class TelemetryPopoverViewController: NSViewController {
    var onRunBenchmark: (() -> Void)?

    private let headerLabel = NSTextField(labelWithString: "Hardware Telemetry · LOM Metal")
    private let deviceValue = NSTextField(labelWithString: "Apple Silicon")
    private let wallTpsValue = NSTextField(labelWithString: "—")
    private let gpuTpsValue = NSTextField(labelWithString: "—")
    private let overheadValue = NSTextField(labelWithString: "—")
    private let bwValue = NSTextField(labelWithString: "—")
    private let bwBar = NSProgressIndicator()
    private let ttftValue = NSTextField(labelWithString: "—")
    private let prefillValue = NSTextField(labelWithString: "—")
    private let kvValue = NSTextField(labelWithString: "—")
    private let kvBar = NSProgressIndicator()
    private let memValue = NSTextField(labelWithString: "—")
    private let cacheHitValue = NSTextField(labelWithString: "—")

    private let benchBtn = NSButton(title: "Run Hardware Limit Benchmark (100 tok)", target: nil, action: nil)
    private let benchResultLabel = NSTextField(wrappingLabelWithString: "")

    override func loadView() {
        let root = NSView(frame: NSRect(x: 0, y: 0, width: 340, height: 390))
        self.view = root
    }

    override func viewDidLoad() {
        super.viewDidLoad()
        let stack = NSStackView()
        stack.translatesAutoresizingMaskIntoConstraints = false
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 8

        headerLabel.font = NSFont.systemFont(ofSize: 13.5, weight: .semibold)
        stack.addArrangedSubview(headerLabel)

        let sep1 = NSBox(); sep1.boxType = .separator
        stack.addArrangedSubview(sep1)
        sep1.widthAnchor.constraint(equalTo: stack.widthAnchor).isActive = true

        func addRow(_ title: String, _ val: NSTextField, accent: Bool = false) {
            let row = NSStackView()
            row.orientation = .horizontal
            row.distribution = .fill
            let lbl = NSTextField(labelWithString: title)
            lbl.font = NSFont.systemFont(ofSize: 12, weight: .regular)
            lbl.textColor = .secondaryLabelColor
            val.font = NSFont.monospacedDigitSystemFont(ofSize: 12, weight: accent ? .semibold : .medium)
            val.textColor = accent ? .controlAccentColor : .labelColor
            val.alignment = .right
            let sp = NSView(); sp.setContentHuggingPriority(.defaultLow, for: .horizontal)
            row.addArrangedSubview(lbl)
            row.addArrangedSubview(sp)
            row.addArrangedSubview(val)
            stack.addArrangedSubview(row)
            row.widthAnchor.constraint(equalTo: stack.widthAnchor).isActive = true
        }

        addRow("GPU Device", deviceValue)
        addRow("Decode Wall Speed", wallTpsValue, accent: true)
        addRow("Decode Pure GPU Speed", gpuTpsValue)
        addRow("Host + UI Overhead", overheadValue)
        addRow("Effective DRAM BW", bwValue)

        bwBar.style = .bar
        bwBar.isIndeterminate = false
        bwBar.minValue = 0; bwBar.maxValue = 100
        stack.addArrangedSubview(bwBar)
        bwBar.widthAnchor.constraint(equalTo: stack.widthAnchor).isActive = true

        addRow("Time to First Token", ttftValue)
        addRow("Prefill Throughput", prefillValue)
        addRow("Prefix KV Cache Hit", cacheHitValue)
        addRow("Active Context (KV)", kvValue)

        kvBar.style = .bar
        kvBar.isIndeterminate = false
        kvBar.minValue = 0; kvBar.maxValue = 100
        stack.addArrangedSubview(kvBar)
        kvBar.widthAnchor.constraint(equalTo: stack.widthAnchor).isActive = true

        addRow("GPU Pinned Memory", memValue)

        let sep2 = NSBox(); sep2.boxType = .separator
        stack.addArrangedSubview(sep2)
        sep2.widthAnchor.constraint(equalTo: stack.widthAnchor).isActive = true

        benchBtn.bezelStyle = .rounded
        benchBtn.controlSize = .regular
        benchBtn.target = self
        benchBtn.action = #selector(benchClicked)
        stack.addArrangedSubview(benchBtn)
        benchBtn.widthAnchor.constraint(equalTo: stack.widthAnchor).isActive = true

        benchResultLabel.font = NSFont.monospacedDigitSystemFont(ofSize: 11, weight: .regular)
        benchResultLabel.textColor = .secondaryLabelColor
        benchResultLabel.stringValue = "Verifies live Apple Silicon GPU-pipelined decode vs raw DRAM bandwidth ceiling."
        stack.addArrangedSubview(benchResultLabel)
        benchResultLabel.widthAnchor.constraint(equalTo: stack.widthAnchor).isActive = true

        view.addSubview(stack)
        NSLayoutConstraint.activate([
            stack.topAnchor.constraint(equalTo: view.topAnchor, constant: 14),
            stack.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 16),
            stack.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -16),
            stack.bottomAnchor.constraint(lessThanOrEqualTo: view.bottomAnchor, constant: -14)
        ])
    }

    func update(telemetry t: LomLiveTelemetry, benchResult: LomBenchResult?) {
        let devName = lomCString(t.device_name)
        let quantDesc = lomCString(t.quant_desc)
        if !quantDesc.isEmpty {
            headerLabel.stringValue = "Hardware Telemetry · \(quantDesc)"
        }
        deviceValue.stringValue = devName.isEmpty ? "Apple Silicon" : devName

        if t.decode_wall_tps > 0 {
            wallTpsValue.stringValue = String(format: "%.2f tok/s (%.2f ms)", t.decode_wall_tps, 1000.0 / t.decode_wall_tps)
        } else {
            wallTpsValue.stringValue = "—"
        }
        if t.decode_gpu_tps > 0 {
            gpuTpsValue.stringValue = String(format: "%.2f tok/s (%.2f ms)", t.decode_gpu_tps, 1000.0 / t.decode_gpu_tps)
            let ov = t.host_overhead_pct
            overheadValue.stringValue = String(format: "%.2f%%", ov)
            overheadValue.textColor = (ov < 3.0) ? .systemGreen : .systemOrange
        } else {
            gpuTpsValue.stringValue = "—"
            overheadValue.stringValue = "—"
            overheadValue.textColor = .labelColor
        }
        if t.eff_bw_gbs > 0 {
            bwValue.stringValue = String(format: "%.1f GB/s (%.1f%% peak)", t.eff_bw_gbs, t.pct_hw_ceiling)
            bwBar.doubleValue = min(100.0, t.pct_hw_ceiling)
        } else {
            bwValue.stringValue = "— / 356.2 GB/s"
            bwBar.doubleValue = 0
        }

        ttftValue.stringValue = t.ttft_ms > 0 ? String(format: "%.1f ms", t.ttft_ms) : "—"
        prefillValue.stringValue = t.prefill_tps > 0 ? String(format: "%.1f tok/s (%d tok)", t.prefill_tps, t.prefilled_tokens) : "—"
        if t.mtp_drafted > 0 {
            let pct = 100.0 * Double(t.mtp_accepted) / Double(t.mtp_drafted)
            let reused = t.cache_hit_tokens > 0 ? "\(t.cache_hit_tokens) tok reused, " : ""
            cacheHitValue.stringValue = reused + String(format: "drafts accepted: %d/%d (%.1f%%)", t.mtp_accepted, t.mtp_drafted, pct)
        } else {
            cacheHitValue.stringValue = t.cache_hit_tokens > 0 ? "\(t.cache_hit_tokens) tok reused (0ms)" : "0 tok (fresh)"
        }

        let maxSeq = max(1, Int(t.max_seq))
        let nf = NumberFormatter()
        nf.numberStyle = .decimal
        let posStr = nf.string(from: NSNumber(value: t.seq_pos)) ?? "\(t.seq_pos)"
        let maxStr = nf.string(from: NSNumber(value: maxSeq)) ?? "\(maxSeq)"
        kvValue.stringValue = "\(posStr) / \(maxStr)"
        kvBar.doubleValue = min(100.0, 100.0 * Double(t.seq_pos) / Double(maxSeq))

        if t.gpu_alloc_gb > 0 {
            memValue.stringValue = String(format: "%.2f / %.1f GB (ResidencySet)", t.gpu_alloc_gb, t.gpu_max_gb)
        }

        let isReady = (t.state == LOM_RUNNER_READY.rawValue)
        let isBench = (t.state == LOM_RUNNER_BENCH.rawValue)
        let canBench = (t.capabilities & LOM_CAP_BENCHMARK.rawValue) != 0
        benchBtn.isEnabled = isReady && canBench
        benchBtn.title = isBench ? "Running 100-token GPU benchmark..." : "Run Hardware Limit Benchmark (100 tok)"

        if let b = benchResult {
            let ov = b.pipelined_gpu_tps > 0 ? (100.0 * (1.0 / b.pipelined_wall_tps - 1.0 / b.pipelined_gpu_tps) / (1.0 / b.pipelined_gpu_tps)) : 0
            benchResultLabel.stringValue = String(
                format: "Pipelined: %.2f tok/s wall | %.2f tok/s GPU (%.2f%% ovh)\nBandwidth: %.1f GB/s (%.1f%% of 356.2 GB/s ceiling)\nSync Baseline: %.2f tok/s wall (%.2f tok/s GPU)",
                b.pipelined_wall_tps, b.pipelined_gpu_tps, ov,
                b.pipelined_bw_gbs, b.pct_of_ceiling,
                b.wall_tps, b.gpu_tps
            )
        }
    }

    @objc private func benchClicked() {
        onRunBenchmark?()
    }
}

// MARK: - Generation & Hardware Settings Popover

final class SettingsPopoverViewController: NSViewController {
    var settings: AppSettings
    var apiServerURL: String = ""
    var onSettingsChanged: ((AppSettings, Bool) -> Void)? // (newSettings, needsEngineReload)

    private static let contextPresets: [(tokens: Int32, title: String)] = [
        (4_096,     "4,096 tokens (4K)"),
        (8_192,     "8,192 tokens (8K)"),
        (16_384,    "16,384 tokens (16K)"),
        (32_768,    "32,768 tokens (32K)"),
        (65_536,    "65,536 tokens (64K)"),
        (131_072,   "131,072 tokens (128K)"),
        (262_144,   "262,144 tokens (256K)"),
        (524_288,   "524,288 tokens (512K)"),
        (1_048_576, "1,048,576 tokens (1M Max)")
    ]

    private let tempSlider = NSSlider(value: 0.7, minValue: 0.0, maxValue: 1.5, target: nil, action: nil)
    private let tempLbl = NSTextField(labelWithString: "0.70")
    private let topPSlider = NSSlider(value: 0.95, minValue: 0.1, maxValue: 1.0, target: nil, action: nil)
    private let topPLbl = NSTextField(labelWithString: "0.95")
    private let topKSlider = NSSlider(value: 20, minValue: 0, maxValue: 100, target: nil, action: nil)
    private let topKLbl = NSTextField(labelWithString: "20")
    private let maxTokSlider = NSSlider(value: 2048, minValue: 128, maxValue: 32768, target: nil, action: nil)
    private let maxTokLbl = NSTextField(labelWithString: "2048")

    private let ctxPopup = NSPopUpButton()
    private let refreshPopup = NSPopUpButton()
    private let mtpPopup = NSPopUpButton()
    private let preserveCheck = NSButton(checkboxWithTitle: "Preserve thinking blocks across turns", target: nil, action: nil)
    private let claudePermPopup = NSPopUpButton()
    private let codexSandboxPopup = NSPopUpButton()
    private let hermesToolsetPopup = NSPopUpButton()
    private let workspaceValLbl = NSTextField(labelWithString: "")
    private let harnessInfoLbl = NSTextField(wrappingLabelWithString: "")
    private let systemPromptView = NSTextView()

    init(settings: AppSettings, apiServerURL: String = "") {
        self.settings = settings
        self.apiServerURL = apiServerURL
        super.init(nibName: nil, bundle: nil)
    }

    required init?(coder: NSCoder) { fatalError() }

    override func loadView() {
        self.view = NSView(frame: NSRect(x: 0, y: 0, width: 390, height: 655))
    }

    override func viewDidLoad() {
        super.viewDidLoad()
        let stack = NSStackView()
        stack.translatesAutoresizingMaskIntoConstraints = false
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 10

        let title = NSTextField(labelWithString: "Inference & Hardware Settings")
        title.font = NSFont.systemFont(ofSize: 13.5, weight: .semibold)
        stack.addArrangedSubview(title)

        func addSlider(_ label: String, _ slider: NSSlider, _ valLbl: NSTextField) {
            let hdr = NSStackView()
            hdr.orientation = .horizontal
            let l = NSTextField(labelWithString: label)
            l.font = NSFont.systemFont(ofSize: 12, weight: .medium)
            l.textColor = .secondaryLabelColor
            valLbl.font = NSFont.monospacedDigitSystemFont(ofSize: 12, weight: .semibold)
            valLbl.alignment = .right
            let sp = NSView(); sp.setContentHuggingPriority(.defaultLow, for: .horizontal)
            hdr.addArrangedSubview(l); hdr.addArrangedSubview(sp); hdr.addArrangedSubview(valLbl)
            stack.addArrangedSubview(hdr)
            hdr.widthAnchor.constraint(equalTo: stack.widthAnchor).isActive = true

            slider.target = self
            slider.action = #selector(controlChanged)
            stack.addArrangedSubview(slider)
            slider.widthAnchor.constraint(equalTo: stack.widthAnchor).isActive = true
        }

        tempSlider.doubleValue = Double(settings.temperature)
        topPSlider.doubleValue = Double(settings.topP)
        topKSlider.doubleValue = Double(settings.topK)
        maxTokSlider.doubleValue = Double(settings.maxNewTokens)
        addSlider("Temperature (0 = Greedy)", tempSlider, tempLbl)
        addSlider("Top-P (Nucleus)", topPSlider, topPLbl)
        addSlider("Top-K (0 = Off)", topKSlider, topKLbl)
        addSlider("Max New Tokens", maxTokSlider, maxTokLbl)

        let sep = NSBox(); sep.boxType = .separator
        stack.addArrangedSubview(sep)
        sep.widthAnchor.constraint(equalTo: stack.widthAnchor).isActive = true

        func addPopupRow(_ label: String, _ popup: NSPopUpButton) {
            let row = NSStackView()
            row.orientation = .horizontal
            let l = NSTextField(labelWithString: label)
            l.font = NSFont.systemFont(ofSize: 12, weight: .medium)
            l.textColor = .secondaryLabelColor
            let sp = NSView(); sp.setContentHuggingPriority(.defaultLow, for: .horizontal)
            popup.target = self
            popup.action = #selector(popupChanged(_:))
            row.addArrangedSubview(l); row.addArrangedSubview(sp); row.addArrangedSubview(popup)
            stack.addArrangedSubview(row)
            row.widthAnchor.constraint(equalTo: stack.widthAnchor).isActive = true
        }

        ctxPopup.addItems(withTitles: Self.contextPresets.map { $0.title })
        let ctxIdx = Self.contextPresets.firstIndex(where: { settings.contextLength <= $0.tokens })
            ?? (Self.contextPresets.count - 1)
        ctxPopup.selectItem(at: ctxIdx)
        addPopupRow("Context Window", ctxPopup)

        refreshPopup.addItems(withTitles: UIRefreshMode.allCases.map { $0.displayName })
        refreshPopup.selectItem(at: UIRefreshMode.allCases.firstIndex(of: settings.uiRefreshMode) ?? 1)
        addPopupRow("UI Stream Cadence", refreshPopup)

        mtpPopup.addItems(withTitles: ["Auto (Draft Model If Installed)", "Off (M=1 Pipelined + Prefix Cache)", "Lossless Speculative (Level 1)", "Lossless Speculative (Level 2)", "Lossless Speculative (Level 3)"])
        mtpPopup.selectItem(at: max(0, min(4, Int(settings.mtpK) + 1)))
        addPopupRow("Speculative Decode", mtpPopup)

        preserveCheck.state = settings.preserveThinking ? .on : .off
        preserveCheck.target = self
        preserveCheck.action = #selector(controlChanged)
        stack.addArrangedSubview(preserveCheck)

        let sepHarness = NSBox(); sepHarness.boxType = .separator
        stack.addArrangedSubview(sepHarness)
        sepHarness.widthAnchor.constraint(equalTo: stack.widthAnchor).isActive = true

        let harnessTitle = NSTextField(labelWithString: "Agent Harnesses (Claude Code / Codex / Hermes)")
        harnessTitle.font = NSFont.systemFont(ofSize: 12.5, weight: .semibold)
        stack.addArrangedSubview(harnessTitle)

        // Workspace folder row
        let wsRow = NSStackView()
        wsRow.orientation = .horizontal
        wsRow.spacing = 6
        let wsLbl = NSTextField(labelWithString: "Workspace")
        wsLbl.font = NSFont.systemFont(ofSize: 12, weight: .medium)
        wsLbl.textColor = .secondaryLabelColor
        wsLbl.setContentHuggingPriority(.required, for: .horizontal)

        workspaceValLbl.font = NSFont.monospacedSystemFont(ofSize: 11, weight: .regular)
        workspaceValLbl.textColor = .labelColor
        workspaceValLbl.lineBreakMode = .byTruncatingHead
        workspaceValLbl.stringValue = (settings.workspacePath as NSString).abbreviatingWithTildeInPath
        workspaceValLbl.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

        let wsBtn = NSButton(title: "Choose...", target: self, action: #selector(chooseWorkspaceClicked))
        wsBtn.bezelStyle = .rounded
        wsBtn.controlSize = .small
        wsBtn.setContentHuggingPriority(.required, for: .horizontal)

        wsRow.addArrangedSubview(wsLbl)
        wsRow.addArrangedSubview(workspaceValLbl)
        wsRow.addArrangedSubview(wsBtn)
        stack.addArrangedSubview(wsRow)
        wsRow.widthAnchor.constraint(equalTo: stack.widthAnchor).isActive = true

        claudePermPopup.addItems(withTitles: ClaudePermissionMode.allCases.map { $0.displayName })
        claudePermPopup.selectItem(at: ClaudePermissionMode.allCases.firstIndex(of: settings.claudePermissionMode) ?? 0)
        addPopupRow("Claude Permissions", claudePermPopup)

        codexSandboxPopup.addItems(withTitles: CodexSandboxMode.allCases.map { $0.displayName })
        codexSandboxPopup.selectItem(at: CodexSandboxMode.allCases.firstIndex(of: settings.codexSandboxMode) ?? 0)
        addPopupRow("Codex Sandbox", codexSandboxPopup)

        hermesToolsetPopup.addItems(withTitles: HermesToolsetPreset.allCases.map { $0.displayName })
        hermesToolsetPopup.selectItem(at: HermesToolsetPreset.allCases.firstIndex(of: settings.hermesToolsetPreset) ?? 0)
        addPopupRow("Hermes Toolsets", hermesToolsetPopup)

        let claudeBin = HarnessCLIResolver.resolve(harness: .claudeCode, customPath: settings.claudeCliPath)
        let codexBin  = HarnessCLIResolver.resolve(harness: .codex, customPath: settings.codexCliPath)
        let hermesBin = HarnessCLIResolver.resolve(harness: .hermes, customPath: settings.hermesCliPath)
        var infoLines: [String] = []
        infoLines.append("Claude CLI: \(claudeBin ?? "Not installed")")
        infoLines.append("Codex CLI: \(codexBin ?? "Not installed")")
        infoLines.append("Hermes CLI: \(hermesBin ?? "Not installed")")
        if !apiServerURL.isEmpty {
            infoLines.append("Local API: \(apiServerURL) (Anthropic + Responses + Chat)")
        }
        harnessInfoLbl.font = NSFont.monospacedSystemFont(ofSize: 10.5, weight: .regular)
        harnessInfoLbl.textColor = .tertiaryLabelColor
        harnessInfoLbl.stringValue = infoLines.joined(separator: "\n")
        stack.addArrangedSubview(harnessInfoLbl)
        harnessInfoLbl.widthAnchor.constraint(equalTo: stack.widthAnchor).isActive = true

        let sysLbl = NSTextField(labelWithString: "System Prompt (optional)")
        sysLbl.font = NSFont.systemFont(ofSize: 12, weight: .medium)
        sysLbl.textColor = .secondaryLabelColor
        stack.addArrangedSubview(sysLbl)

        let sysScroll = NSScrollView()
        sysScroll.translatesAutoresizingMaskIntoConstraints = false
        sysScroll.hasVerticalScroller = true
        sysScroll.borderType = .bezelBorder
        systemPromptView.isRichText = false
        systemPromptView.font = NSFont.systemFont(ofSize: 12)
        systemPromptView.string = settings.systemPrompt
        systemPromptView.isVerticallyResizable = true
        systemPromptView.autoresizingMask = [.width]
        systemPromptView.textContainer?.widthTracksTextView = true
        sysScroll.documentView = systemPromptView
        stack.addArrangedSubview(sysScroll)
        sysScroll.widthAnchor.constraint(equalTo: stack.widthAnchor).isActive = true
        sysScroll.heightAnchor.constraint(equalToConstant: 72).isActive = true

        view.addSubview(stack)
        NSLayoutConstraint.activate([
            stack.topAnchor.constraint(equalTo: view.topAnchor, constant: 14),
            stack.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 16),
            stack.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -16),
            stack.bottomAnchor.constraint(lessThanOrEqualTo: view.bottomAnchor, constant: -14)
        ])
        refreshLabels()
    }

    override func viewWillDisappear() {
        super.viewWillDisappear()
        let sp = systemPromptView.string.trimmingCharacters(in: .whitespacesAndNewlines)
        if sp != settings.systemPrompt {
            settings.systemPrompt = sp
            onSettingsChanged?(settings, false)
        }
    }

    private func refreshLabels() {
        tempLbl.stringValue   = String(format: "%.2f", settings.temperature)
        topPLbl.stringValue   = String(format: "%.2f", settings.topP)
        topKLbl.stringValue   = "\(settings.topK)"
        maxTokLbl.stringValue = "\(settings.maxNewTokens)"
    }

    @objc private func controlChanged() {
        settings.temperature      = Float((tempSlider.doubleValue * 20.0).rounded() / 20.0)
        settings.topP             = Float((topPSlider.doubleValue * 100.0).rounded() / 100.0)
        settings.topK             = Int32(topKSlider.doubleValue.rounded())
        settings.maxNewTokens     = Int32((maxTokSlider.doubleValue / 64.0).rounded() * 64.0)
        settings.preserveThinking = (preserveCheck.state == .on)
        refreshLabels()
        onSettingsChanged?(settings, false)
    }

    @objc private func popupChanged(_ sender: NSPopUpButton) {
        var needsReload = false
        if sender === ctxPopup {
            let idx = max(0, min(Self.contextPresets.count - 1, ctxPopup.indexOfSelectedItem))
            let newCtx = Self.contextPresets[idx].tokens
            if newCtx != settings.contextLength {
                settings.contextLength = newCtx
                needsReload = true
            }
        } else if sender === refreshPopup {
            let idx = max(0, min(UIRefreshMode.allCases.count - 1, refreshPopup.indexOfSelectedItem))
            settings.uiRefreshMode = UIRefreshMode.allCases[idx]
        } else if sender === mtpPopup {
            settings.mtpK = Int32(max(0, min(4, mtpPopup.indexOfSelectedItem))) - 1
        } else if sender === claudePermPopup {
            let idx = max(0, min(ClaudePermissionMode.allCases.count - 1, claudePermPopup.indexOfSelectedItem))
            settings.claudePermissionMode = ClaudePermissionMode.allCases[idx]
        } else if sender === codexSandboxPopup {
            let idx = max(0, min(CodexSandboxMode.allCases.count - 1, codexSandboxPopup.indexOfSelectedItem))
            settings.codexSandboxMode = CodexSandboxMode.allCases[idx]
        } else if sender === hermesToolsetPopup {
            let idx = max(0, min(HermesToolsetPreset.allCases.count - 1, hermesToolsetPopup.indexOfSelectedItem))
            settings.hermesToolsetPreset = HermesToolsetPreset.allCases[idx]
        }
        onSettingsChanged?(settings, needsReload)
    }

    @objc private func chooseWorkspaceClicked() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.message = "Select working directory for Claude Code and Codex harnesses"
        if !settings.workspacePath.isEmpty {
            panel.directoryURL = URL(fileURLWithPath: settings.workspacePath)
        }
        if panel.runModal() == .OK, let url = panel.url {
            settings.workspacePath = url.path
            workspaceValLbl.stringValue = (url.path as NSString).abbreviatingWithTildeInPath
            onSettingsChanged?(settings, false)
        }
    }
}
