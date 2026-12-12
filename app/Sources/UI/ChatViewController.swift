import AppKit

private final class FlippedDocumentView: NSView {
    override var isFlipped: Bool { true }
}

final class ComposerTextView: NSTextView {
    var onSubmit: (() -> Void)?
    var onCancelShortcut: (() -> Void)?
    var onTextHeightChange: (() -> Void)?

    override func keyDown(with event: NSEvent) {
        // Respect Japanese / CJK IME composition! Never send while marked text is active!
        if !hasMarkedText() {
            // Return (36) or Numpad Enter (76) without Shift -> send!
            if (event.keyCode == 36 || event.keyCode == 76) && !event.modifierFlags.contains(.shift) {
                onSubmit?()
                return
            }
            // Escape (53) -> stop generation
            if event.keyCode == 53 {
                onCancelShortcut?()
                return
            }
        }
        super.keyDown(with: event)
        onTextHeightChange?()
    }

    override func didChangeText() {
        super.didChangeText()
        onTextHeightChange?()
    }
}

final class ChatViewController: NSViewController {
    var onSendMessage: ((String) -> Void)?
    var onStopGeneration: (() -> Void)?
    var onRegenerateLast: (() -> Void)?

    private let scrollView = NSScrollView()
    private let docView = FlippedDocumentView()
    private let messagesStack = NSStackView()

    // Empty state view
    private let welcomeContainer = NSView()
    private let welcomeTitle = NSTextField(labelWithString: "Qwen4 Metal")
    private let welcomeSubtitle = NSTextField(labelWithString: "35B-A3B · Custom Q4_g64 Metal Engine · Zero-Bubble Pipelined Decode")
    private let welcomeHwBadge = NSTextField(labelWithString: "Apple Silicon Unified Memory")
    private let chipsStack = NSStackView()

    // Loading progress banner (non-blocking at top of chat)
    private let loadingBanner = NSView()
    private let loadingBar = NSProgressIndicator()
    private let loadingLabel = NSTextField(labelWithString: "Initializing Metal engine...")
    private var loadingBannerHeight: NSLayoutConstraint?

    // Floating composer
    private let composerContainer = NSView()
    private let composerScroll = NSScrollView()
    private let composerTextView = ComposerTextView()
    private let placeholderLabel = NSTextField(labelWithString: "Message Qwen4... (Return to send, Shift+Return for newline)")
    private let actionBtn = NSButton()
    private let hintLabel = NSTextField(labelWithString: "")
    private var composerHeightConstraint: NSLayoutConstraint?

    private var messageViews: [MessageRowView] = []
    private weak var activeStreamingRow: MessageRowView?
    private var isGenerating: Bool = false
    private var isEngineReady: Bool = false
    private var isUserPinnedToBottom: Bool = true

    override func loadView() {
        let root = NSView()
        root.wantsLayer = true
        self.view = root
    }

    override func viewDidLoad() {
        super.viewDidLoad()
        setupLoadingBanner()
        setupTranscriptScroll()
        setupWelcomeView()
        setupComposer()
        updateSendButtonState()
    }

    private func setupLoadingBanner() {
        loadingBanner.translatesAutoresizingMaskIntoConstraints = false
        loadingBanner.wantsLayer = true
        loadingBanner.layer?.cornerRadius = 10
        loadingBanner.layer?.borderWidth = 0.75

        loadingBar.translatesAutoresizingMaskIntoConstraints = false
        loadingBar.style = .bar
        loadingBar.isIndeterminate = false
        loadingBar.minValue = 0.0
        loadingBar.maxValue = 1.0
        loadingBar.doubleValue = 0.05

        loadingLabel.translatesAutoresizingMaskIntoConstraints = false
        loadingLabel.font = NSFont.monospacedDigitSystemFont(ofSize: 12, weight: .medium)
        loadingLabel.textColor = .secondaryLabelColor
        loadingLabel.lineBreakMode = .byTruncatingTail

        loadingBanner.addSubview(loadingLabel)
        loadingBanner.addSubview(loadingBar)
        view.addSubview(loadingBanner)

        let h = loadingBanner.heightAnchor.constraint(equalToConstant: 52)
        loadingBannerHeight = h

        NSLayoutConstraint.activate([
            loadingBanner.topAnchor.constraint(equalTo: view.safeAreaLayoutGuide.topAnchor, constant: 8),
            loadingBanner.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 20),
            loadingBanner.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -20),
            h,

            loadingLabel.topAnchor.constraint(equalTo: loadingBanner.topAnchor, constant: 8),
            loadingLabel.leadingAnchor.constraint(equalTo: loadingBanner.leadingAnchor, constant: 14),
            loadingLabel.trailingAnchor.constraint(equalTo: loadingBanner.trailingAnchor, constant: -14),

            loadingBar.topAnchor.constraint(equalTo: loadingLabel.bottomAnchor, constant: 6),
            loadingBar.leadingAnchor.constraint(equalTo: loadingBanner.leadingAnchor, constant: 14),
            loadingBar.trailingAnchor.constraint(equalTo: loadingBanner.trailingAnchor, constant: -14)
        ])
        updateBannerColors()
    }

    private func setupTranscriptScroll() {
        scrollView.translatesAutoresizingMaskIntoConstraints = false
        scrollView.hasVerticalScroller = true
        scrollView.drawsBackground = false
        scrollView.borderType = .noBorder
        scrollView.automaticallyAdjustsContentInsets = false
        scrollView.contentInsets = NSEdgeInsets(top: 8, left: 0, bottom: 16, right: 0)

        docView.translatesAutoresizingMaskIntoConstraints = false
        messagesStack.translatesAutoresizingMaskIntoConstraints = false
        messagesStack.orientation = .vertical
        messagesStack.alignment = .leading
        messagesStack.spacing = 6

        docView.addSubview(messagesStack)
        scrollView.documentView = docView
        view.addSubview(scrollView)

        NSLayoutConstraint.activate([
            scrollView.topAnchor.constraint(equalTo: loadingBanner.bottomAnchor, constant: 4),
            scrollView.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            scrollView.trailingAnchor.constraint(equalTo: view.trailingAnchor),

            docView.topAnchor.constraint(equalTo: scrollView.contentView.topAnchor),
            docView.leadingAnchor.constraint(equalTo: scrollView.contentView.leadingAnchor),
            docView.trailingAnchor.constraint(equalTo: scrollView.contentView.trailingAnchor),
            docView.widthAnchor.constraint(equalTo: scrollView.contentView.widthAnchor),

            messagesStack.topAnchor.constraint(equalTo: docView.topAnchor, constant: 10),
            messagesStack.leadingAnchor.constraint(equalTo: docView.leadingAnchor),
            messagesStack.trailingAnchor.constraint(equalTo: docView.trailingAnchor),
            messagesStack.bottomAnchor.constraint(equalTo: docView.bottomAnchor, constant: -10)
        ])

        scrollView.contentView.postsBoundsChangedNotifications = true
        NotificationCenter.default.addObserver(
            self, selector: #selector(scrollBoundsChanged),
            name: NSView.boundsDidChangeNotification, object: scrollView.contentView
        )
    }

    private func setupWelcomeView() {
        welcomeContainer.translatesAutoresizingMaskIntoConstraints = false

        let iconWrap = NSView()
        iconWrap.translatesAutoresizingMaskIntoConstraints = false
        iconWrap.wantsLayer = true
        iconWrap.layer?.cornerRadius = 18
        iconWrap.layer?.backgroundColor = NSColor.controlAccentColor.withAlphaComponent(0.14).cgColor

        let icon = NSImageView()
        icon.translatesAutoresizingMaskIntoConstraints = false
        icon.image = NSImage(systemSymbolName: "bolt.fill", accessibilityDescription: "Qwen4 Metal")
        icon.contentTintColor = .controlAccentColor
        icon.symbolConfiguration = NSImage.SymbolConfiguration(pointSize: 26, weight: .semibold)
        iconWrap.addSubview(icon)

        welcomeTitle.translatesAutoresizingMaskIntoConstraints = false
        welcomeTitle.font = NSFont.systemFont(ofSize: 26, weight: .bold)
        welcomeTitle.alignment = .center

        welcomeSubtitle.translatesAutoresizingMaskIntoConstraints = false
        welcomeSubtitle.font = NSFont.systemFont(ofSize: 13, weight: .regular)
        welcomeSubtitle.textColor = .secondaryLabelColor
        welcomeSubtitle.alignment = .center

        welcomeHwBadge.translatesAutoresizingMaskIntoConstraints = false
        welcomeHwBadge.font = NSFont.monospacedDigitSystemFont(ofSize: 11.5, weight: .medium)
        welcomeHwBadge.textColor = .tertiaryLabelColor
        welcomeHwBadge.alignment = .center

        chipsStack.translatesAutoresizingMaskIntoConstraints = false
        chipsStack.orientation = .vertical
        chipsStack.alignment = .centerX
        chipsStack.spacing = 8

        let starters: [(String, String)] = [
            ("時計の長針と短針が1日に重なる回数は？", "時計の長針と短針が1日に重なる回数は？わかりやすく簡潔に説明してください。"),
            ("Apple SiliconのUnified Memoryの利点を解説", "Apple SiliconのUnified MemoryアーキテクチャがローカルLLM推論で圧倒的に有利な理由を技術的に解説してください。"),
            ("Write a fast Metal compute shader example", "Write a clean Metal compute shader that performs a parallel simdgroup reduction sum in float32, and explain how it works."),
            ("SwiftでロックフリーSPSCリングバッファを実装", "Swift / C++で推論スレッドとUIスレッド間のオーバーヘッドをゼロにするSPSCリングバッファの設計を教えてください。")
        ]

        let row1 = NSStackView()
        row1.orientation = .horizontal
        row1.spacing = 8
        let row2 = NSStackView()
        row2.orientation = .horizontal
        row2.spacing = 8

        for (idx, item) in starters.enumerated() {
            let btn = makeStarterChip(title: item.0, prompt: item.1)
            if idx < 2 { row1.addArrangedSubview(btn) } else { row2.addArrangedSubview(btn) }
        }
        chipsStack.addArrangedSubview(row1)
        chipsStack.addArrangedSubview(row2)

        welcomeContainer.addSubview(iconWrap)
        welcomeContainer.addSubview(welcomeTitle)
        welcomeContainer.addSubview(welcomeSubtitle)
        welcomeContainer.addSubview(welcomeHwBadge)
        welcomeContainer.addSubview(chipsStack)
        view.addSubview(welcomeContainer)

        NSLayoutConstraint.activate([
            welcomeContainer.centerXAnchor.constraint(equalTo: view.centerXAnchor),
            welcomeContainer.centerYAnchor.constraint(equalTo: view.centerYAnchor, constant: -36),
            welcomeContainer.widthAnchor.constraint(lessThanOrEqualTo: view.widthAnchor, constant: -48),

            iconWrap.topAnchor.constraint(equalTo: welcomeContainer.topAnchor),
            iconWrap.centerXAnchor.constraint(equalTo: welcomeContainer.centerXAnchor),
            iconWrap.widthAnchor.constraint(equalToConstant: 56),
            iconWrap.heightAnchor.constraint(equalToConstant: 56),

            icon.centerXAnchor.constraint(equalTo: iconWrap.centerXAnchor),
            icon.centerYAnchor.constraint(equalTo: iconWrap.centerYAnchor),

            welcomeTitle.topAnchor.constraint(equalTo: iconWrap.bottomAnchor, constant: 14),
            welcomeTitle.centerXAnchor.constraint(equalTo: welcomeContainer.centerXAnchor),

            welcomeSubtitle.topAnchor.constraint(equalTo: welcomeTitle.bottomAnchor, constant: 6),
            welcomeSubtitle.centerXAnchor.constraint(equalTo: welcomeContainer.centerXAnchor),

            welcomeHwBadge.topAnchor.constraint(equalTo: welcomeSubtitle.bottomAnchor, constant: 4),
            welcomeHwBadge.centerXAnchor.constraint(equalTo: welcomeContainer.centerXAnchor),

            chipsStack.topAnchor.constraint(equalTo: welcomeHwBadge.bottomAnchor, constant: 24),
            chipsStack.leadingAnchor.constraint(equalTo: welcomeContainer.leadingAnchor),
            chipsStack.trailingAnchor.constraint(equalTo: welcomeContainer.trailingAnchor),
            chipsStack.bottomAnchor.constraint(equalTo: welcomeContainer.bottomAnchor)
        ])
    }

    private func makeStarterChip(title: String, prompt: String) -> NSButton {
        let b = NSButton(title: title, target: self, action: #selector(starterChipClicked(_:)))
        b.bezelStyle = .rounded
        b.controlSize = .regular
        b.font = NSFont.systemFont(ofSize: 12, weight: .regular)
        b.toolTip = prompt
        return b
    }

    @objc private func starterChipClicked(_ sender: NSButton) {
        guard isEngineReady && !isGenerating, let prompt = sender.toolTip else { return }
        onSendMessage?(prompt)
    }

    private func setupComposer() {
        composerContainer.translatesAutoresizingMaskIntoConstraints = false
        composerContainer.wantsLayer = true
        composerContainer.layer?.cornerRadius = 16
        composerContainer.layer?.borderWidth = 1.0

        composerTextView.isRichText = false
        composerTextView.allowsUndo = true
        composerTextView.font = NSFont.systemFont(ofSize: 14, weight: .regular)
        composerTextView.textColor = .labelColor
        composerTextView.insertionPointColor = .controlAccentColor
        composerTextView.drawsBackground = false
        composerTextView.textContainerInset = NSSize(width: 6, height: 8)
        composerTextView.isVerticallyResizable = true
        composerTextView.isHorizontallyResizable = false
        composerTextView.autoresizingMask = [.width]
        composerTextView.textContainer?.widthTracksTextView = true
        composerTextView.onSubmit = { [weak self] in self?.submitCurrentText() }
        composerTextView.onCancelShortcut = { [weak self] in
            if self?.isGenerating == true { self?.onStopGeneration?() }
        }
        composerTextView.onTextHeightChange = { [weak self] in
            self?.updateComposerHeight()
            self?.updateSendButtonState()
        }

        composerScroll.translatesAutoresizingMaskIntoConstraints = false
        composerScroll.documentView = composerTextView
        composerScroll.hasVerticalScroller = true
        composerScroll.autohidesScrollers = true
        composerScroll.drawsBackground = false
        composerScroll.borderType = .noBorder

        placeholderLabel.translatesAutoresizingMaskIntoConstraints = false
        placeholderLabel.font = NSFont.systemFont(ofSize: 14, weight: .regular)
        placeholderLabel.textColor = .placeholderTextColor
        placeholderLabel.isSelectable = false

        actionBtn.translatesAutoresizingMaskIntoConstraints = false
        actionBtn.isBordered = false
        actionBtn.target = self
        actionBtn.action = #selector(actionButtonClicked)
        actionBtn.symbolConfiguration = NSImage.SymbolConfiguration(pointSize: 24, weight: .medium)

        hintLabel.translatesAutoresizingMaskIntoConstraints = false
        hintLabel.font = NSFont.monospacedDigitSystemFont(ofSize: 10.5, weight: .regular)
        hintLabel.textColor = .tertiaryLabelColor
        hintLabel.alignment = .center

        composerContainer.addSubview(composerScroll)
        composerContainer.addSubview(placeholderLabel)
        composerContainer.addSubview(actionBtn)

        view.addSubview(composerContainer)
        view.addSubview(hintLabel)

        let ch = composerContainer.heightAnchor.constraint(equalToConstant: 46)
        composerHeightConstraint = ch

        NSLayoutConstraint.activate([
            scrollView.bottomAnchor.constraint(equalTo: composerContainer.topAnchor, constant: -10),

            composerContainer.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 24),
            composerContainer.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -24),
            composerContainer.bottomAnchor.constraint(equalTo: hintLabel.topAnchor, constant: -5),
            ch,

            composerScroll.topAnchor.constraint(equalTo: composerContainer.topAnchor, constant: 4),
            composerScroll.bottomAnchor.constraint(equalTo: composerContainer.bottomAnchor, constant: -4),
            composerScroll.leadingAnchor.constraint(equalTo: composerContainer.leadingAnchor, constant: 10),
            composerScroll.trailingAnchor.constraint(equalTo: actionBtn.leadingAnchor, constant: -8),

            placeholderLabel.leadingAnchor.constraint(equalTo: composerScroll.leadingAnchor, constant: 10),
            placeholderLabel.topAnchor.constraint(equalTo: composerScroll.topAnchor, constant: 8),

            actionBtn.trailingAnchor.constraint(equalTo: composerContainer.trailingAnchor, constant: -10),
            actionBtn.bottomAnchor.constraint(equalTo: composerContainer.bottomAnchor, constant: -7),
            actionBtn.widthAnchor.constraint(equalToConstant: 32),
            actionBtn.heightAnchor.constraint(equalToConstant: 32),

            hintLabel.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 24),
            hintLabel.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -24),
            hintLabel.bottomAnchor.constraint(equalTo: view.bottomAnchor, constant: -8)
        ])

        updateBannerColors()
    }

    private func updateComposerHeight() {
        let text = composerTextView.string
        placeholderLabel.isHidden = !text.isEmpty
        guard let lm = composerTextView.layoutManager, let tc = composerTextView.textContainer else { return }
        lm.ensureLayout(for: tc)
        let usedH = lm.usedRect(for: tc).height
        let targetH = min(160.0, max(46.0, ceil(usedH + 26.0)))
        if abs((composerHeightConstraint?.constant ?? 46) - targetH) > 0.5 {
            composerHeightConstraint?.constant = targetH
        }
    }

    private func updateSendButtonState() {
        let hasText = !composerTextView.string.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        if isGenerating {
            actionBtn.image = NSImage(systemSymbolName: "stop.circle.fill", accessibilityDescription: "Stop")
            actionBtn.contentTintColor = .systemRed
            actionBtn.isEnabled = true
        } else {
            actionBtn.image = NSImage(systemSymbolName: "arrow.up.circle.fill", accessibilityDescription: "Send")
            actionBtn.contentTintColor = (hasText && isEngineReady) ? .controlAccentColor : .tertiaryLabelColor
            actionBtn.isEnabled = hasText && isEngineReady
        }
    }

    @objc private func actionButtonClicked() {
        if isGenerating {
            onStopGeneration?()
        } else {
            submitCurrentText()
        }
    }

    private func submitCurrentText() {
        guard isEngineReady && !isGenerating else { return }
        let text = composerTextView.string.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        composerTextView.string = ""
        updateComposerHeight()
        updateSendButtonState()
        onSendMessage?(text)
    }

    // MARK: - Public API

    func focusComposer() {
        view.window?.makeFirstResponder(composerTextView)
    }

    func updateLoadingState(visible: Bool, progress: Float, stage: String, isError: Bool = false) {
        loadingBanner.isHidden = !visible
        loadingBannerHeight?.constant = visible ? 52 : 0
        loadingBar.doubleValue = Double(progress)
        loadingBar.isHidden = isError
        loadingLabel.stringValue = stage
        loadingLabel.textColor = isError ? .systemRed : .secondaryLabelColor
    }

    func setEngineReady(_ ready: Bool, hardwareLine: String) {
        isEngineReady = ready
        if !hardwareLine.isEmpty {
            welcomeHwBadge.stringValue = hardwareLine
        }
        updateSendButtonState()
    }

    func setGenerating(_ generating: Bool, kvHint: String) {
        isGenerating = generating
        hintLabel.stringValue = kvHint
        updateSendButtonState()
    }

    func updateFooterHint(_ text: String) {
        hintLabel.stringValue = text
    }

    func loadSession(_ session: ChatSession) {
        for v in messageViews {
            messagesStack.removeArrangedSubview(v)
            v.removeFromSuperview()
        }
        messageViews.removeAll()
        activeStreamingRow = nil

        let visibleMessages = session.messages.filter { $0.role != .system }
        welcomeContainer.isHidden = !visibleMessages.isEmpty

        for (idx, msg) in visibleMessages.enumerated() {
            let isLastAssistant = (msg.role == .assistant && idx == visibleMessages.count - 1)
            addRowView(for: msg, isStreaming: false, showRegenerate: isLastAssistant)
        }
        isUserPinnedToBottom = true
        DispatchQueue.main.async { [weak self] in
            self?.scrollToBottom(force: true)
        }
    }

    func appendUserMessage(_ msg: ChatMessage) {
        welcomeContainer.isHidden = true
        // Hide regenerate button on any previous assistant message
        for v in messageViews where v.role == .assistant {
            v.setShowRegenerate(false)
        }
        addRowView(for: msg, isStreaming: false, showRegenerate: false)
        isUserPinnedToBottom = true
        scrollToBottom(force: true)
    }

    func beginAssistantStreaming(_ msg: ChatMessage) {
        welcomeContainer.isHidden = true
        let row = addRowView(for: msg, isStreaming: true, showRegenerate: false)
        activeStreamingRow = row
        isUserPinnedToBottom = true
        scrollToBottom(force: true)
    }

    // Called at 30Hz coalesced cadence — ZERO per-token layout thrash!
    func appendStreamingDelta(
        thinking: String,
        content: String,
        isThinkingNow: Bool,
        thinkingTokens: Int,
        thinkingSec: Double
    ) {
        guard let row = activeStreamingRow else { return }
        let grew = row.appendStreaming(
            thinkingDelta: thinking,
            contentDelta: content,
            isThinkingNow: isThinkingNow,
            thinkingTokens: thinkingTokens,
            thinkingSec: thinkingSec
        )
        if grew && isUserPinnedToBottom {
            scrollToBottom(force: false)
        }
    }

    func finalizeAssistantStreaming(content: String, reasoning: String, metrics: MessageMetrics?) {
        activeStreamingRow?.finalizeStreaming(
            content: content,
            reasoning: reasoning,
            metrics: metrics,
            showRegenerate: true
        )
        activeStreamingRow = nil
        if isUserPinnedToBottom {
            DispatchQueue.main.async { [weak self] in
                self?.scrollToBottom(force: false)
            }
        }
    }

    @discardableResult
    private func addRowView(for msg: ChatMessage, isStreaming: Bool, showRegenerate: Bool) -> MessageRowView {
        let row = MessageRowView(message: msg, isStreaming: isStreaming, showRegenerate: showRegenerate)
        row.onCopy = { text in
            let pb = NSPasteboard.general
            pb.clearContents()
            pb.setString(text, forType: .string)
        }
        row.onRegenerate = { [weak self] in
            self?.onRegenerateLast?()
        }
        messagesStack.addArrangedSubview(row)
        row.widthAnchor.constraint(equalTo: messagesStack.widthAnchor).isActive = true
        messageViews.append(row)
        return row
    }

    private func scrollToBottom(force: Bool) {
        guard force || isUserPinnedToBottom else { return }
        docView.layoutSubtreeIfNeeded()
        let maxY = max(0, docView.bounds.height - scrollView.contentView.bounds.height)
        scrollView.contentView.scroll(to: NSPoint(x: 0, y: maxY))
        scrollView.reflectScrolledClipView(scrollView.contentView)
    }

    @objc private func scrollBoundsChanged() {
        let vis = scrollView.documentVisibleRect
        let totalH = docView.bounds.height
        isUserPinnedToBottom = (vis.maxY >= totalH - 48.0)
    }

    override func viewDidLayout() {
        super.viewDidLayout()
        updateBannerColors()
    }

    private func updateBannerColors() {
        view.effectiveAppearance.performAsCurrentDrawingAppearance {
            loadingBanner.layer?.backgroundColor = NSColor.labelColor.withAlphaComponent(0.035).cgColor
            loadingBanner.layer?.borderColor = NSColor.labelColor.withAlphaComponent(0.11).cgColor
            composerContainer.layer?.backgroundColor = NSColor.textBackgroundColor.cgColor
            composerContainer.layer?.borderColor = NSColor.labelColor.withAlphaComponent(0.15).cgColor
        }
    }
}
