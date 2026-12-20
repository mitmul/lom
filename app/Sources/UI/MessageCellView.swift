import AppKit

// Lightweight non-scrolling NSTextView that reports its exact intrinsic height without layout thrashing
final class AutoHeightTextView: NSTextView {
    private var lastWidth: CGFloat = 0
    private var cachedHeight: CGFloat = 20

    override var intrinsicContentSize: NSSize {
        return NSSize(width: NSView.noIntrinsicMetric, height: max(20, cachedHeight))
    }

    override func layout() {
        super.layout()
        if abs(bounds.width - lastWidth) > 0.5 && bounds.width > 10 {
            lastWidth = bounds.width
            recomputeHeightIfNeeded()
        }
    }

    @discardableResult
    func recomputeHeightIfNeeded() -> Bool {
        guard let tc = textContainer, let lm = layoutManager else { return false }
        let width = bounds.width > 10 ? bounds.width : (superview?.bounds.width ?? 600)
        if abs(tc.containerSize.width - width) > 0.5 {
            tc.containerSize = NSSize(width: width, height: CGFloat.greatestFiniteMagnitude)
        }
        lm.ensureLayout(for: tc)
        let used = lm.usedRect(for: tc)
        let newH = ceil(used.height + textContainerInset.height * 2.0 + 2.0)
        if abs(newH - cachedHeight) > 0.5 {
            cachedHeight = newH
            invalidateIntrinsicContentSize()
            return true
        }
        return false
    }
}

// Styled code block card with language header and one-click Copy button
final class CodeBlockView: NSView {
    private let codeString: String
    private let headerBar = NSView()
    private let copyButton = NSButton()

    init(language: String, code: String, attributed: NSAttributedString) {
        self.codeString = code
        super.init(frame: .zero)
        translatesAutoresizingMaskIntoConstraints = false
        wantsLayer = true
        layer?.cornerRadius = 10
        layer?.borderWidth = 1.0
        layer?.masksToBounds = true

        // Header bar
        headerBar.translatesAutoresizingMaskIntoConstraints = false
        headerBar.wantsLayer = true
        updateLayerColors()

        let langLabel = NSTextField(labelWithString: language.isEmpty ? "code" : language.lowercased())
        langLabel.translatesAutoresizingMaskIntoConstraints = false
        langLabel.font = NSFont.monospacedSystemFont(ofSize: 11, weight: .medium)
        langLabel.textColor = .secondaryLabelColor

        copyButton.translatesAutoresizingMaskIntoConstraints = false
        copyButton.bezelStyle = .inline
        copyButton.isBordered = false
        copyButton.font = NSFont.systemFont(ofSize: 11, weight: .medium)
        copyButton.contentTintColor = .secondaryLabelColor
        copyButton.title = " Copy"
        if let img = NSImage(systemSymbolName: "doc.on.doc", accessibilityDescription: "Copy code") {
            copyButton.image = img
            copyButton.imagePosition = .imageLeading
        }
        copyButton.target = self
        copyButton.action = #selector(copyClicked)

        let sep = NSBox()
        sep.translatesAutoresizingMaskIntoConstraints = false
        sep.boxType = .separator

        headerBar.addSubview(langLabel)
        headerBar.addSubview(copyButton)

        // Horizontally scrollable code text view
        let tv = AutoHeightTextView()
        tv.translatesAutoresizingMaskIntoConstraints = false
        tv.isEditable = false
        tv.isSelectable = true
        tv.drawsBackground = false
        tv.textContainerInset = NSSize(width: 12, height: 10)
        tv.textContainer?.lineFragmentPadding = 0
        tv.textContainer?.widthTracksTextView = true
        tv.textStorage?.setAttributedString(attributed)

        addSubview(headerBar)
        addSubview(sep)
        addSubview(tv)

        NSLayoutConstraint.activate([
            headerBar.topAnchor.constraint(equalTo: topAnchor),
            headerBar.leadingAnchor.constraint(equalTo: leadingAnchor),
            headerBar.trailingAnchor.constraint(equalTo: trailingAnchor),
            headerBar.heightAnchor.constraint(equalToConstant: 28),

            langLabel.leadingAnchor.constraint(equalTo: headerBar.leadingAnchor, constant: 12),
            langLabel.centerYAnchor.constraint(equalTo: headerBar.centerYAnchor),

            copyButton.trailingAnchor.constraint(equalTo: headerBar.trailingAnchor, constant: -10),
            copyButton.centerYAnchor.constraint(equalTo: headerBar.centerYAnchor),

            sep.topAnchor.constraint(equalTo: headerBar.bottomAnchor),
            sep.leadingAnchor.constraint(equalTo: leadingAnchor),
            sep.trailingAnchor.constraint(equalTo: trailingAnchor),

            tv.topAnchor.constraint(equalTo: sep.bottomAnchor),
            tv.leadingAnchor.constraint(equalTo: leadingAnchor),
            tv.trailingAnchor.constraint(equalTo: trailingAnchor),
            tv.bottomAnchor.constraint(equalTo: bottomAnchor)
        ])
    }

    required init?(coder: NSCoder) { fatalError() }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        updateLayerColors()
    }

    override func viewDidChangeEffectiveAppearance() {
        super.viewDidChangeEffectiveAppearance()
        updateLayerColors()
    }

    private func updateLayerColors() {
        effectiveAppearance.performAsCurrentDrawingAppearance {
            layer?.backgroundColor = NSColor.labelColor.withAlphaComponent(0.032).cgColor
            layer?.borderColor = NSColor.labelColor.withAlphaComponent(0.11).cgColor
            headerBar.layer?.backgroundColor = NSColor.labelColor.withAlphaComponent(0.035).cgColor
        }
    }

    @objc private func copyClicked() {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(codeString, forType: .string)
        copyButton.title = " Copied"
        if let img = NSImage(systemSymbolName: "checkmark", accessibilityDescription: "Copied") {
            copyButton.image = img
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) { [weak self] in
            self?.copyButton.title = " Copy"
            self?.copyButton.image = NSImage(systemSymbolName: "doc.on.doc", accessibilityDescription: "Copy code")
        }
    }
}

// Clickable preview card for sent image & PDF attachments in user messages
final class MessageAttachmentCardView: NSView {
    private let filePath: String

    init(attachment: ChatAttachment) {
        self.filePath = attachment.storedPath
        super.init(frame: .zero)
        translatesAutoresizingMaskIntoConstraints = false
        wantsLayer = true
        layer?.cornerRadius = 11
        layer?.borderWidth = 0.75
        layer?.masksToBounds = true
        toolTip = "\(attachment.fileName) (\(attachment.subtitleText)) — Click to open"

        switch attachment.kind {
        case .image:
            let iv = NSImageView()
            iv.translatesAutoresizingMaskIntoConstraints = false
            iv.imageScaling = .scaleProportionallyUpOrDown
            iv.imageAlignment = .alignCenter
            let thumb = AttachmentProcessor.shared.makeThumbnail(for: attachment, maxDimension: 360)
            iv.image = thumb
            addSubview(iv)

            let aspect: CGFloat
            if attachment.pixelWidth > 0 && attachment.pixelHeight > 0 {
                aspect = CGFloat(attachment.pixelWidth) / CGFloat(attachment.pixelHeight)
            } else if let sz = thumb?.size, sz.height > 0 {
                aspect = sz.width / sz.height
            } else {
                aspect = 4.0 / 3.0
            }
            let maxW: CGFloat = 220
            let maxH: CGFloat = 165
            let w: CGFloat
            let h: CGFloat
            if aspect >= maxW / maxH {
                w = maxW
                h = max(56, (maxW / aspect).rounded())
            } else {
                h = maxH
                w = max(56, (maxH * aspect).rounded())
            }
            NSLayoutConstraint.activate([
                widthAnchor.constraint(equalToConstant: w),
                heightAnchor.constraint(equalToConstant: h),
                iv.topAnchor.constraint(equalTo: topAnchor),
                iv.bottomAnchor.constraint(equalTo: bottomAnchor),
                iv.leadingAnchor.constraint(equalTo: leadingAnchor),
                iv.trailingAnchor.constraint(equalTo: trailingAnchor)
            ])

        case .pdf:
            let thumbView = NSImageView()
            thumbView.translatesAutoresizingMaskIntoConstraints = false
            thumbView.wantsLayer = true
            thumbView.layer?.cornerRadius = 5
            thumbView.layer?.masksToBounds = true
            thumbView.layer?.borderWidth = 0.5
            thumbView.layer?.borderColor = NSColor.labelColor.withAlphaComponent(0.14).cgColor
            thumbView.imageScaling = .scaleProportionallyUpOrDown
            thumbView.image = AttachmentProcessor.shared.makeThumbnail(for: attachment, maxDimension: 120)
                ?? NSImage(systemSymbolName: "doc.richtext.fill", accessibilityDescription: "PDF")

            let badge = NSTextField(labelWithString: "PDF")
            badge.translatesAutoresizingMaskIntoConstraints = false
            badge.font = NSFont.systemFont(ofSize: 9.5, weight: .bold)
            badge.textColor = .white
            badge.alignment = .center
            badge.wantsLayer = true
            badge.layer?.cornerRadius = 4
            badge.layer?.backgroundColor = NSColor.systemRed.withAlphaComponent(0.88).cgColor

            let title = NSTextField(labelWithString: attachment.fileName)
            title.translatesAutoresizingMaskIntoConstraints = false
            title.font = NSFont.systemFont(ofSize: 12.5, weight: .medium)
            title.textColor = .labelColor
            title.lineBreakMode = .byTruncatingMiddle
            title.maximumNumberOfLines = 1

            let sub = NSTextField(labelWithString: attachment.subtitleText)
            sub.translatesAutoresizingMaskIntoConstraints = false
            sub.font = NSFont.monospacedDigitSystemFont(ofSize: 10.5, weight: .regular)
            sub.textColor = .secondaryLabelColor
            sub.lineBreakMode = .byTruncatingTail

            addSubview(thumbView)
            addSubview(badge)
            addSubview(title)
            addSubview(sub)

            NSLayoutConstraint.activate([
                widthAnchor.constraint(greaterThanOrEqualToConstant: 190),
                widthAnchor.constraint(lessThanOrEqualToConstant: 260),
                heightAnchor.constraint(equalToConstant: 64),

                thumbView.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 8),
                thumbView.centerYAnchor.constraint(equalTo: centerYAnchor),
                thumbView.widthAnchor.constraint(equalToConstant: 38),
                thumbView.heightAnchor.constraint(equalToConstant: 50),

                badge.topAnchor.constraint(equalTo: topAnchor, constant: 12),
                badge.leadingAnchor.constraint(equalTo: thumbView.trailingAnchor, constant: 10),
                badge.widthAnchor.constraint(equalToConstant: 28),
                badge.heightAnchor.constraint(equalToConstant: 15),

                title.centerYAnchor.constraint(equalTo: badge.centerYAnchor),
                title.leadingAnchor.constraint(equalTo: badge.trailingAnchor, constant: 6),
                title.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -10),

                sub.topAnchor.constraint(equalTo: badge.bottomAnchor, constant: 6),
                sub.leadingAnchor.constraint(equalTo: thumbView.trailingAnchor, constant: 10),
                sub.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -10)
            ])
        }

        let click = NSClickGestureRecognizer(target: self, action: #selector(openFile))
        addGestureRecognizer(click)
        updateColors()
    }

    required init?(coder: NSCoder) { fatalError() }

    @objc private func openFile() {
        let url = URL(fileURLWithPath: filePath)
        if FileManager.default.fileExists(atPath: url.path) {
            NSWorkspace.shared.open(url)
        }
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        updateColors()
    }

    override func viewDidChangeEffectiveAppearance() {
        super.viewDidChangeEffectiveAppearance()
        updateColors()
    }

    private func updateColors() {
        effectiveAppearance.performAsCurrentDrawingAppearance {
            layer?.backgroundColor = NSColor.labelColor.withAlphaComponent(0.04).cgColor
            layer?.borderColor = NSColor.labelColor.withAlphaComponent(0.14).cgColor
        }
    }
}

// Collapsible native macOS card showing a live or completed agent tool invocation (Claude Code / Codex)
final class ToolActivityCardView: NSView {
    private(set) var item: ToolActivityItem
    private let headerBtn = NSButton()
    private let iconView = NSImageView()
    private let nameBadge = NSTextField(labelWithString: "")
    private let summaryLabel = NSTextField(labelWithString: "")
    private let spinner = NSProgressIndicator()
    private let statusIcon = NSImageView()
    private let chevronLabel = NSTextField(labelWithString: "▸")
    private let detailDivider = NSBox()
    private let detailTextView = AutoHeightTextView()
    private var detailZeroHeight: NSLayoutConstraint?
    private var isExpanded = false

    init(item: ToolActivityItem) {
        self.item = item
        super.init(frame: .zero)
        translatesAutoresizingMaskIntoConstraints = false
        wantsLayer = true
        layer?.cornerRadius = 8
        layer?.borderWidth = 0.75
        layer?.masksToBounds = true

        let headerRow = NSView()
        headerRow.translatesAutoresizingMaskIntoConstraints = false

        iconView.translatesAutoresizingMaskIntoConstraints = false
        iconView.symbolConfiguration = NSImage.SymbolConfiguration(pointSize: 11.5, weight: .semibold)

        nameBadge.translatesAutoresizingMaskIntoConstraints = false
        nameBadge.font = NSFont.monospacedSystemFont(ofSize: 11, weight: .semibold)
        nameBadge.textColor = .labelColor
        nameBadge.setContentHuggingPriority(.required, for: .horizontal)
        nameBadge.setContentCompressionResistancePriority(.required, for: .horizontal)

        summaryLabel.translatesAutoresizingMaskIntoConstraints = false
        summaryLabel.font = NSFont.monospacedSystemFont(ofSize: 11, weight: .regular)
        summaryLabel.textColor = .secondaryLabelColor
        summaryLabel.lineBreakMode = .byTruncatingTail
        summaryLabel.maximumNumberOfLines = 1
        summaryLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

        spinner.translatesAutoresizingMaskIntoConstraints = false
        spinner.style = .spinning
        spinner.controlSize = .small
        spinner.isDisplayedWhenStopped = false

        statusIcon.translatesAutoresizingMaskIntoConstraints = false
        statusIcon.symbolConfiguration = NSImage.SymbolConfiguration(pointSize: 12, weight: .medium)

        chevronLabel.translatesAutoresizingMaskIntoConstraints = false
        chevronLabel.font = NSFont.systemFont(ofSize: 11, weight: .medium)
        chevronLabel.textColor = .tertiaryLabelColor

        headerBtn.translatesAutoresizingMaskIntoConstraints = false
        headerBtn.isBordered = false
        headerBtn.title = ""
        headerBtn.target = self
        headerBtn.action = #selector(toggleExpanded)

        headerRow.addSubview(iconView)
        headerRow.addSubview(nameBadge)
        headerRow.addSubview(summaryLabel)
        headerRow.addSubview(spinner)
        headerRow.addSubview(statusIcon)
        headerRow.addSubview(chevronLabel)
        headerRow.addSubview(headerBtn)

        detailDivider.translatesAutoresizingMaskIntoConstraints = false
        detailDivider.boxType = .separator
        detailDivider.isHidden = true

        detailTextView.translatesAutoresizingMaskIntoConstraints = false
        detailTextView.isEditable = false
        detailTextView.isSelectable = true
        detailTextView.drawsBackground = false
        detailTextView.textContainerInset = NSSize(width: 10, height: 7)
        detailTextView.textContainer?.lineFragmentPadding = 0
        detailTextView.textContainer?.widthTracksTextView = true
        detailTextView.isHidden = true

        addSubview(headerRow)
        addSubview(detailDivider)
        addSubview(detailTextView)

        let zeroH = detailTextView.heightAnchor.constraint(equalToConstant: 0)
        zeroH.isActive = true
        detailZeroHeight = zeroH

        NSLayoutConstraint.activate([
            headerRow.topAnchor.constraint(equalTo: topAnchor),
            headerRow.leadingAnchor.constraint(equalTo: leadingAnchor),
            headerRow.trailingAnchor.constraint(equalTo: trailingAnchor),
            headerRow.heightAnchor.constraint(equalToConstant: 28),

            iconView.leadingAnchor.constraint(equalTo: headerRow.leadingAnchor, constant: 10),
            iconView.centerYAnchor.constraint(equalTo: headerRow.centerYAnchor),
            iconView.widthAnchor.constraint(equalToConstant: 14),
            iconView.heightAnchor.constraint(equalToConstant: 14),

            nameBadge.leadingAnchor.constraint(equalTo: iconView.trailingAnchor, constant: 6),
            nameBadge.centerYAnchor.constraint(equalTo: headerRow.centerYAnchor),

            summaryLabel.leadingAnchor.constraint(equalTo: nameBadge.trailingAnchor, constant: 8),
            summaryLabel.centerYAnchor.constraint(equalTo: headerRow.centerYAnchor),
            summaryLabel.trailingAnchor.constraint(lessThanOrEqualTo: statusIcon.leadingAnchor, constant: -8),

            spinner.trailingAnchor.constraint(equalTo: chevronLabel.leadingAnchor, constant: -6),
            spinner.centerYAnchor.constraint(equalTo: headerRow.centerYAnchor),
            spinner.widthAnchor.constraint(equalToConstant: 13),
            spinner.heightAnchor.constraint(equalToConstant: 13),

            statusIcon.trailingAnchor.constraint(equalTo: chevronLabel.leadingAnchor, constant: -6),
            statusIcon.centerYAnchor.constraint(equalTo: headerRow.centerYAnchor),
            statusIcon.widthAnchor.constraint(equalToConstant: 14),
            statusIcon.heightAnchor.constraint(equalToConstant: 14),

            chevronLabel.trailingAnchor.constraint(equalTo: headerRow.trailingAnchor, constant: -10),
            chevronLabel.centerYAnchor.constraint(equalTo: headerRow.centerYAnchor),

            headerBtn.topAnchor.constraint(equalTo: headerRow.topAnchor),
            headerBtn.bottomAnchor.constraint(equalTo: headerRow.bottomAnchor),
            headerBtn.leadingAnchor.constraint(equalTo: headerRow.leadingAnchor),
            headerBtn.trailingAnchor.constraint(equalTo: headerRow.trailingAnchor),

            detailDivider.topAnchor.constraint(equalTo: headerRow.bottomAnchor),
            detailDivider.leadingAnchor.constraint(equalTo: leadingAnchor),
            detailDivider.trailingAnchor.constraint(equalTo: trailingAnchor),

            detailTextView.topAnchor.constraint(equalTo: detailDivider.bottomAnchor),
            detailTextView.leadingAnchor.constraint(equalTo: leadingAnchor),
            detailTextView.trailingAnchor.constraint(equalTo: trailingAnchor),
            detailTextView.bottomAnchor.constraint(equalTo: bottomAnchor)
        ])

        applyItem(item)
        updateColors()
    }

    required init?(coder: NSCoder) { fatalError() }

    func update(item: ToolActivityItem) {
        self.item = item
        applyItem(item)
    }

    private func applyItem(_ item: ToolActivityItem) {
        iconView.image = NSImage(systemSymbolName: Self.symbolName(for: item.name), accessibilityDescription: item.name)
        iconView.contentTintColor = item.status == .failed ? .systemRed : .controlAccentColor
        nameBadge.stringValue = item.name
        summaryLabel.stringValue = item.summary

        switch item.status {
        case .running:
            spinner.isHidden = false
            spinner.startAnimation(nil)
            statusIcon.isHidden = true
        case .completed:
            spinner.stopAnimation(nil)
            spinner.isHidden = true
            statusIcon.isHidden = false
            statusIcon.image = NSImage(systemSymbolName: "checkmark.circle.fill", accessibilityDescription: "Completed")
            statusIcon.contentTintColor = .systemGreen
        case .failed:
            spinner.stopAnimation(nil)
            spinner.isHidden = true
            statusIcon.isHidden = false
            statusIcon.image = NSImage(systemSymbolName: "xmark.circle.fill", accessibilityDescription: "Failed")
            statusIcon.contentTintColor = .systemRed
        }

        let detailStr = buildDetailText(item)
        let attrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedSystemFont(ofSize: 11, weight: .regular),
            .foregroundColor: NSColor.secondaryLabelColor
        ]
        detailTextView.textStorage?.setAttributedString(NSAttributedString(string: detailStr, attributes: attrs))
        if isExpanded {
            detailTextView.recomputeHeightIfNeeded()
        }
        updateColors()
    }

    private func buildDetailText(_ item: ToolActivityItem) -> String {
        var parts: [String] = []
        let inTrim = item.inputDetail.trimmingCharacters(in: .whitespacesAndNewlines)
        if !inTrim.isEmpty {
            parts.append("Input:\n" + String(inTrim.prefix(1600)))
        }
        let outTrim = item.output.trimmingCharacters(in: .whitespacesAndNewlines)
        if !outTrim.isEmpty {
            let truncated = outTrim.count > 2400
                ? String(outTrim.prefix(2200)) + "\n… (\(outTrim.count - 2200) more chars)"
                : outTrim
            parts.append("Output:\n" + truncated)
        } else if item.status == .running {
            parts.append("Running...")
        }
        return parts.isEmpty ? "(No output)" : parts.joined(separator: "\n\n")
    }

    private static func symbolName(for toolName: String) -> String {
        switch toolName.lowercased() {
        case "bash", "shell", "exec_command", "terminal", "process_manage": return "terminal"
        case "read", "read_file", "view_image":                             return "doc.text"
        case "edit", "write", "write_file", "patch", "file edit", "apply_patch": return "pencil"
        case "glob", "grep", "search_files", "tool_search", "web_search":   return "magnifyingglass"
        default:                                                            return "wrench.and.screwdriver"
        }
    }

    @objc private func toggleExpanded() {
        isExpanded.toggle()
        chevronLabel.stringValue = isExpanded ? "▾" : "▸"
        detailDivider.isHidden = !isExpanded
        detailTextView.isHidden = !isExpanded
        detailZeroHeight?.isActive = !isExpanded
        if isExpanded {
            detailTextView.recomputeHeightIfNeeded()
        }
        needsLayout = true
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        updateColors()
    }

    override func viewDidChangeEffectiveAppearance() {
        super.viewDidChangeEffectiveAppearance()
        updateColors()
    }

    private func updateColors() {
        effectiveAppearance.performAsCurrentDrawingAppearance {
            if item.status == .failed {
                layer?.backgroundColor = NSColor.systemRed.withAlphaComponent(0.05).cgColor
                layer?.borderColor = NSColor.systemRed.withAlphaComponent(0.28).cgColor
            } else {
                layer?.backgroundColor = NSColor.labelColor.withAlphaComponent(0.028).cgColor
                layer?.borderColor = NSColor.labelColor.withAlphaComponent(0.11).cgColor
            }
        }
    }
}

// Message view supporting BOTH zero-overhead incremental streaming AND rich finalized Markdown
final class MessageRowView: NSView {
    let messageId: UUID
    let role: ChatMessage.Role

    var onCopy: ((String) -> Void)?
    var onRegenerate: (() -> Void)?

    // User bubble container
    private let userBubble = NSView()
    private let userTextView = AutoHeightTextView()

    // Assistant stack
    private let assistantStack = NSStackView()

    // Collapsible Thinking block
    private let thinkingBox = NSView()
    private let thinkingHeaderBtn = NSButton()
    private let thinkingTextView = AutoHeightTextView()
    private var thinkingExpanded = false
    private var thinkingTextHeightConstraint: NSLayoutConstraint?
    private var lastThinkTokens: Int = 0
    private var lastThinkSec: Double = 0.0

    // Agent Tool Activity cards (Claude Code / Codex)
    private let toolsStack = NSStackView()
    private var toolCardViews: [String: ToolActivityCardView] = [:]
    private var harnessBadgeLabel: NSTextField?
    private var messageHarness: AgentHarness?

    // Streaming body (replaced by rich blocks stack on finalize!)
    private let streamingBodyView = AutoHeightTextView()
    private let renderedBlocksStack = NSStackView()

    // Footer bar (metrics + actions)
    private let footerStack = NSStackView()
    private let metricsLabel = NSTextField(labelWithString: "")
    private let copyBtn = NSButton()
    private let regenBtn = NSButton()

    private var rawContent: String = ""
    private var rawThinking: String = ""
    private var isStreaming: Bool = false

    init(message: ChatMessage, isStreaming: Bool, showRegenerate: Bool) {
        self.messageId = message.id
        self.role = message.role
        self.rawContent = message.content
        self.rawThinking = message.reasoning
        self.messageHarness = message.harness
        self.isStreaming = isStreaming
        super.init(frame: .zero)
        translatesAutoresizingMaskIntoConstraints = false

        if role == .user {
            setupUserView(message: message)
        } else {
            setupAssistantView(message: message, isStreaming: isStreaming, showRegenerate: showRegenerate)
        }
    }

    required init?(coder: NSCoder) { fatalError() }

    private func setupUserView(message: ChatMessage) {
        let userCol = NSStackView()
        userCol.translatesAutoresizingMaskIntoConstraints = false
        userCol.orientation = .vertical
        userCol.alignment = .trailing
        userCol.spacing = 6

        if !message.attachments.isEmpty {
            // Lay out attachments in rows of up to 3 cards, right-aligned above the message bubble
            let rowsStack = NSStackView()
            rowsStack.translatesAutoresizingMaskIntoConstraints = false
            rowsStack.orientation = .vertical
            rowsStack.alignment = .trailing
            rowsStack.spacing = 6

            var idx = 0
            while idx < message.attachments.count {
                let row = NSStackView()
                row.orientation = .horizontal
                row.alignment = .centerY
                row.spacing = 8
                let end = min(idx + 3, message.attachments.count)
                for j in idx..<end {
                    row.addArrangedSubview(MessageAttachmentCardView(attachment: message.attachments[j]))
                }
                rowsStack.addArrangedSubview(row)
                idx = end
            }
            userCol.addArrangedSubview(rowsStack)
        }

        let trimmed = message.content.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty || message.attachments.isEmpty {
            userBubble.translatesAutoresizingMaskIntoConstraints = false
            userBubble.wantsLayer = true
            userBubble.layer?.cornerRadius = 14
            userBubble.layer?.borderWidth = 0.5
            updateAppearanceColors()

            userTextView.translatesAutoresizingMaskIntoConstraints = false
            userTextView.isEditable = false
            userTextView.isSelectable = true
            userTextView.drawsBackground = false
            userTextView.textContainerInset = NSSize(width: 14, height: 10)
            userTextView.textContainer?.lineFragmentPadding = 0
            userTextView.textContainer?.widthTracksTextView = true
            let attrStr = NSAttributedString(string: message.content, attributes: MarkdownRenderer.streamingAttributes)
            userTextView.textStorage?.setAttributedString(attrStr)

            userBubble.addSubview(userTextView)
            userCol.addArrangedSubview(userBubble)

            let measuredW = ceil(attrStr.boundingRect(
                with: NSSize(width: 560, height: CGFloat.greatestFiniteMagnitude),
                options: [.usesLineFragmentOrigin, .usesFontLeading]
            ).width) + 32.0
            let prefW = userBubble.widthAnchor.constraint(greaterThanOrEqualToConstant: min(560, max(48, measuredW)))
            prefW.priority = .defaultHigh

            NSLayoutConstraint.activate([
                userBubble.widthAnchor.constraint(greaterThanOrEqualToConstant: 48),
                prefW,
                userTextView.topAnchor.constraint(equalTo: userBubble.topAnchor),
                userTextView.bottomAnchor.constraint(equalTo: userBubble.bottomAnchor),
                userTextView.leadingAnchor.constraint(equalTo: userBubble.leadingAnchor),
                userTextView.trailingAnchor.constraint(equalTo: userBubble.trailingAnchor)
            ])
        }

        addSubview(userCol)

        let maxW = userCol.widthAnchor.constraint(lessThanOrEqualTo: widthAnchor, multiplier: 0.80)
        NSLayoutConstraint.activate([
            userCol.topAnchor.constraint(equalTo: topAnchor, constant: 6),
            userCol.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -6),
            userCol.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -24),
            maxW
        ])
        if userBubble.superview != nil {
            userBubble.widthAnchor.constraint(lessThanOrEqualTo: widthAnchor, multiplier: 0.78).isActive = true
        }
    }

    private func setupAssistantView(message: ChatMessage, isStreaming: Bool, showRegenerate: Bool) {
        // Subtle LOM badge icon + column
        let avatar = NSView()
        avatar.translatesAutoresizingMaskIntoConstraints = false
        avatar.wantsLayer = true
        avatar.layer?.cornerRadius = 12
        avatar.layer?.backgroundColor = NSColor.controlAccentColor.withAlphaComponent(0.14).cgColor

        let avatarImg = NSImageView()
        avatarImg.translatesAutoresizingMaskIntoConstraints = false
        let symName = message.harness?.symbolName ?? "bolt.fill"
        avatarImg.image = NSImage(systemSymbolName: symName, accessibilityDescription: message.harness?.displayName ?? "LOM")
        avatarImg.contentTintColor = .controlAccentColor
        avatar.addSubview(avatarImg)

        assistantStack.translatesAutoresizingMaskIntoConstraints = false
        assistantStack.orientation = .vertical
        assistantStack.alignment = .leading
        assistantStack.spacing = 6

        // 0. Subtle harness header pill when powered by Claude Code or Codex
        if let h = message.harness, h != .direct {
            let badge = NSTextField(labelWithString: "\(h.displayName) · LOM Metal")
            badge.translatesAutoresizingMaskIntoConstraints = false
            badge.font = NSFont.systemFont(ofSize: 11, weight: .semibold)
            badge.textColor = .controlAccentColor
            assistantStack.addArrangedSubview(badge)
            self.harnessBadgeLabel = badge
        }

        // 1. Thinking box (hidden unless thinking text exists or streaming thinking)
        setupThinkingBox()
        assistantStack.addArrangedSubview(thinkingBox)
        thinkingBox.widthAnchor.constraint(equalTo: assistantStack.widthAnchor).isActive = true
        thinkingBox.isHidden = message.reasoning.isEmpty

        // 1b. Agent tool activity cards stack (hidden when no tools invoked)
        toolsStack.translatesAutoresizingMaskIntoConstraints = false
        toolsStack.orientation = .vertical
        toolsStack.alignment = .leading
        toolsStack.spacing = 5
        assistantStack.addArrangedSubview(toolsStack)
        toolsStack.widthAnchor.constraint(equalTo: assistantStack.widthAnchor).isActive = true
        toolsStack.isHidden = message.toolActivities.isEmpty
        for act in message.toolActivities {
            let card = ToolActivityCardView(item: act)
            toolsStack.addArrangedSubview(card)
            card.widthAnchor.constraint(equalTo: toolsStack.widthAnchor).isActive = true
            toolCardViews[act.id] = card
        }

        // 2. Streaming text view (zero-overhead O(delta) append!)
        streamingBodyView.translatesAutoresizingMaskIntoConstraints = false
        streamingBodyView.isEditable = false
        streamingBodyView.isSelectable = true
        streamingBodyView.drawsBackground = false
        streamingBodyView.textContainerInset = NSSize(width: 0, height: 2)
        streamingBodyView.textContainer?.lineFragmentPadding = 0
        streamingBodyView.textContainer?.widthTracksTextView = true
        assistantStack.addArrangedSubview(streamingBodyView)
        streamingBodyView.widthAnchor.constraint(equalTo: assistantStack.widthAnchor).isActive = true

        // 3. Finalized rich Markdown blocks stack
        renderedBlocksStack.translatesAutoresizingMaskIntoConstraints = false
        renderedBlocksStack.orientation = .vertical
        renderedBlocksStack.alignment = .leading
        renderedBlocksStack.spacing = 8
        assistantStack.addArrangedSubview(renderedBlocksStack)
        renderedBlocksStack.widthAnchor.constraint(equalTo: assistantStack.widthAnchor).isActive = true

        // 4. Footer (speed telemetry + actions)
        setupFooter(showRegenerate: showRegenerate)
        assistantStack.addArrangedSubview(footerStack)
        footerStack.widthAnchor.constraint(equalTo: assistantStack.widthAnchor).isActive = true

        addSubview(avatar)
        addSubview(assistantStack)

        NSLayoutConstraint.activate([
            avatar.topAnchor.constraint(equalTo: topAnchor, constant: 8),
            avatar.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 24),
            avatar.widthAnchor.constraint(equalToConstant: 24),
            avatar.heightAnchor.constraint(equalToConstant: 24),

            avatarImg.centerXAnchor.constraint(equalTo: avatar.centerXAnchor),
            avatarImg.centerYAnchor.constraint(equalTo: avatar.centerYAnchor),
            avatarImg.widthAnchor.constraint(equalToConstant: 13),
            avatarImg.heightAnchor.constraint(equalToConstant: 13),

            assistantStack.topAnchor.constraint(equalTo: topAnchor, constant: 8),
            assistantStack.leadingAnchor.constraint(equalTo: avatar.trailingAnchor, constant: 12),
            assistantStack.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -28),
            assistantStack.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -10)
        ])

        if isStreaming {
            renderedBlocksStack.isHidden = true
            streamingBodyView.isHidden = false
            footerStack.isHidden = true
            if !message.reasoning.isEmpty {
                thinkingExpanded = true
                thinkingTextView.textStorage?.setAttributedString(
                    NSAttributedString(string: message.reasoning, attributes: MarkdownRenderer.thinkingAttributes)
                )
                updateThinkingHeader(isLive: true, tokens: 0, seconds: 0)
            }
            if !message.content.isEmpty {
                streamingBodyView.textStorage?.setAttributedString(
                    NSAttributedString(string: message.content, attributes: MarkdownRenderer.streamingAttributes)
                )
            }
        } else {
            applyFinalizedMarkdown(content: message.content, reasoning: message.reasoning, metrics: message.metrics)
        }
    }

    private func setupThinkingBox() {
        thinkingBox.translatesAutoresizingMaskIntoConstraints = false
        thinkingBox.wantsLayer = true
        thinkingBox.layer?.cornerRadius = 8
        thinkingBox.layer?.borderWidth = 0.75
        updateAppearanceColors()

        thinkingHeaderBtn.translatesAutoresizingMaskIntoConstraints = false
        thinkingHeaderBtn.isBordered = false
        thinkingHeaderBtn.alignment = .left
        thinkingHeaderBtn.font = NSFont.systemFont(ofSize: 12, weight: .medium)
        thinkingHeaderBtn.contentTintColor = .secondaryLabelColor
        thinkingHeaderBtn.target = self
        thinkingHeaderBtn.action = #selector(toggleThinking)

        thinkingTextView.translatesAutoresizingMaskIntoConstraints = false
        thinkingTextView.isEditable = false
        thinkingTextView.isSelectable = true
        thinkingTextView.drawsBackground = false
        thinkingTextView.textContainerInset = NSSize(width: 10, height: 6)
        thinkingTextView.textContainer?.lineFragmentPadding = 0
        thinkingTextView.textContainer?.widthTracksTextView = true

        thinkingBox.addSubview(thinkingHeaderBtn)
        thinkingBox.addSubview(thinkingTextView)

        let zeroH = thinkingTextView.heightAnchor.constraint(equalToConstant: 0)
        zeroH.isActive = !thinkingExpanded
        thinkingTextHeightConstraint = zeroH

        NSLayoutConstraint.activate([
            thinkingHeaderBtn.topAnchor.constraint(equalTo: thinkingBox.topAnchor, constant: 4),
            thinkingHeaderBtn.leadingAnchor.constraint(equalTo: thinkingBox.leadingAnchor, constant: 10),
            thinkingHeaderBtn.trailingAnchor.constraint(equalTo: thinkingBox.trailingAnchor, constant: -10),
            thinkingHeaderBtn.heightAnchor.constraint(equalToConstant: 22),

            thinkingTextView.topAnchor.constraint(equalTo: thinkingHeaderBtn.bottomAnchor, constant: 2),
            thinkingTextView.leadingAnchor.constraint(equalTo: thinkingBox.leadingAnchor),
            thinkingTextView.trailingAnchor.constraint(equalTo: thinkingBox.trailingAnchor),
            thinkingTextView.bottomAnchor.constraint(equalTo: thinkingBox.bottomAnchor, constant: -4)
        ])
    }

    private func setupFooter(showRegenerate: Bool) {
        footerStack.translatesAutoresizingMaskIntoConstraints = false
        footerStack.orientation = .horizontal
        footerStack.alignment = .centerY
        footerStack.spacing = 10

        metricsLabel.font = NSFont.monospacedDigitSystemFont(ofSize: 11, weight: .regular)
        metricsLabel.textColor = .tertiaryLabelColor
        metricsLabel.lineBreakMode = .byTruncatingTail

        copyBtn.bezelStyle = .inline
        copyBtn.isBordered = false
        copyBtn.font = NSFont.systemFont(ofSize: 11, weight: .medium)
        copyBtn.contentTintColor = .secondaryLabelColor
        copyBtn.title = " Copy"
        copyBtn.image = NSImage(systemSymbolName: "doc.on.doc", accessibilityDescription: "Copy")
        copyBtn.imagePosition = .imageLeading
        copyBtn.target = self
        copyBtn.action = #selector(copyMessageClicked)

        regenBtn.bezelStyle = .inline
        regenBtn.isBordered = false
        regenBtn.font = NSFont.systemFont(ofSize: 11, weight: .medium)
        regenBtn.contentTintColor = .secondaryLabelColor
        regenBtn.title = " Regenerate"
        regenBtn.image = NSImage(systemSymbolName: "arrow.clockwise", accessibilityDescription: "Regenerate")
        regenBtn.imagePosition = .imageLeading
        regenBtn.target = self
        regenBtn.action = #selector(regenClicked)
        regenBtn.isHidden = !showRegenerate

        let spacer = NSView()
        spacer.setContentHuggingPriority(.defaultLow, for: .horizontal)

        footerStack.addArrangedSubview(metricsLabel)
        footerStack.addArrangedSubview(spacer)
        footerStack.addArrangedSubview(copyBtn)
        footerStack.addArrangedSubview(regenBtn)
    }

    // ULTRA-LIGHTWEIGHT O(|delta|) STREAMING APPEND (called at 30Hz max — ZERO full re-parse!)
    @discardableResult
    func appendStreaming(
        thinkingDelta: String,
        contentDelta: String,
        isThinkingNow: Bool,
        thinkingTokens: Int,
        thinkingSec: Double
    ) -> Bool {
        var heightChanged = false
        if !thinkingDelta.isEmpty {
            rawThinking += thinkingDelta
            if thinkingBox.isHidden {
                thinkingBox.isHidden = false
                thinkingExpanded = true
                thinkingTextHeightConstraint?.isActive = false
                thinkingTextView.isHidden = false
                heightChanged = true
            }
            thinkingTextView.textStorage?.append(
                NSAttributedString(string: thinkingDelta, attributes: MarkdownRenderer.thinkingAttributes)
            )
            if thinkingExpanded && thinkingTextView.recomputeHeightIfNeeded() {
                heightChanged = true
            }
            updateThinkingHeader(isLive: isThinkingNow, tokens: thinkingTokens, seconds: thinkingSec)
        } else if !thinkingBox.isHidden {
            updateThinkingHeader(isLive: isThinkingNow, tokens: thinkingTokens, seconds: thinkingSec)
        }

        if !contentDelta.isEmpty {
            // Auto-collapse thinking once final answer starts streaming!
            if !thinkingBox.isHidden && thinkingExpanded && rawContent.isEmpty {
                setThinkingExpanded(false)
                heightChanged = true
            }
            rawContent += contentDelta
            streamingBodyView.textStorage?.append(
                NSAttributedString(string: contentDelta, attributes: MarkdownRenderer.streamingAttributes)
            )
            if streamingBodyView.recomputeHeightIfNeeded() {
                heightChanged = true
            }
        }
        return heightChanged
    }

    @discardableResult
    func upsertToolActivity(_ item: ToolActivityItem) -> Bool {
        if let existing = toolCardViews[item.id] {
            existing.update(item: item)
            return false
        }
        toolsStack.isHidden = false
        let card = ToolActivityCardView(item: item)
        toolsStack.addArrangedSubview(card)
        card.widthAnchor.constraint(equalTo: toolsStack.widthAnchor).isActive = true
        toolCardViews[item.id] = card
        return true
    }

    func finalizeStreaming(content: String, reasoning: String, metrics: MessageMetrics?, showRegenerate: Bool) {
        isStreaming = false
        rawContent = content
        rawThinking = reasoning
        regenBtn.isHidden = !showRegenerate
        applyFinalizedMarkdown(content: content, reasoning: reasoning, metrics: metrics)
    }

    func setShowRegenerate(_ show: Bool) {
        regenBtn.isHidden = !show
    }

    private func applyFinalizedMarkdown(content: String, reasoning: String, metrics: MessageMetrics?) {
        let trimmedReason = reasoning.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedReason.isEmpty {
            thinkingBox.isHidden = false
            thinkingTextView.textStorage?.setAttributedString(
                NSAttributedString(string: trimmedReason, attributes: MarkdownRenderer.thinkingAttributes)
            )
            setThinkingExpanded(false)
            updateThinkingHeader(isLive: false, tokens: metrics?.thinkingTokens ?? 0, seconds: metrics?.thinkingSec ?? 0)
        } else {
            thinkingBox.isHidden = true
        }

        streamingBodyView.isHidden = true
        renderedBlocksStack.isHidden = false
        for v in renderedBlocksStack.arrangedSubviews {
            renderedBlocksStack.removeArrangedSubview(v)
            v.removeFromSuperview()
        }

        let trimmedContent = content.trimmingCharacters(in: .whitespacesAndNewlines)
        let blocks = MarkdownRenderer.parseBlocks(trimmedContent.isEmpty ? "(No output)" : trimmedContent)
        for block in blocks {
            switch block.kind {
            case .prose(let attr):
                let tv = AutoHeightTextView()
                tv.translatesAutoresizingMaskIntoConstraints = false
                tv.isEditable = false
                tv.isSelectable = true
                tv.drawsBackground = false
                tv.textContainerInset = NSSize(width: 0, height: 1)
                tv.textContainer?.lineFragmentPadding = 0
                tv.textContainer?.widthTracksTextView = true
                tv.textStorage?.setAttributedString(attr)
                renderedBlocksStack.addArrangedSubview(tv)
                tv.widthAnchor.constraint(equalTo: renderedBlocksStack.widthAnchor).isActive = true
            case .code(let lang, let code, let attr):
                let card = CodeBlockView(language: lang, code: code, attributed: attr)
                renderedBlocksStack.addArrangedSubview(card)
                card.widthAnchor.constraint(equalTo: renderedBlocksStack.widthAnchor).isActive = true
            }
        }

        if let m = metrics {
            var parts: [String] = []
            if m.wallTps > 0 {
                parts.append(String(format: "%.1f tok/s", m.wallTps))
                parts.append(String(format: "%.0f GB/s", m.effBwGbs))
            }
            if m.ttftMs > 0 {
                parts.append(String(format: "TTFT %.0fms", m.ttftMs))
            }
            parts.append("\(m.generatedTokens) tok")
            if m.cacheHitTokens > 0 {
                parts.append("KV Hit \(m.cacheHitTokens)")
            }
            metricsLabel.stringValue = parts.joined(separator: "  ·  ")
        } else {
            metricsLabel.stringValue = ""
        }
        footerStack.isHidden = false
    }

    private func updateThinkingHeader(isLive: Bool, tokens: Int, seconds: Double) {
        if tokens > 0 { lastThinkTokens = tokens }
        if seconds > 0 { lastThinkSec = seconds }
        let chevron = thinkingExpanded ? "▾" : "▸"
        if isLive {
            if lastThinkSec > 0.05 {
                thinkingHeaderBtn.title = String(format: "%@ Thinking... (%.1fs · %d tok)", chevron, lastThinkSec, lastThinkTokens)
            } else {
                thinkingHeaderBtn.title = "\(chevron) Thinking..."
            }
        } else {
            if lastThinkSec > 0.05 && lastThinkTokens > 0 {
                thinkingHeaderBtn.title = String(format: "%@ Thought for %.1fs (%d tokens)", chevron, lastThinkSec, lastThinkTokens)
            } else {
                thinkingHeaderBtn.title = "\(chevron) Reasoning"
            }
        }
    }

    private func setThinkingExpanded(_ expanded: Bool) {
        thinkingExpanded = expanded
        thinkingTextHeightConstraint?.isActive = !expanded
        thinkingTextView.isHidden = !expanded
        if expanded { thinkingTextView.recomputeHeightIfNeeded() }
    }

    @objc private func toggleThinking() {
        setThinkingExpanded(!thinkingExpanded)
        updateThinkingHeader(isLive: isStreaming, tokens: lastThinkTokens, seconds: lastThinkSec)
        needsLayout = true
    }

    @objc private func copyMessageClicked() {
        onCopy?(rawContent)
        copyBtn.title = " Copied"
        copyBtn.image = NSImage(systemSymbolName: "checkmark", accessibilityDescription: "Copied")
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) { [weak self] in
            self?.copyBtn.title = " Copy"
            self?.copyBtn.image = NSImage(systemSymbolName: "doc.on.doc", accessibilityDescription: "Copy")
        }
    }

    @objc private func regenClicked() {
        onRegenerate?()
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        updateAppearanceColors()
    }

    override func viewDidChangeEffectiveAppearance() {
        super.viewDidChangeEffectiveAppearance()
        updateAppearanceColors()
    }

    private func updateAppearanceColors() {
        effectiveAppearance.performAsCurrentDrawingAppearance {
            if role == .user {
                userBubble.layer?.backgroundColor = NSColor.controlAccentColor.withAlphaComponent(0.13).cgColor
                userBubble.layer?.borderColor = NSColor.controlAccentColor.withAlphaComponent(0.22).cgColor
            } else {
                thinkingBox.layer?.backgroundColor = NSColor.labelColor.withAlphaComponent(0.038).cgColor
                thinkingBox.layer?.borderColor = NSColor.labelColor.withAlphaComponent(0.10).cgColor
            }
        }
    }
}
