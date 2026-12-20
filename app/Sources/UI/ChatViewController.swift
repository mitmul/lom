import AppKit
import UniformTypeIdentifiers

private final class FlippedDocumentView: NSView {
    override var isFlipped: Bool { true }
}

private final class DropTargetRootView: NSView {
    var onDragStateChanged: ((Bool) -> Void)?
    var onFilesDropped: (([URL]) -> Void)?
    var onImageDropped: ((NSImage) -> Void)?

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        registerForDraggedTypes([.fileURL, .png, .tiff])
    }

    required init?(coder: NSCoder) { fatalError() }

    private func supportedURLs(from pb: NSPasteboard) -> [URL] {
        guard let urls = pb.readObjects(forClasses: [NSURL.self], options: [
            .urlReadingFileURLsOnly: true
        ]) as? [URL] else {
            return []
        }
        return urls.filter { AttachmentProcessor.isSupportedFileURL($0) }
    }

    private func canAccept(_ pb: NSPasteboard) -> Bool {
        if !supportedURLs(from: pb).isEmpty { return true }
        if pb.data(forType: .png) != nil || pb.data(forType: .tiff) != nil { return true }
        return false
    }

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        let ok = canAccept(sender.draggingPasteboard)
        onDragStateChanged?(ok)
        return ok ? .copy : []
    }

    override func draggingUpdated(_ sender: NSDraggingInfo) -> NSDragOperation {
        return canAccept(sender.draggingPasteboard) ? .copy : []
    }

    override func draggingExited(_ sender: NSDraggingInfo?) {
        onDragStateChanged?(false)
    }

    override func draggingEnded(_ sender: NSDraggingInfo) {
        onDragStateChanged?(false)
    }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        onDragStateChanged?(false)
        let pb = sender.draggingPasteboard
        let urls = supportedURLs(from: pb)
        if !urls.isEmpty {
            onFilesDropped?(urls)
            return true
        }
        if let img = NSImage(pasteboard: pb) {
            onImageDropped?(img)
            return true
        }
        return false
    }
}

private final class PendingAttachmentChipView: NSView {
    let attachmentId: UUID
    var onRemove: ((UUID) -> Void)?

    init(attachment: ChatAttachment) {
        self.attachmentId = attachment.id
        super.init(frame: .zero)
        translatesAutoresizingMaskIntoConstraints = false
        wantsLayer = true
        layer?.cornerRadius = 10
        layer?.borderWidth = 0.75
        layer?.masksToBounds = false

        let thumb = NSImageView()
        thumb.translatesAutoresizingMaskIntoConstraints = false
        thumb.wantsLayer = true
        thumb.layer?.cornerRadius = 6
        thumb.layer?.masksToBounds = true
        thumb.imageScaling = .scaleProportionallyUpOrDown
        thumb.image = AttachmentProcessor.shared.makeThumbnail(for: attachment, maxDimension: 96)
            ?? NSImage(systemSymbolName: attachment.kind == .pdf ? "doc.richtext.fill" : "photo",
                       accessibilityDescription: attachment.fileName)

        let nameLabel = NSTextField(labelWithString: attachment.fileName)
        nameLabel.translatesAutoresizingMaskIntoConstraints = false
        nameLabel.font = NSFont.systemFont(ofSize: 11.5, weight: .medium)
        nameLabel.textColor = .labelColor
        nameLabel.lineBreakMode = .byTruncatingMiddle
        nameLabel.maximumNumberOfLines = 1

        let subStr: String
        if attachment.kind == .pdf {
            subStr = attachment.pageCount == 1 ? "PDF · 1p" : "PDF · \(attachment.pageCount)p"
        } else {
            subStr = "\(attachment.pixelWidth)×\(attachment.pixelHeight)"
        }
        let subLabel = NSTextField(labelWithString: subStr)
        subLabel.translatesAutoresizingMaskIntoConstraints = false
        subLabel.font = NSFont.monospacedDigitSystemFont(ofSize: 10, weight: .regular)
        subLabel.textColor = .secondaryLabelColor
        subLabel.lineBreakMode = .byTruncatingTail

        let removeBtn = NSButton()
        removeBtn.translatesAutoresizingMaskIntoConstraints = false
        removeBtn.isBordered = false
        removeBtn.image = NSImage(systemSymbolName: "xmark.circle.fill", accessibilityDescription: "Remove")
        removeBtn.contentTintColor = .secondaryLabelColor
        removeBtn.symbolConfiguration = NSImage.SymbolConfiguration(pointSize: 13, weight: .medium)
        removeBtn.target = self
        removeBtn.action = #selector(removeClicked)
        removeBtn.toolTip = "Remove attachment"

        addSubview(thumb)
        addSubview(nameLabel)
        addSubview(subLabel)
        addSubview(removeBtn)

        NSLayoutConstraint.activate([
            heightAnchor.constraint(equalToConstant: 48),
            widthAnchor.constraint(greaterThanOrEqualToConstant: 146),
            widthAnchor.constraint(lessThanOrEqualToConstant: 210),

            thumb.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 6),
            thumb.centerYAnchor.constraint(equalTo: centerYAnchor),
            thumb.widthAnchor.constraint(equalToConstant: 36),
            thumb.heightAnchor.constraint(equalToConstant: 36),

            nameLabel.topAnchor.constraint(equalTo: topAnchor, constant: 8),
            nameLabel.leadingAnchor.constraint(equalTo: thumb.trailingAnchor, constant: 8),
            nameLabel.trailingAnchor.constraint(equalTo: removeBtn.leadingAnchor, constant: -4),

            subLabel.topAnchor.constraint(equalTo: nameLabel.bottomAnchor, constant: 2),
            subLabel.leadingAnchor.constraint(equalTo: thumb.trailingAnchor, constant: 8),
            subLabel.trailingAnchor.constraint(equalTo: removeBtn.leadingAnchor, constant: -4),

            removeBtn.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -6),
            removeBtn.centerYAnchor.constraint(equalTo: centerYAnchor),
            removeBtn.widthAnchor.constraint(equalToConstant: 18),
            removeBtn.heightAnchor.constraint(equalToConstant: 18)
        ])

        updateColors()
    }

    required init?(coder: NSCoder) { fatalError() }

    @objc private func removeClicked() {
        onRemove?(attachmentId)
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
            layer?.backgroundColor = NSColor.labelColor.withAlphaComponent(0.045).cgColor
            layer?.borderColor = NSColor.labelColor.withAlphaComponent(0.13).cgColor
        }
    }
}

final class ComposerTextView: NSTextView {
    var onSubmit: (() -> Void)?
    var onCancelShortcut: (() -> Void)?
    var onTextHeightChange: (() -> Void)?
    var onPasteFiles: (([URL]) -> Void)?
    var onPasteImage: ((NSImage) -> Void)?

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

    override func paste(_ sender: Any?) {
        let pb = NSPasteboard.general
        // 1. Pasted image/PDF files from Finder
        if let urls = pb.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL] {
            let supported = urls.filter { AttachmentProcessor.isSupportedFileURL($0) }
            if !supported.isEmpty {
                onPasteFiles?(supported)
                return
            }
        }
        // 2. Pasted raw screenshot / copied image (only when clipboard is not plain text)
        if pb.string(forType: .string) == nil,
           (pb.data(forType: .png) != nil || pb.data(forType: .tiff) != nil),
           let img = NSImage(pasteboard: pb) {
            onPasteImage?(img)
            return
        }
        super.paste(sender)
        onTextHeightChange?()
    }

    // Forward drag-and-drop of images/PDFs so NSTextView never inserts raw file paths as text
    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        let pb = sender.draggingPasteboard
        if let urls = pb.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL],
           urls.contains(where: { AttachmentProcessor.isSupportedFileURL($0) }) {
            return .copy
        }
        if pb.data(forType: .png) != nil || pb.data(forType: .tiff) != nil {
            return .copy
        }
        return super.draggingEntered(sender)
    }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        let pb = sender.draggingPasteboard
        if let urls = pb.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL] {
            let supported = urls.filter { AttachmentProcessor.isSupportedFileURL($0) }
            if !supported.isEmpty {
                onPasteFiles?(supported)
                return true
            }
        }
        if pb.string(forType: .string) == nil,
           (pb.data(forType: .png) != nil || pb.data(forType: .tiff) != nil),
           let img = NSImage(pasteboard: pb) {
            onPasteImage?(img)
            return true
        }
        return super.performDragOperation(sender)
    }
}

final class ChatViewController: NSViewController {
    var onSendMessage: ((String, [ChatAttachment]) -> Void)?
    var onStopGeneration: (() -> Void)?
    var onRegenerateLast: (() -> Void)?
    var currentModelArch: String = "qwen4"

    private let dropRoot = DropTargetRootView()
    private let scrollView = NSScrollView()
    private let docView = FlippedDocumentView()
    private let messagesStack = NSStackView()

    // Empty state view
    private let welcomeContainer = NSView()
    private let welcomeTitle = NSTextField(labelWithString: "LOM")
    private let welcomeSubtitle = NSTextField(labelWithString: "LLMs Optimized for Metal · Zero-Overhead Native Apple Silicon Engine")
    private let welcomeHwBadge = NSTextField(labelWithString: "Apple Silicon Unified Memory")
    private let chipsStack = NSStackView()

    // Loading progress banner (non-blocking at top of chat)
    private let loadingBanner = NSView()
    private let loadingBar = NSProgressIndicator()
    private let loadingLabel = NSTextField(labelWithString: "Initializing LOM Metal engine...")
    private var loadingBannerHeight: NSLayoutConstraint?

    // Drag-and-drop translucent overlay
    private let dropOverlay = NSView()
    private let dropOverlayCard = NSView()

    // Floating composer + pending attachment strip
    private let composerContainer = NSView()
    private let attachStripScroll = NSScrollView()
    private let attachStripStack = NSStackView()
    private let attachDivider = NSBox()
    private var attachStripHeightConstraint: NSLayoutConstraint?

    private let attachBtn = NSButton()
    private let composerScroll = NSScrollView()
    private let composerTextView = ComposerTextView()
    private let placeholderLabel = NSTextField(labelWithString: "Message LOM, or drop / paste images & PDFs...")
    private let actionBtn = NSButton()
    private let hintLabel = NSTextField(labelWithString: "")
    private var composerTextHeightConstraint: NSLayoutConstraint?

    private var pendingAttachments: [ChatAttachment] = []
    private var messageViews: [MessageRowView] = []
    private weak var activeStreamingRow: MessageRowView?
    private var isGenerating: Bool = false
    private var isEngineReady: Bool = false
    private var isUserPinnedToBottom: Bool = true

    override func loadView() {
        dropRoot.wantsLayer = true
        self.view = dropRoot
    }

    override func viewDidLoad() {
        super.viewDidLoad()
        setupLoadingBanner()
        setupTranscriptScroll()
        setupWelcomeView()
        setupComposer()
        setupDropOverlay()
        wireDragAndDrop()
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
        icon.image = NSImage(systemSymbolName: "bolt.fill", accessibilityDescription: "LOM")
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
            ("画像やPDFを添付して解析する", "__ATTACH__")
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
        if prompt == "__ATTACH__" {
            b.image = NSImage(systemSymbolName: "paperclip", accessibilityDescription: "Attach")
            b.imagePosition = .imageLeading
            b.toolTip = "画像またはPDFファイルを選択して添付"
            b.identifier = NSUserInterfaceItemIdentifier("__ATTACH__")
        } else {
            b.toolTip = prompt
        }
        return b
    }

    @objc private func starterChipClicked(_ sender: NSButton) {
        if sender.identifier?.rawValue == "__ATTACH__" {
            presentAttachmentPicker()
            return
        }
        guard isEngineReady && !isGenerating, let prompt = sender.toolTip else { return }
        onSendMessage?(prompt, [])
    }

    private func setupComposer() {
        composerContainer.translatesAutoresizingMaskIntoConstraints = false
        composerContainer.wantsLayer = true
        composerContainer.layer?.cornerRadius = 16
        composerContainer.layer?.borderWidth = 1.0

        // Pending attachment horizontal strip (collapsed to 0pt when empty)
        attachStripScroll.translatesAutoresizingMaskIntoConstraints = false
        attachStripScroll.hasHorizontalScroller = true
        attachStripScroll.hasVerticalScroller = false
        attachStripScroll.autohidesScrollers = true
        attachStripScroll.drawsBackground = false
        attachStripScroll.borderType = .noBorder
        attachStripScroll.isHidden = true

        attachStripStack.translatesAutoresizingMaskIntoConstraints = false
        attachStripStack.orientation = .horizontal
        attachStripStack.alignment = .centerY
        attachStripStack.spacing = 8
        attachStripStack.edgeInsets = NSEdgeInsets(top: 6, left: 10, bottom: 6, right: 10)
        attachStripScroll.documentView = attachStripStack

        attachDivider.translatesAutoresizingMaskIntoConstraints = false
        attachDivider.boxType = .separator
        attachDivider.isHidden = true

        // Paperclip / Plus attach button
        attachBtn.translatesAutoresizingMaskIntoConstraints = false
        attachBtn.isBordered = false
        attachBtn.image = NSImage(systemSymbolName: "plus.circle", accessibilityDescription: "Attach Image or PDF")
        attachBtn.contentTintColor = .secondaryLabelColor
        attachBtn.symbolConfiguration = NSImage.SymbolConfiguration(pointSize: 21, weight: .regular)
        attachBtn.target = self
        attachBtn.action = #selector(attachButtonClicked)
        attachBtn.toolTip = "Attach Image or PDF (⌘O) — or Drag & Drop / Paste (⌘V)"

        composerTextView.isRichText = false
        composerTextView.allowsUndo = true
        composerTextView.font = NSFont.systemFont(ofSize: 14, weight: .regular)
        composerTextView.textColor = .labelColor
        composerTextView.insertionPointColor = .controlAccentColor
        composerTextView.drawsBackground = false
        composerTextView.textContainerInset = NSSize(width: 4, height: 8)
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
        composerTextView.onPasteFiles = { [weak self] urls in
            self?.importFileURLs(urls)
        }
        composerTextView.onPasteImage = { [weak self] img in
            self?.importPastedImage(img)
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

        composerContainer.addSubview(attachStripScroll)
        composerContainer.addSubview(attachDivider)
        composerContainer.addSubview(attachBtn)
        composerContainer.addSubview(composerScroll)
        composerContainer.addSubview(placeholderLabel)
        composerContainer.addSubview(actionBtn)

        view.addSubview(composerContainer)
        view.addSubview(hintLabel)

        let stripH = attachStripScroll.heightAnchor.constraint(equalToConstant: 0)
        attachStripHeightConstraint = stripH
        let textH = composerScroll.heightAnchor.constraint(equalToConstant: 38)
        composerTextHeightConstraint = textH

        NSLayoutConstraint.activate([
            scrollView.bottomAnchor.constraint(equalTo: composerContainer.topAnchor, constant: -10),

            composerContainer.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 24),
            composerContainer.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -24),
            composerContainer.bottomAnchor.constraint(equalTo: hintLabel.topAnchor, constant: -5),

            attachStripScroll.topAnchor.constraint(equalTo: composerContainer.topAnchor),
            attachStripScroll.leadingAnchor.constraint(equalTo: composerContainer.leadingAnchor),
            attachStripScroll.trailingAnchor.constraint(equalTo: composerContainer.trailingAnchor),
            stripH,

            attachStripStack.topAnchor.constraint(equalTo: attachStripScroll.contentView.topAnchor),
            attachStripStack.leadingAnchor.constraint(equalTo: attachStripScroll.contentView.leadingAnchor),
            attachStripStack.bottomAnchor.constraint(equalTo: attachStripScroll.contentView.bottomAnchor),

            attachDivider.topAnchor.constraint(equalTo: attachStripScroll.bottomAnchor),
            attachDivider.leadingAnchor.constraint(equalTo: composerContainer.leadingAnchor, constant: 10),
            attachDivider.trailingAnchor.constraint(equalTo: composerContainer.trailingAnchor, constant: -10),

            attachBtn.leadingAnchor.constraint(equalTo: composerContainer.leadingAnchor, constant: 10),
            attachBtn.bottomAnchor.constraint(equalTo: composerContainer.bottomAnchor, constant: -8),
            attachBtn.widthAnchor.constraint(equalToConstant: 30),
            attachBtn.heightAnchor.constraint(equalToConstant: 30),

            composerScroll.topAnchor.constraint(equalTo: attachDivider.bottomAnchor, constant: 4),
            composerScroll.bottomAnchor.constraint(equalTo: composerContainer.bottomAnchor, constant: -4),
            composerScroll.leadingAnchor.constraint(equalTo: attachBtn.trailingAnchor, constant: 4),
            composerScroll.trailingAnchor.constraint(equalTo: actionBtn.leadingAnchor, constant: -8),
            textH,

            placeholderLabel.leadingAnchor.constraint(equalTo: composerScroll.leadingAnchor, constant: 8),
            placeholderLabel.topAnchor.constraint(equalTo: composerScroll.topAnchor, constant: 8),
            placeholderLabel.trailingAnchor.constraint(lessThanOrEqualTo: actionBtn.leadingAnchor, constant: -8),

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

    private func setupDropOverlay() {
        dropOverlay.translatesAutoresizingMaskIntoConstraints = false
        dropOverlay.wantsLayer = true
        dropOverlay.isHidden = true

        dropOverlayCard.translatesAutoresizingMaskIntoConstraints = false
        dropOverlayCard.wantsLayer = true
        dropOverlayCard.layer?.cornerRadius = 18
        dropOverlayCard.layer?.borderWidth = 2.0

        let icon = NSImageView()
        icon.translatesAutoresizingMaskIntoConstraints = false
        icon.image = NSImage(systemSymbolName: "photo.on.rectangle.angled", accessibilityDescription: "Drop files")
        icon.contentTintColor = .controlAccentColor
        icon.symbolConfiguration = NSImage.SymbolConfiguration(pointSize: 34, weight: .medium)

        let title = NSTextField(labelWithString: "Drop images or PDFs to attach")
        title.translatesAutoresizingMaskIntoConstraints = false
        title.font = NSFont.systemFont(ofSize: 16, weight: .semibold)
        title.textColor = .labelColor
        title.alignment = .center

        let sub = NSTextField(labelWithString: "PNG, JPEG, WebP, HEIC, TIFF, PDF — Processed locally on Apple Silicon Metal GPU")
        sub.translatesAutoresizingMaskIntoConstraints = false
        sub.font = NSFont.systemFont(ofSize: 12, weight: .regular)
        sub.textColor = .secondaryLabelColor
        sub.alignment = .center

        dropOverlayCard.addSubview(icon)
        dropOverlayCard.addSubview(title)
        dropOverlayCard.addSubview(sub)
        dropOverlay.addSubview(dropOverlayCard)
        view.addSubview(dropOverlay)

        NSLayoutConstraint.activate([
            dropOverlay.topAnchor.constraint(equalTo: view.topAnchor),
            dropOverlay.bottomAnchor.constraint(equalTo: view.bottomAnchor),
            dropOverlay.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            dropOverlay.trailingAnchor.constraint(equalTo: view.trailingAnchor),

            dropOverlayCard.centerXAnchor.constraint(equalTo: dropOverlay.centerXAnchor),
            dropOverlayCard.centerYAnchor.constraint(equalTo: dropOverlay.centerYAnchor),
            dropOverlayCard.widthAnchor.constraint(equalToConstant: 420),

            icon.topAnchor.constraint(equalTo: dropOverlayCard.topAnchor, constant: 24),
            icon.centerXAnchor.constraint(equalTo: dropOverlayCard.centerXAnchor),

            title.topAnchor.constraint(equalTo: icon.bottomAnchor, constant: 12),
            title.leadingAnchor.constraint(equalTo: dropOverlayCard.leadingAnchor, constant: 20),
            title.trailingAnchor.constraint(equalTo: dropOverlayCard.trailingAnchor, constant: -20),

            sub.topAnchor.constraint(equalTo: title.bottomAnchor, constant: 6),
            sub.leadingAnchor.constraint(equalTo: dropOverlayCard.leadingAnchor, constant: 20),
            sub.trailingAnchor.constraint(equalTo: dropOverlayCard.trailingAnchor, constant: -20),
            sub.bottomAnchor.constraint(equalTo: dropOverlayCard.bottomAnchor, constant: -24)
        ])
    }

    private func wireDragAndDrop() {
        dropRoot.onDragStateChanged = { [weak self] active in
            self?.dropOverlay.isHidden = !active
            self?.updateBannerColors()
        }
        dropRoot.onFilesDropped = { [weak self] urls in
            self?.importFileURLs(urls)
        }
        dropRoot.onImageDropped = { [weak self] img in
            self?.importPastedImage(img)
        }
    }

    // MARK: - Attachment Management

    @objc private func attachButtonClicked() {
        presentAttachmentPicker()
    }

    func presentAttachmentPicker() {
        guard !isGenerating else { return }
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = true
        panel.allowedContentTypes = AttachmentProcessor.supportedContentTypes
        panel.message = "Choose images or PDF files to attach to your message"
        panel.prompt = "Attach"

        let handleURLs: ([URL]) -> Void = { [weak self] urls in
            self?.importFileURLs(urls)
        }
        if let win = view.window {
            panel.beginSheetModal(for: win) { resp in
                if resp == .OK { handleURLs(panel.urls) }
            }
        } else if panel.runModal() == .OK {
            handleURLs(panel.urls)
        }
    }

    func importFileURLs(_ urls: [URL]) {
        var added = false
        for url in urls {
            guard pendingAttachments.count < 8 else { break }
            if let att = AttachmentProcessor.shared.importFile(url: url, arch: currentModelArch) {
                pendingAttachments.append(att)
                added = true
            }
        }
        if added {
            rebuildAttachmentStrip()
            updateSendButtonState()
            focusComposer()
        }
    }

    func importPastedImage(_ image: NSImage) {
        guard pendingAttachments.count < 8 else { return }
        if let att = AttachmentProcessor.shared.importImage(image, arch: currentModelArch) {
            pendingAttachments.append(att)
            rebuildAttachmentStrip()
            updateSendButtonState()
            focusComposer()
        }
    }

    private func removePendingAttachment(_ id: UUID) {
        if let idx = pendingAttachments.firstIndex(where: { $0.id == id }) {
            let removed = pendingAttachments.remove(at: idx)
            AttachmentProcessor.shared.removeStoredFile(for: removed)
            rebuildAttachmentStrip()
            updateSendButtonState()
        }
    }

    private func rebuildAttachmentStrip() {
        for v in attachStripStack.arrangedSubviews {
            attachStripStack.removeArrangedSubview(v)
            v.removeFromSuperview()
        }
        let hasAny = !pendingAttachments.isEmpty
        attachStripScroll.isHidden = !hasAny
        attachDivider.isHidden = !hasAny
        attachStripHeightConstraint?.constant = hasAny ? 60 : 0

        for att in pendingAttachments {
            let chip = PendingAttachmentChipView(attachment: att)
            chip.onRemove = { [weak self] id in
                self?.removePendingAttachment(id)
            }
            attachStripStack.addArrangedSubview(chip)
        }
    }

    private func updateComposerHeight() {
        let text = composerTextView.string
        placeholderLabel.isHidden = !text.isEmpty
        guard let lm = composerTextView.layoutManager, let tc = composerTextView.textContainer else { return }
        lm.ensureLayout(for: tc)
        let usedH = lm.usedRect(for: tc).height
        let targetH = min(148.0, max(38.0, ceil(usedH + 18.0)))
        if abs((composerTextHeightConstraint?.constant ?? 38) - targetH) > 0.5 {
            composerTextHeightConstraint?.constant = targetH
        }
    }

    private func updateSendButtonState() {
        let hasText = !composerTextView.string.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let canSend = (hasText || !pendingAttachments.isEmpty) && isEngineReady
        attachBtn.isEnabled = !isGenerating
        if isGenerating {
            actionBtn.image = NSImage(systemSymbolName: "stop.circle.fill", accessibilityDescription: "Stop")
            actionBtn.contentTintColor = .systemRed
            actionBtn.isEnabled = true
        } else {
            actionBtn.image = NSImage(systemSymbolName: "arrow.up.circle.fill", accessibilityDescription: "Send")
            actionBtn.contentTintColor = canSend ? .controlAccentColor : .tertiaryLabelColor
            actionBtn.isEnabled = canSend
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
        guard !text.isEmpty || !pendingAttachments.isEmpty else { return }
        let attachments = pendingAttachments
        pendingAttachments.removeAll()
        rebuildAttachmentStrip()
        composerTextView.string = ""
        updateComposerHeight()
        updateSendButtonState()
        onSendMessage?(text, attachments)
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

    func setEngineReady(_ ready: Bool, hardwareLine: String, modelSubtitle: String? = nil) {
        isEngineReady = ready
        if !hardwareLine.isEmpty {
            welcomeHwBadge.stringValue = hardwareLine
        }
        if let sub = modelSubtitle, !sub.isEmpty {
            welcomeSubtitle.stringValue = sub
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

    func updateHarnessContext(harness: AgentHarness, workspacePath: String, modelDisplayName: String) {
        let folderName = (workspacePath as NSString).lastPathComponent
        let modelTag = modelDisplayName.isEmpty ? "LOM Metal" : modelDisplayName
        switch harness {
        case .direct:
            placeholderLabel.stringValue = "Message LOM, or drop / paste images & PDFs..."
        case .claudeCode:
            placeholderLabel.stringValue = "Task for Claude Code in \(folderName) (\(modelTag))..."
        case .codex:
            placeholderLabel.stringValue = "Task for Codex in \(folderName) (\(modelTag))..."
        case .hermes:
            placeholderLabel.stringValue = "Task for Hermes Agent in \(folderName) (\(modelTag))..."
        }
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

    func upsertStreamingToolActivity(_ item: ToolActivityItem) {
        guard let row = activeStreamingRow else { return }
        let added = row.upsertToolActivity(item)
        if added && isUserPinnedToBottom {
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
            dropOverlay.layer?.backgroundColor = NSColor.windowBackgroundColor.withAlphaComponent(0.76).cgColor
            dropOverlayCard.layer?.backgroundColor = NSColor.controlBackgroundColor.cgColor
            dropOverlayCard.layer?.borderColor = NSColor.controlAccentColor.withAlphaComponent(0.85).cgColor
        }
    }
}
