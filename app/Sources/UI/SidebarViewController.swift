import AppKit

private final class SessionRowView: NSTableRowView {
    override var interiorBackgroundStyle: NSView.BackgroundStyle { .normal }

    override func drawSelection(in dirtyRect: NSRect) {
        guard selectionHighlightStyle != .none else { return }
        let inset = bounds.insetBy(dx: 8, dy: 2)
        let path = NSBezierPath(roundedRect: inset, xRadius: 8, yRadius: 8)
        NSColor.controlAccentColor.withAlphaComponent(0.15).setFill()
        path.fill()
    }
}

final class SidebarViewController: NSViewController, NSTableViewDataSource, NSTableViewDelegate {
    var onNewChat: (() -> Void)?
    var onSelectSession: ((UUID) -> Void)?
    var onDeleteSession: ((UUID) -> Void)?
    var onRenameSession: ((UUID, String) -> Void)?

    private var sessions: [ChatSession] = []
    private var selectedId: UUID?

    private let effectView = NSVisualEffectView()
    private let newChatBtn = NSButton()
    private let tableView = NSTableView()
    private let scrollView = NSScrollView()
    private let hwLabel = NSTextField(labelWithString: "Apple Silicon · LOM Metal")

    override func loadView() {
        effectView.material = .sidebar
        effectView.blendingMode = .behindWindow
        effectView.state = .followsWindowActiveState
        self.view = effectView
    }

    override func viewDidLoad() {
        super.viewDidLoad()
        setupUI()
    }

    private func setupUI() {
        newChatBtn.translatesAutoresizingMaskIntoConstraints = false
        newChatBtn.bezelStyle = .rounded
        newChatBtn.controlSize = .large
        newChatBtn.title = " New Chat"
        newChatBtn.image = NSImage(systemSymbolName: "square.and.pencil", accessibilityDescription: "New Chat")
        newChatBtn.imagePosition = .imageLeading
        newChatBtn.target = self
        newChatBtn.action = #selector(newChatTapped)

        let col = NSTableColumn(identifier: NSUserInterfaceItemIdentifier("SessionCol"))
        col.resizingMask = .autoresizingMask
        tableView.addTableColumn(col)
        tableView.headerView = nil
        tableView.style = .plain
        tableView.backgroundColor = .clear
        tableView.rowHeight = 52
        tableView.intercellSpacing = NSSize(width: 0, height: 2)
        tableView.dataSource = self
        tableView.delegate = self

        let menu = NSMenu()
        menu.addItem(withTitle: "Rename...", action: #selector(contextRename), keyEquivalent: "")
        menu.addItem(withTitle: "Delete", action: #selector(contextDelete), keyEquivalent: "")
        tableView.menu = menu

        scrollView.translatesAutoresizingMaskIntoConstraints = false
        scrollView.documentView = tableView
        scrollView.hasVerticalScroller = true
        scrollView.drawsBackground = false
        scrollView.borderType = .noBorder

        let sep = NSBox()
        sep.translatesAutoresizingMaskIntoConstraints = false
        sep.boxType = .separator

        hwLabel.translatesAutoresizingMaskIntoConstraints = false
        hwLabel.font = NSFont.monospacedDigitSystemFont(ofSize: 10.5, weight: .medium)
        hwLabel.textColor = .tertiaryLabelColor
        hwLabel.lineBreakMode = .byTruncatingTail

        view.addSubview(newChatBtn)
        view.addSubview(scrollView)
        view.addSubview(sep)
        view.addSubview(hwLabel)

        NSLayoutConstraint.activate([
            newChatBtn.topAnchor.constraint(equalTo: view.safeAreaLayoutGuide.topAnchor, constant: 10),
            newChatBtn.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 12),
            newChatBtn.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -12),

            scrollView.topAnchor.constraint(equalTo: newChatBtn.bottomAnchor, constant: 10),
            scrollView.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            scrollView.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            scrollView.bottomAnchor.constraint(equalTo: sep.topAnchor, constant: -6),

            sep.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 12),
            sep.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -12),
            sep.bottomAnchor.constraint(equalTo: hwLabel.topAnchor, constant: -8),

            hwLabel.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 14),
            hwLabel.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -14),
            hwLabel.bottomAnchor.constraint(equalTo: view.bottomAnchor, constant: -10)
        ])
    }

    func update(sessions: [ChatSession], selectedId: UUID?) {
        self.sessions = sessions
        self.selectedId = selectedId
        tableView.reloadData()
        if let sid = selectedId, let row = sessions.firstIndex(where: { $0.id == sid }) {
            tableView.selectRowIndexes(IndexSet(integer: row), byExtendingSelection: false)
        }
    }

    func updateHardwareCaption(_ text: String) {
        hwLabel.stringValue = text
    }

    @objc private func newChatTapped() {
        onNewChat?()
    }

    @objc private func contextRename() {
        let row = tableView.clickedRow
        guard row >= 0 && row < sessions.count else { return }
        let session = sessions[row]
        let alert = NSAlert()
        alert.messageText = "Rename Conversation"
        alert.addButton(withTitle: "Save")
        alert.addButton(withTitle: "Cancel")
        let input = NSTextField(frame: NSRect(x: 0, y: 0, width: 260, height: 24))
        input.stringValue = session.title
        alert.accessoryView = input
        if alert.runModal() == .alertFirstButtonReturn {
            let trimmed = input.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                onRenameSession?(session.id, trimmed)
            }
        }
    }

    @objc private func contextDelete() {
        let row = tableView.clickedRow
        guard row >= 0 && row < sessions.count else { return }
        onDeleteSession?(sessions[row].id)
    }

    // MARK: - NSTableViewDataSource / Delegate

    func numberOfRows(in tableView: NSTableView) -> Int {
        sessions.count
    }

    func tableView(_ tableView: NSTableView, rowViewForRow row: Int) -> NSTableRowView? {
        SessionRowView()
    }

    func tableView(_ tableView: NSTableView, viewFor tableColumn: NSTableColumn?, row: Int) -> NSView? {
        let id = NSUserInterfaceItemIdentifier("SessionCell")
        let cell: NSTableCellView
        let titleLbl: NSTextField
        let subLbl: NSTextField

        if let reused = tableView.makeView(withIdentifier: id, owner: self) as? NSTableCellView,
           let t = reused.viewWithTag(1) as? NSTextField,
           let s = reused.viewWithTag(2) as? NSTextField {
            cell = reused
            titleLbl = t
            subLbl = s
        } else {
            cell = NSTableCellView()
            cell.identifier = id

            titleLbl = NSTextField(labelWithString: "")
            titleLbl.tag = 1
            titleLbl.translatesAutoresizingMaskIntoConstraints = false
            titleLbl.font = NSFont.systemFont(ofSize: 13, weight: .medium)
            titleLbl.textColor = .labelColor
            titleLbl.lineBreakMode = .byTruncatingTail

            subLbl = NSTextField(labelWithString: "")
            subLbl.tag = 2
            subLbl.translatesAutoresizingMaskIntoConstraints = false
            subLbl.font = NSFont.systemFont(ofSize: 11, weight: .regular)
            subLbl.textColor = .secondaryLabelColor
            subLbl.lineBreakMode = .byTruncatingTail

            cell.addSubview(titleLbl)
            cell.addSubview(subLbl)

            NSLayoutConstraint.activate([
                titleLbl.topAnchor.constraint(equalTo: cell.topAnchor, constant: 8),
                titleLbl.leadingAnchor.constraint(equalTo: cell.leadingAnchor, constant: 16),
                titleLbl.trailingAnchor.constraint(equalTo: cell.trailingAnchor, constant: -14),

                subLbl.topAnchor.constraint(equalTo: titleLbl.bottomAnchor, constant: 2),
                subLbl.leadingAnchor.constraint(equalTo: cell.leadingAnchor, constant: 16),
                subLbl.trailingAnchor.constraint(equalTo: cell.trailingAnchor, constant: -14)
            ])
        }

        let s = sessions[row]
        titleLbl.stringValue = s.title
        let countText = s.messages.isEmpty ? "Empty" : "\(s.messages.count) msgs"
        subLbl.stringValue = "\(countText) · \(s.previewText)"
        return cell
    }

    func tableViewSelectionDidChange(_ notification: Notification) {
        let row = tableView.selectedRow
        guard row >= 0 && row < sessions.count else { return }
        let sid = sessions[row].id
        if sid != selectedId {
            selectedId = sid
            onSelectSession?(sid)
        }
    }
}
