import AppKit

final class AppDelegate: NSObject, NSApplicationDelegate {
    private var mainWindowController: MainWindowController?

    func applicationDidFinishLaunching(_ notification: Notification) {
        setupMainMenu()

        let args = CommandLine.arguments
        let selfTest = args.contains("--self-test-ui")
        var screenshotPath: String? = nil
        if let idx = args.firstIndex(of: "--screenshot"), idx + 1 < args.count {
            screenshotPath = args[idx + 1]
        }
        var overrideEffort: ReasoningEffort? = nil
        if let idx = args.firstIndex(of: "--effort"), idx + 1 < args.count {
            overrideEffort = ReasoningEffort(rawValue: args[idx + 1])
        }
        var overrideModelPath: String? = nil
        if let idx = args.firstIndex(of: "--model"), idx + 1 < args.count {
            overrideModelPath = args[idx + 1]
        }
        var selfTestAttachPath: String? = nil
        if let idx = args.firstIndex(of: "--self-test-attach"), idx + 1 < args.count {
            selfTestAttachPath = args[idx + 1]
        }
        var overrideHarness: AgentHarness? = nil
        if let idx = args.firstIndex(of: "--harness"), idx + 1 < args.count {
            overrideHarness = AgentHarness.parseCLI(args[idx + 1])
        }
        var overrideWorkspace: String? = nil
        if let idx = args.firstIndex(of: "--workspace"), idx + 1 < args.count {
            overrideWorkspace = args[idx + 1]
        }
        var selfTestPrompt: String? = nil
        if let idx = args.firstIndex(of: "--self-test-prompt"), idx + 1 < args.count {
            selfTestPrompt = args[idx + 1]
        }

        let wc = MainWindowController(
            selfTest: selfTest,
            screenshotPath: screenshotPath,
            overrideEffort: overrideEffort,
            overrideModelPath: overrideModelPath,
            selfTestAttachPath: selfTestAttachPath,
            overrideHarness: overrideHarness,
            overrideWorkspace: overrideWorkspace,
            selfTestPrompt: selfTestPrompt
        )
        self.mainWindowController = wc
        wc.showWindow(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }

    func applicationWillTerminate(_ notification: Notification) {
        mainWindowController?.shutdown()
    }

    private func setupMainMenu() {
        let mainMenu = NSMenu()

        // App Menu
        let appItem = NSMenuItem()
        let appMenu = NSMenu(title: "LOM")
        appMenu.addItem(withTitle: "About LOM", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Settings...", action: #selector(openSettings), keyEquivalent: ",")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Hide LOM", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        let hideOthers = appMenu.addItem(withTitle: "Hide Others", action: #selector(NSApplication.hideOtherApplications(_:)), keyEquivalent: "h")
        hideOthers.keyEquivalentModifierMask = [.command, .option]
        appMenu.addItem(withTitle: "Show All", action: #selector(NSApplication.unhideAllApplications(_:)), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Quit LOM", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appItem.submenu = appMenu
        mainMenu.addItem(appItem)

        // File / Conversation Menu
        let fileItem = NSMenuItem()
        let fileMenu = NSMenu(title: "Conversation")
        fileMenu.addItem(withTitle: "New Chat", action: #selector(newChat), keyEquivalent: "n")
        fileMenu.addItem(withTitle: "Attach Image or PDF...", action: #selector(attachFiles), keyEquivalent: "o")
        fileMenu.addItem(withTitle: "Clear Current Chat", action: #selector(clearChat), keyEquivalent: "k")
        fileMenu.addItem(.separator())
        fileMenu.addItem(withTitle: "Stop Generation", action: #selector(stopGen), keyEquivalent: ".")
        fileMenu.addItem(.separator())
        fileMenu.addItem(withTitle: "Run Hardware Benchmark", action: #selector(runBench), keyEquivalent: "b")
        fileMenu.addItem(withTitle: "Hardware Telemetry", action: #selector(showTelemetry), keyEquivalent: "t")
        fileItem.submenu = fileMenu
        mainMenu.addItem(fileItem)

        // Edit Menu (essential for Copy/Paste/Select All/Undo in NSTextView!)
        let editItem = NSMenuItem()
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        editMenu.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "Z")
        editMenu.addItem(.separator())
        editMenu.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editItem.submenu = editMenu
        mainMenu.addItem(editItem)

        // View Menu
        let viewItem = NSMenuItem()
        let viewMenu = NSMenu(title: "View")
        viewMenu.addItem(withTitle: "Toggle Sidebar", action: #selector(toggleSidebar), keyEquivalent: "\\")
        let fullScr = viewMenu.addItem(withTitle: "Enter Full Screen", action: #selector(NSWindow.toggleFullScreen(_:)), keyEquivalent: "f")
        fullScr.keyEquivalentModifierMask = [.command, .control]
        viewItem.submenu = viewMenu
        mainMenu.addItem(viewItem)

        // Window Menu
        let winItem = NSMenuItem()
        let winMenu = NSMenu(title: "Window")
        winMenu.addItem(withTitle: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        winMenu.addItem(withTitle: "Zoom", action: #selector(NSWindow.performZoom(_:)), keyEquivalent: "")
        winItem.submenu = winMenu
        mainMenu.addItem(winItem)

        NSApp.mainMenu = mainMenu
        NSApp.windowsMenu = winMenu
    }

    @objc private func newChat()        { mainWindowController?.createNewChat() }
    @objc private func attachFiles()    { mainWindowController?.openAttachmentPicker() }
    @objc private func clearChat()      { mainWindowController?.clearCurrentConversation() }
    @objc private func stopGen()        { mainWindowController?.stopGeneration() }
    @objc private func openSettings()   { mainWindowController?.toggleSettingsPopover(nil) }
    @objc private func showTelemetry()  { mainWindowController?.toggleTelemetryPopover(nil) }
    @objc private func runBench()       { mainWindowController?.runHardwareBenchmark() }
    @objc private func toggleSidebar()  { mainWindowController?.toggleSidebar(nil) }
}
