import Foundation

// ============================================================================
// LOM — Agent Harness Subprocess Runner (Claude Code & OpenAI Codex)
//
// Runs real local `claude` and `codex` CLIs pointed directly at LOM's
// in-process localhost API server (127.0.0.1:<port>) so ANY local LOM Metal
// model can be freely combined with ANY agent harness with zero cloud calls!
// ============================================================================

enum HarnessCLIResolver {
    static func enrichedPATH() -> String {
        let home = NSHomeDirectory()
        let extra = [
            "/opt/homebrew/bin",
            "/opt/homebrew/sbin",
            "/usr/local/bin",
            "\(home)/.local/bin",
            "\(home)/.npm-global/bin",
            "\(home)/.cargo/bin",
            "/usr/bin",
            "/bin",
            "/usr/sbin",
            "/sbin"
        ]
        let cur = ProcessInfo.processInfo.environment["PATH"] ?? ""
        var seen = Set<String>()
        var out: [String] = []
        for p in extra + cur.split(separator: ":").map(String.init) {
            if !p.isEmpty && !seen.contains(p) {
                seen.insert(p)
                out.append(p)
            }
        }
        return out.joined(separator: ":")
    }

    static func resolve(harness: AgentHarness, customPath: String = "") -> String? {
        let fm = FileManager.default
        let trimmedCustom = customPath.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedCustom.isEmpty {
            let expanded = (trimmedCustom as NSString).expandingTildeInPath
            if fm.isExecutableFile(atPath: expanded) { return expanded }
        }

        let binName: String
        let home = NSHomeDirectory()
        let fixedCandidates: [String]
        switch harness {
        case .direct:
            return nil
        case .claudeCode:
            binName = "claude"
            fixedCandidates = [
                "/opt/homebrew/bin/claude",
                "/usr/local/bin/claude",
                "\(home)/.local/bin/claude",
                "\(home)/.npm-global/bin/claude"
            ]
        case .codex:
            binName = "codex"
            fixedCandidates = [
                "\(home)/.local/bin/codex",
                "/opt/homebrew/bin/codex",
                "/usr/local/bin/codex",
                "\(home)/.npm-global/bin/codex"
            ]
        case .hermes:
            binName = "hermes"
            fixedCandidates = [
                "\(home)/.local/bin/hermes",
                "\(home)/.hermes/hermes-agent/.venv/bin/hermes",
                "/opt/homebrew/bin/hermes",
                "/usr/local/bin/hermes"
            ]
        }

        for path in fixedCandidates where fm.isExecutableFile(atPath: path) {
            return path
        }
        for dir in enrichedPATH().split(separator: ":") {
            let candidate = (String(dir) as NSString).appendingPathComponent(binName)
            if fm.isExecutableFile(atPath: candidate) {
                return candidate
            }
        }
        return nil
    }

    static func isolatedCodexHomePath() -> String {
        let fm = FileManager.default
        let appSup = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        let dir = appSup.appendingPathComponent("LOM/codex_home", isDirectory: true)
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.path
    }

    static func isolatedHermesHomePath() -> String {
        let fm = FileManager.default
        let appSup = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        let dir = appSup.appendingPathComponent("LOM/hermes_home", isDirectory: true)
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.path
    }
}

struct HarnessLaunchRequest {
    let harness: AgentHarness
    let executablePath: String
    let prompt: String
    let attachments: [ChatAttachment]
    let modelId: String
    let workspacePath: String
    let serverBaseURL: String        // http://127.0.0.1:<port>
    let serverOpenAIBaseURL: String  // http://127.0.0.1:<port>/v1
    let reasoningEffort: ReasoningEffort
    let systemPrompt: String
    let claudePermissionMode: ClaudePermissionMode
    let codexSandboxMode: CodexSandboxMode
    let hermesToolsetPreset: HermesToolsetPreset
    let hermesYoloMode: Bool
    let resumeSessionId: String?
}

enum HarnessEvent {
    case sessionStarted(id: String)
    case thinkingDelta(String)
    case textDelta(String)
    case toolStarted(ToolActivityItem)
    case toolUpdated(ToolActivityItem)
    case toolCompleted(id: String, output: String, isError: Bool)
    case statusHint(String)
    case completed(cancelled: Bool, errorMessage: String?)
}

final class AgentHarnessRunner {
    private let lock = NSLock()
    private var process: Process?
    private var isCancelled: Bool = false
    private var activeHarness: AgentHarness = .direct

    var isRunning: Bool {
        lock.lock()
        defer { lock.unlock() }
        return process?.isRunning ?? false
    }

    func start(request: HarnessLaunchRequest, onEvent: @escaping (HarnessEvent) -> Void) {
        cancel()

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: request.executablePath)

        // Ensure valid workspace directory
        let fm = FileManager.default
        var isDir: ObjCBool = false
        let wsPath: String
        if !request.workspacePath.isEmpty && fm.fileExists(atPath: request.workspacePath, isDirectory: &isDir) && isDir.boolValue {
            wsPath = request.workspacePath
        } else {
            wsPath = NSHomeDirectory()
        }
        proc.currentDirectoryURL = URL(fileURLWithPath: wsPath)

        var env = ProcessInfo.processInfo.environment
        env["PATH"] = HarnessCLIResolver.enrichedPATH()
        env["NO_COLOR"] = "1"

        switch request.harness {
        case .direct:
            DispatchQueue.main.async { onEvent(.completed(cancelled: false, errorMessage: "Direct mode does not spawn a harness")) }
            return

        case .claudeCode:
            env.removeValue(forKey: "CLAUDECODE")
            env.removeValue(forKey: "ANTHROPIC_AUTH_TOKEN")
            env.removeValue(forKey: "ANTHROPIC_MODEL")
            env["ANTHROPIC_BASE_URL"] = request.serverBaseURL
            env["ANTHROPIC_API_KEY"] = "lom-local"
            env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"

            var promptText = request.prompt
            if !request.attachments.isEmpty {
                let paths = request.attachments.map { "- \($0.fileName): \($0.storedPath)" }.joined(separator: "\n")
                promptText += "\n\nAttached local files you can inspect:\n\(paths)"
            }

            var args: [String] = [
                "--bare",
                "-p", promptText,
                "--model", request.modelId,
                "--output-format", "stream-json",
                "--verbose",
                "--include-partial-messages",
                "--permission-mode", request.claudePermissionMode.rawValue
            ]
            if let eff = Self.claudeEffort(request.reasoningEffort) {
                args.append(contentsOf: ["--effort", eff])
            }
            let sysTrim = request.systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
            if !sysTrim.isEmpty {
                args.append(contentsOf: ["--append-system-prompt", sysTrim])
            }
            if let sid = request.resumeSessionId, !sid.isEmpty {
                args.append(contentsOf: ["--resume", sid])
            }
            proc.arguments = args

        case .codex:
            env["LOM_API_KEY"] = "lom-local"
            env["CODEX_HOME"] = HarnessCLIResolver.isolatedCodexHomePath()

            var promptText = request.prompt
            let imagePaths = request.attachments.filter { $0.kind == .image }.map(\.storedPath)
            let nonImageAtts = request.attachments.filter { $0.kind != .image }
            if !nonImageAtts.isEmpty {
                let paths = nonImageAtts.map { "- \($0.fileName): \($0.storedPath)" }.joined(separator: "\n")
                promptText += "\n\nAttached local files:\n\(paths)"
            }
            let sysTrim = request.systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
            if !sysTrim.isEmpty && (request.resumeSessionId?.isEmpty ?? true) {
                promptText = "Additional instructions:\n\(sysTrim)\n\nUser request:\n\(promptText)"
            }

            var args: [String] = ["exec"]
            let isResume = !(request.resumeSessionId ?? "").isEmpty
            if isResume {
                args.append("resume")
            }
            args.append(contentsOf: [
                "--json",
                "--ignore-user-config",
                "--skip-git-repo-check"
            ])
            if !isResume {
                args.append("--no-subagents")
                args.append(contentsOf: ["-C", wsPath])
                args.append(contentsOf: ["-s", request.codexSandboxMode.rawValue])
            } else {
                args.append(contentsOf: ["-c", "sandbox_mode=\"\(request.codexSandboxMode.rawValue)\""])
            }
            args.append(contentsOf: [
                "-m", request.modelId,
                "-c", "approval_policy=\"never\"",
                "-c", "model_provider=\"lom\"",
                "-c", "model_providers.lom.name=\"LOM Metal\"",
                "-c", "model_providers.lom.base_url=\"\(request.serverOpenAIBaseURL)\"",
                "-c", "model_providers.lom.wire_api=\"responses\"",
                "-c", "model_providers.lom.env_key=\"LOM_API_KEY\""
            ])
            if let eff = Self.codexEffort(request.reasoningEffort) {
                args.append(contentsOf: ["-c", "model_reasoning_effort=\"\(eff)\""])
            }
            for imgPath in imagePaths where fm.fileExists(atPath: imgPath) {
                args.append(contentsOf: ["-i", imgPath])
            }
            if isResume, let tid = request.resumeSessionId {
                args.append(tid)
            }
            args.append(promptText)
            proc.arguments = args

        case .hermes:
            env["HERMES_HOME"] = HarnessCLIResolver.isolatedHermesHomePath()
            env["OPENAI_API_KEY"] = "lom-local"

            var promptText = request.prompt
            let firstImage = request.attachments.first(where: { $0.kind == .image && fm.fileExists(atPath: $0.storedPath) })
            let extraAtts = request.attachments.filter { $0.id != firstImage?.id }
            if !extraAtts.isEmpty {
                let paths = extraAtts.map { "- \($0.fileName): \($0.storedPath)" }.joined(separator: "\n")
                promptText += "\n\nAttached local files:\n\(paths)"
            }
            let isResume = !(request.resumeSessionId ?? "").isEmpty
            let sysTrim = request.systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
            if !sysTrim.isEmpty && !isResume {
                promptText = "Additional instructions:\n\(sysTrim)\n\nUser request:\n\(promptText)"
            }

            var args: [String] = [
                "chat",
                "-q", promptText,
                "--oneshot",
                "--format", "stream-json"
            ]
            if request.hermesYoloMode {
                args.append("--yolo")
            }
            if let img = firstImage {
                args.append(contentsOf: ["--image", img.storedPath])
            }
            args.append(contentsOf: ["--in", wsPath])

            if isResume, let sid = request.resumeSessionId {
                // Hermes gateway retains the session's creation policy (--base-url/--provider/--toolsets)
                // on --resume and rejects re-specifying creation overrides.
                args.append(contentsOf: ["--resume", sid])
            } else {
                args.append(contentsOf: [
                    "--safe-mode",
                    "--provider", "custom",
                    "--base-url", request.serverOpenAIBaseURL,
                    "--api-key", "lom-local",
                    "--model", request.modelId
                ])
                if let eff = Self.hermesEffort(request.reasoningEffort) {
                    args.append(contentsOf: ["--reasoning", eff])
                }
                if let toolsets = request.hermesToolsetPreset.cliToolsetsArg, !toolsets.isEmpty {
                    args.append(contentsOf: ["--toolsets", toolsets])
                }
            }
            proc.arguments = args
        }

        proc.environment = env
        proc.standardInput = FileHandle.nullDevice

        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardOutput = outPipe
        proc.standardError = errPipe

        lock.lock()
        self.process = proc
        self.isCancelled = false
        self.activeHarness = request.harness
        lock.unlock()

        let parserState = HarnessStreamParser(harness: request.harness, onEvent: onEvent)
        let errLock = NSLock()
        var stderrText = ""

        DispatchQueue.global(qos: .userInitiated).async {
            let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
            if let s = String(data: errData, encoding: .utf8), !s.isEmpty {
                errLock.lock()
                stderrText = s
                errLock.unlock()
            }
        }

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let fh = outPipe.fileHandleForReading
            var lineBuf = Data()
            while true {
                let chunk = fh.availableData
                if chunk.isEmpty { break }
                lineBuf.append(chunk)
                while let nl = lineBuf.firstIndex(of: 0x0A) {
                    let lineData = lineBuf[..<nl]
                    lineBuf.removeSubrange(...nl)
                    if !lineData.isEmpty {
                        parserState.processLine(Data(lineData))
                    }
                }
            }
            if !lineBuf.isEmpty {
                parserState.processLine(lineBuf)
            }

            proc.waitUntilExit()
            let exitCode = proc.terminationStatus

            guard let self = self else { return }
            self.lock.lock()
            let wasCancelled = self.isCancelled
            if self.process === proc { self.process = nil }
            self.lock.unlock()

            errLock.lock()
            let errCopy = stderrText.trimmingCharacters(in: .whitespacesAndNewlines)
            errLock.unlock()

            var finalErr: String? = parserState.lastErrorMessage
            if !wasCancelled && exitCode != 0 && finalErr == nil {
                if !errCopy.isEmpty {
                    finalErr = String(errCopy.suffix(600))
                } else {
                    finalErr = "\(request.harness.displayName) exited with code \(exitCode)"
                }
            }

            DispatchQueue.main.async {
                onEvent(.completed(cancelled: wasCancelled, errorMessage: wasCancelled ? nil : finalErr))
            }
        }

        do {
            try proc.run()
        } catch {
            lock.lock()
            self.process = nil
            lock.unlock()
            DispatchQueue.main.async {
                onEvent(.completed(cancelled: false, errorMessage: "Failed to launch \(request.harness.displayName): \(error.localizedDescription)"))
            }
        }
    }

    func cancel() {
        lock.lock()
        isCancelled = true
        let proc = process
        lock.unlock()

        if let p = proc, p.isRunning {
            p.interrupt()
            DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + 0.5) {
                if p.isRunning {
                    p.terminate()
                }
            }
        }
    }

    private static func claudeEffort(_ effort: ReasoningEffort) -> String? {
        switch effort {
        case .off:    return "low"
        case .low:    return "low"
        case .medium: return "medium"
        case .high:   return "high"
        case .xhigh:  return "xhigh"
        }
    }

    private static func codexEffort(_ effort: ReasoningEffort) -> String? {
        switch effort {
        case .off:    return "low"
        case .low:    return "low"
        case .medium: return "medium"
        case .high:   return "high"
        case .xhigh:  return "xhigh"
        }
    }

    private static func hermesEffort(_ effort: ReasoningEffort) -> String? {
        switch effort {
        case .off:    return "none"
        case .low:    return "low"
        case .medium: return "medium"
        case .high:   return "high"
        case .xhigh:  return "xhigh"
        }
    }
}

// MARK: - Structured JSONL Event Parser for Claude Code & Codex

private final class HarnessStreamParser {
    private let harness: AgentHarness
    private let onEvent: (HarnessEvent) -> Void

    private var hasStreamedAnyText = false
    private var hasStreamedAnyThinking = false
    private var needSeparatorBeforeNextThinking = false
    private var streamedTextSinceLastTool = false
    private var needSeparatorBeforeNextText = false
    private var seenToolIds = Set<String>()
    private var completedCodexItemIds = Set<String>()
    private(set) var lastErrorMessage: String? = nil

    init(harness: AgentHarness, onEvent: @escaping (HarnessEvent) -> Void) {
        self.harness = harness
        self.onEvent = onEvent
    }

    private func emit(_ event: HarnessEvent) {
        DispatchQueue.main.async { [onEvent] in
            onEvent(event)
        }
    }

    func processLine(_ data: Data) {
        guard let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let type = obj["type"] as? String else {
            return
        }
        switch harness {
        case .claudeCode:
            handleClaudeEvent(type: type, obj: obj)
        case .codex:
            handleCodexEvent(type: type, obj: obj)
        case .hermes:
            handleHermesEvent(type: type, obj: obj)
        case .direct:
            break
        }
    }

    // MARK: Claude Code stream-json Events

    private func handleClaudeEvent(type: String, obj: [String: Any]) {
        switch type {
        case "system":
            if let sid = obj["session_id"] as? String, !sid.isEmpty {
                emit(.sessionStarted(id: sid))
            }

        case "stream_event":
            guard let ev = obj["event"] as? [String: Any],
                  let evType = ev["type"] as? String else { return }
            if evType == "content_block_start",
               let cb = ev["content_block"] as? [String: Any],
               (cb["type"] as? String) == "thinking" {
                if hasStreamedAnyThinking {
                    needSeparatorBeforeNextThinking = true
                }
            } else if evType == "content_block_delta", let delta = ev["delta"] as? [String: Any] {
                let dtype = (delta["type"] as? String) ?? ""
                if dtype == "thinking_delta", let th = delta["thinking"] as? String, !th.isEmpty {
                    var out = th
                    if needSeparatorBeforeNextThinking && !th.hasPrefix("\n") {
                        out = "\n\n" + th
                    }
                    needSeparatorBeforeNextThinking = false
                    hasStreamedAnyThinking = true
                    emit(.thinkingDelta(out))
                } else if dtype == "text_delta", let tx = delta["text"] as? String, !tx.isEmpty {
                    var out = tx
                    if needSeparatorBeforeNextText && !tx.hasPrefix("\n") {
                        out = "\n\n" + tx
                    }
                    needSeparatorBeforeNextText = false
                    hasStreamedAnyText = true
                    streamedTextSinceLastTool = true
                    emit(.textDelta(out))
                }
            }

        case "assistant":
            guard let msg = obj["message"] as? [String: Any],
                  let blocks = msg["content"] as? [[String: Any]] else { return }
            for b in blocks {
                let bt = (b["type"] as? String) ?? ""
                if bt == "tool_use" {
                    let tid = (b["id"] as? String) ?? UUID().uuidString
                    let name = (b["name"] as? String) ?? "Tool"
                    let inputObj = (b["input"] as? [String: Any]) ?? [:]
                    let summary = Self.summarizeToolInput(name: name, input: inputObj)
                    let detail = Self.prettyJSON(inputObj)
                    if !seenToolIds.contains(tid) {
                        seenToolIds.insert(tid)
                        if hasStreamedAnyText { needSeparatorBeforeNextText = true }
                        streamedTextSinceLastTool = false
                        emit(.statusHint("Claude Code · Running \(name)..."))
                        emit(.toolStarted(ToolActivityItem(
                            id: tid,
                            name: name,
                            summary: summary,
                            inputDetail: detail,
                            output: "",
                            status: .running
                        )))
                    }
                } else if bt == "text", let tx = b["text"] as? String, !tx.isEmpty {
                    if !streamedTextSinceLastTool {
                        var out = tx
                        if needSeparatorBeforeNextText && !tx.hasPrefix("\n") {
                            out = "\n\n" + tx
                        }
                        needSeparatorBeforeNextText = false
                        hasStreamedAnyText = true
                        streamedTextSinceLastTool = true
                        emit(.textDelta(out))
                    }
                }
            }

        case "user":
            guard let msg = obj["message"] as? [String: Any],
                  let blocks = msg["content"] as? [[String: Any]] else { return }
            for b in blocks where (b["type"] as? String) == "tool_result" {
                let tid = (b["tool_use_id"] as? String) ?? ""
                let isErr = (b["is_error"] as? Bool) ?? false
                var outStr = ""
                if let s = b["content"] as? String {
                    outStr = s
                } else if let arr = b["content"] as? [[String: Any]] {
                    outStr = arr.compactMap { $0["text"] as? String }.joined(separator: "\n")
                }
                emit(.toolCompleted(id: tid, output: outStr, isError: isErr))
                emit(.statusHint("Claude Code · Thinking on LOM Metal GPU..."))
            }

        case "result":
            if let sid = obj["session_id"] as? String, !sid.isEmpty {
                emit(.sessionStarted(id: sid))
            }
            let isErr = (obj["is_error"] as? Bool) ?? false
            let resText = (obj["result"] as? String) ?? ""
            if isErr {
                lastErrorMessage = resText.isEmpty ? "Claude Code reported an error" : resText
            } else if !hasStreamedAnyText && !resText.isEmpty {
                hasStreamedAnyText = true
                emit(.textDelta(resText))
            }

        default:
            break
        }
    }

    // MARK: OpenAI Codex exec --json Events

    private func handleCodexEvent(type: String, obj: [String: Any]) {
        switch type {
        case "thread.started":
            if let tid = obj["thread_id"] as? String, !tid.isEmpty {
                emit(.sessionStarted(id: tid))
            }

        case "turn.started":
            emit(.statusHint("Codex · Thinking on LOM Metal GPU..."))

        case "item.started", "item.updated", "item.completed":
            guard let item = obj["item"] as? [String: Any],
                  let itemType = item["type"] as? String else { return }
            let itemId = (item["id"] as? String) ?? UUID().uuidString
            let isCompleted = (type == "item.completed")

            switch itemType {
            case "command_execution":
                let rawCmd = (item["command"] as? String) ?? ""
                let cleanCmd = Self.stripShellWrapper(rawCmd)
                let output = (item["aggregated_output"] as? String) ?? ""
                let exitCode = item["exit_code"] as? Int
                let statusStr = (item["status"] as? String) ?? ""

                if !seenToolIds.contains(itemId) {
                    seenToolIds.insert(itemId)
                    if hasStreamedAnyText { needSeparatorBeforeNextText = true }
                    emit(.statusHint("Codex · Running command..."))
                    emit(.toolStarted(ToolActivityItem(
                        id: itemId,
                        name: "Shell",
                        summary: cleanCmd,
                        inputDetail: rawCmd,
                        output: output,
                        status: .running
                    )))
                }
                if isCompleted {
                    let isErr = (statusStr == "failed") || ((exitCode ?? 0) != 0)
                    emit(.toolCompleted(id: itemId, output: output, isError: isErr))
                    emit(.statusHint("Codex · Thinking on LOM Metal GPU..."))
                } else if !output.isEmpty {
                    emit(.toolUpdated(ToolActivityItem(
                        id: itemId,
                        name: "Shell",
                        summary: cleanCmd,
                        inputDetail: rawCmd,
                        output: output,
                        status: .running
                    )))
                }

            case "file_change":
                let changes = (item["changes"] as? [[String: Any]]) ?? []
                let paths = changes.compactMap { c -> String? in
                    guard let p = c["path"] as? String else { return nil }
                    let kind = (c["kind"] as? String) ?? "edit"
                    return "[\(kind)] \((p as NSString).lastPathComponent)"
                }
                let summary = paths.isEmpty ? "Modified workspace files" : paths.joined(separator: ", ")
                let fullDetail = changes.compactMap { c -> String? in
                    guard let p = c["path"] as? String else { return nil }
                    return "\((c["kind"] as? String) ?? "update"): \(p)"
                }.joined(separator: "\n")

                if !seenToolIds.contains(itemId) {
                    seenToolIds.insert(itemId)
                    if hasStreamedAnyText { needSeparatorBeforeNextText = true }
                    emit(.toolStarted(ToolActivityItem(
                        id: itemId,
                        name: "File Edit",
                        summary: summary,
                        inputDetail: fullDetail,
                        output: "",
                        status: .running
                    )))
                }
                if isCompleted {
                    let isErr = (item["status"] as? String) == "failed"
                    emit(.toolCompleted(id: itemId, output: fullDetail, isError: isErr))
                }

            case "mcp_tool_call":
                let toolName = (item["tool"] as? String) ?? "MCP"
                let serverName = (item["server"] as? String) ?? ""
                let label = serverName.isEmpty ? toolName : "\(serverName).\(toolName)"
                let argsDetail = Self.prettyJSON(item["arguments"] ?? [:])
                if !seenToolIds.contains(itemId) {
                    seenToolIds.insert(itemId)
                    if hasStreamedAnyText { needSeparatorBeforeNextText = true }
                    emit(.toolStarted(ToolActivityItem(
                        id: itemId,
                        name: label,
                        summary: toolName,
                        inputDetail: argsDetail,
                        output: "",
                        status: .running
                    )))
                }
                if isCompleted {
                    let errStr = (item["error"] as? [String: Any])?["message"] as? String
                    let outStr = errStr ?? Self.prettyJSON(item["result"] ?? "")
                    emit(.toolCompleted(id: itemId, output: outStr, isError: errStr != nil))
                }

            case "reasoning":
                if isCompleted && !completedCodexItemIds.contains(itemId) {
                    completedCodexItemIds.insert(itemId)
                    if let tx = item["text"] as? String, !tx.isEmpty {
                        emit(.thinkingDelta(tx + "\n"))
                    }
                }

            case "agent_message":
                if isCompleted && !completedCodexItemIds.contains(itemId) {
                    completedCodexItemIds.insert(itemId)
                    if let tx = item["text"] as? String, !tx.isEmpty {
                        var out = tx
                        if needSeparatorBeforeNextText && !tx.hasPrefix("\n") {
                            out = "\n\n" + tx
                        }
                        needSeparatorBeforeNextText = false
                        hasStreamedAnyText = true
                        emit(.textDelta(out))
                    }
                }

            default:
                break
            }

        case "turn.failed":
            if let err = obj["error"] as? [String: Any], let msg = err["message"] as? String {
                lastErrorMessage = msg
            } else {
                lastErrorMessage = "Codex turn failed"
            }

        case "error":
            if let msg = obj["message"] as? String, !msg.isEmpty {
                lastErrorMessage = msg
            }

        default:
            break
        }
    }

    // MARK: Hermes Agent stream-json Events

    private func handleHermesEvent(type: String, obj: [String: Any]) {
        switch type {
        case "system":
            if let sid = obj["session_id"] as? String, !sid.isEmpty {
                emit(.sessionStarted(id: sid))
            }

        case "text":
            guard let raw = obj["text"] as? String, !raw.isEmpty else { return }
            var out = raw
            if !hasStreamedAnyText {
                // Hermes prepends "\n\n" after a tool turn; trim leading blank lines for crisp card layout
                while out.hasPrefix("\n") { out.removeFirst() }
            } else if needSeparatorBeforeNextText && !out.hasPrefix("\n") {
                out = "\n\n" + out
            }
            guard !out.isEmpty else { return }
            needSeparatorBeforeNextText = false
            hasStreamedAnyText = true
            emit(.textDelta(out))

        case "tool_use":
            let name = (obj["name"] as? String) ?? "tool"
            let tid = (obj["tool_call_id"] as? String) ?? "hermes_\(name)_\(seenToolIds.count + 1)"
            let inputObj = (obj["input"] as? [String: Any]) ?? [:]
            let summary = Self.summarizeToolInput(name: name, input: inputObj)
            let detail = Self.prettyJSON(inputObj)
            if !seenToolIds.contains(tid) {
                seenToolIds.insert(tid)
                if hasStreamedAnyText { needSeparatorBeforeNextText = true }
                emit(.statusHint("Hermes Agent · Running \(name)..."))
                emit(.toolStarted(ToolActivityItem(
                    id: tid,
                    name: name,
                    summary: summary,
                    inputDetail: detail,
                    output: "",
                    status: .running
                )))
            }

        case "tool_result":
            let name = (obj["name"] as? String) ?? "tool"
            let tid = (obj["tool_call_id"] as? String) ?? ""
            let isErr = (obj["is_error"] as? Bool) ?? false
            let rawOut = (obj["output"] as? String) ?? ""
            let cleanOut = Self.formatHermesToolOutput(name: name, raw: rawOut)
            emit(.toolCompleted(id: tid, output: cleanOut, isError: isErr))
            emit(.statusHint("Hermes Agent · Thinking on LOM Metal GPU..."))

        case "result":
            if let sid = obj["session_id"] as? String, !sid.isEmpty {
                emit(.sessionStarted(id: sid))
            }
            let exitCode = (obj["exit_code"] as? Int) ?? 0
            let errText = (obj["error"] as? String) ?? ""
            let resText = (obj["text"] as? String) ?? ""
            if exitCode != 0 || !errText.isEmpty {
                lastErrorMessage = !errText.isEmpty ? errText : (!resText.isEmpty ? resText : "Hermes Agent failed (exit \(exitCode))")
            } else if !hasStreamedAnyText && !resText.isEmpty {
                hasStreamedAnyText = true
                emit(.textDelta(resText))
            }

        default:
            break
        }
    }

    private static func formatHermesToolOutput(name: String, raw: String) -> String {
        if let data = raw.data(using: .utf8),
           let dict = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            if let out = dict["output"] as? String {
                if let err = dict["error"] as? String, !err.isEmpty {
                    return out.isEmpty ? err : "\(out)\n[error] \(err)"
                }
                return out
            }
            if let content = dict["content"] as? String {
                return content
            }
            if let err = dict["error"] as? String, !err.isEmpty {
                return err
            }
        }
        return raw
    }

    // MARK: - Display Helpers

    private static func summarizeToolInput(name: String, input: [String: Any]) -> String {
        switch name {
        case "Bash", "terminal":
            if let cmd = input["command"] as? String {
                return singleLinePreview(cmd, limit: 96)
            }
        case "Read", "Edit", "Write", "read_file", "write_file", "patch":
            if let path = (input["file_path"] as? String) ?? (input["path"] as? String) {
                return (path as NSString).abbreviatingWithTildeInPath
            }
        case "Glob", "Grep", "search_files":
            if let pat = input["pattern"] as? String {
                if let p = input["path"] as? String {
                    return "\(pat) in \((p as NSString).lastPathComponent)"
                }
                return pat
            }
        default:
            break
        }
        // Generic first string value preview
        for k in ["command", "cmd", "file_path", "path", "pattern", "query", "message"] {
            if let s = input[k] as? String, !s.isEmpty {
                return singleLinePreview(s, limit: 96)
            }
        }
        return singleLinePreview(prettyJSON(input), limit: 96)
    }

    private static func stripShellWrapper(_ cmd: String) -> String {
        // Codex often wraps commands as `/bin/zsh -lc 'echo hello'` -> show `echo hello` cleanly
        let prefixes = ["/bin/zsh -lc ", "/bin/bash -lc ", "/bin/sh -c ", "zsh -lc ", "bash -lc "]
        for p in prefixes {
            if cmd.hasPrefix(p) {
                var rest = String(cmd.dropFirst(p.count)).trimmingCharacters(in: .whitespaces)
                if (rest.hasPrefix("'") && rest.hasSuffix("'")) || (rest.hasPrefix("\"") && rest.hasSuffix("\"")) {
                    if rest.count >= 2 {
                        rest = String(rest.dropFirst().dropLast())
                    }
                }
                return singleLinePreview(rest, limit: 100)
            }
        }
        return singleLinePreview(cmd, limit: 100)
    }

    private static func singleLinePreview(_ s: String, limit: Int) -> String {
        let one = s.replacingOccurrences(of: "\n", with: " ↵ ").trimmingCharacters(in: .whitespacesAndNewlines)
        if one.count <= limit { return one }
        return String(one.prefix(limit - 1)) + "…"
    }

    private static func prettyJSON(_ obj: Any) -> String {
        if let s = obj as? String { return s }
        guard JSONSerialization.isValidJSONObject(obj),
              let data = try? JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted, .sortedKeys]),
              let str = String(data: data, encoding: .utf8) else {
            return ""
        }
        return str
    }
}
