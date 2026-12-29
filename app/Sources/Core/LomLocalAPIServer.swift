import AppKit
import Darwin
import Foundation

// ============================================================================
// LOM — Zero-Dependency Embedded Localhost API Server (127.0.0.1:<ephemeral>)
//
// Exposes the in-process LOM Metal engine & KV prefix cache over:
//   - Anthropic Messages API:  POST /v1/messages, POST /v1/messages/count_tokens
//     (Used directly by Claude Code CLI via ANTHROPIC_BASE_URL)
//   - OpenAI Responses API:    POST /v1/responses, GET /v1/models
//     (Used directly by OpenAI Codex CLI via model_providers.lom.wire_api="responses")
//   - OpenAI Chat Completions: POST /v1/chat/completions
//
// Zero weight duplication, zero cloud traffic, 100% Apple Silicon KV prefix caching!
// ============================================================================

struct LomApiDefaults {
    var temperature: Float = 1.0
    var topP: Float = 0.95
    var topK: Int32 = 64
    var maxNewTokens: Int32 = 4096
    var reasoningEffort: String = "high"
    var mtpK: Int32 = -1 // auto: speculative decoding when a draft model is loaded
    var preserveThinking: Bool = true
}

enum LomApiLiveEvent {
    case stepStarted(endpoint: String)
    case thinkingDelta(String)
    case textDelta(String)
    case toolCallEmitted(name: String)
    case stepCompleted(inputTokens: Int, outputTokens: Int, cacheHitTokens: Int)
    case stepError(String)
}

private struct InternalApiToolCall {
    var id: String
    var name: String
    var argumentsJSON: String
}

private struct InternalApiMessage {
    var role: String
    var content: String
    var reasoning: String = ""
    var toolName: String = ""
    var toolCallId: String = ""
    var toolCalls: [InternalApiToolCall] = []
    var images: [PreparedRGBImage] = []
}

private struct ParsedHTTPRequest {
    let method: String
    let path: String
    let headers: [String: String]
    let body: Data
}

final class LomLocalAPIServer {
    private static let ignoreSigPipeOnce: Void = {
        signal(SIGPIPE, SIG_IGN)
    }()

    private let runner: OpaquePointer
    private let defaultsLock = NSLock()
    private var defaultsProvider: () -> LomApiDefaults = { LomApiDefaults() }
    private var liveEventHandler: ((LomApiLiveEvent) -> Void)?

    private let stateLock = NSLock()
    private var listenFD: Int32 = -1
    private var boundPort: UInt16 = 0
    private var isRunning: Bool = false

    private let acceptQueue = DispatchQueue(label: "lom.local.api.accept", qos: .userInitiated)
    private let connQueue   = DispatchQueue(label: "lom.local.api.conn", qos: .userInitiated, attributes: .concurrent)

    init(runner: OpaquePointer) {
        _ = Self.ignoreSigPipeOnce
        self.runner = runner
    }

    deinit {
        stop()
    }

    var port: UInt16 {
        stateLock.lock()
        defer { stateLock.unlock() }
        return boundPort
    }

    var baseURL: String {
        "http://127.0.0.1:\(port)"
    }

    var openAIBaseURL: String {
        "http://127.0.0.1:\(port)/v1"
    }

    func setDefaultsProvider(_ provider: @escaping () -> LomApiDefaults) {
        defaultsLock.lock()
        self.defaultsProvider = provider
        defaultsLock.unlock()
    }

    func setLiveEventHandler(_ handler: ((LomApiLiveEvent) -> Void)?) {
        defaultsLock.lock()
        self.liveEventHandler = handler
        defaultsLock.unlock()
    }

    private func currentDefaults() -> LomApiDefaults {
        defaultsLock.lock()
        let fn = defaultsProvider
        defaultsLock.unlock()
        return fn()
    }

    private func emitLiveEvent(_ event: LomApiLiveEvent) {
        defaultsLock.lock()
        let fn = liveEventHandler
        defaultsLock.unlock()
        fn?(event)
    }

    @discardableResult
    func start() -> UInt16 {
        stateLock.lock()
        if isRunning && boundPort > 0 {
            let p = boundPort
            stateLock.unlock()
            return p
        }

        let fd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else {
            stateLock.unlock()
            return 0
        }

        var yes: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, socklen_t(MemoryLayout<Int32>.size))
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &yes, socklen_t(MemoryLayout<Int32>.size))

        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = 0 // OS picks a free ephemeral localhost port
        addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))

        let bindRes = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                Darwin.bind(fd, sa, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bindRes == 0 else {
            Darwin.close(fd)
            stateLock.unlock()
            return 0
        }

        guard Darwin.listen(fd, 64) == 0 else {
            Darwin.close(fd)
            stateLock.unlock()
            return 0
        }

        var boundAddr = sockaddr_in()
        var addrLen = socklen_t(MemoryLayout<sockaddr_in>.size)
        let nameRes = withUnsafeMutablePointer(to: &boundAddr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                Darwin.getsockname(fd, sa, &addrLen)
            }
        }
        guard nameRes == 0 else {
            Darwin.close(fd)
            stateLock.unlock()
            return 0
        }

        let assignedPort = UInt16(bigEndian: boundAddr.sin_port)
        self.listenFD = fd
        self.boundPort = assignedPort
        self.isRunning = true
        stateLock.unlock()

        acceptQueue.async { [weak self] in
            self?.acceptLoop(listenFD: fd)
        }
        return assignedPort
    }

    func stop() {
        stateLock.lock()
        let fd = listenFD
        listenFD = -1
        boundPort = 0
        isRunning = false
        stateLock.unlock()
        if fd >= 0 {
            Darwin.shutdown(fd, SHUT_RDWR)
            Darwin.close(fd)
        }
    }

    private func acceptLoop(listenFD: Int32) {
        while true {
            var clientAddr = sockaddr_in()
            var clientLen = socklen_t(MemoryLayout<sockaddr_in>.size)
            let cfd = withUnsafeMutablePointer(to: &clientAddr) { ptr in
                ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                    Darwin.accept(listenFD, sa, &clientLen)
                }
            }
            if cfd < 0 {
                if errno == EINTR { continue }
                break
            }
            var yes: Int32 = 1
            setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &yes, socklen_t(MemoryLayout<Int32>.size))
            setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &yes, socklen_t(MemoryLayout<Int32>.size))

            connQueue.async { [weak self] in
                defer { Darwin.close(cfd) }
                self?.handleClient(fd: cfd)
            }
        }
    }

    // MARK: - HTTP/1.1 Framing

    private func handleClient(fd: Int32) {
        guard let req = readHTTPRequest(fd: fd) else { return }
        let routePath = req.path.split(separator: "?", maxSplits: 1).first.map(String.init) ?? req.path

        switch (req.method, routePath) {
        case ("GET", "/health"):
            sendJSON(fd: fd, status: 200, obj: ["status": "ok"])
        case ("GET", "/v1/models"), ("GET", "/models"):
            handleListModels(fd: fd, singleModelId: nil)
        case ("GET", _) where routePath.hasPrefix("/v1/models/") || routePath.hasPrefix("/models/"):
            let mid = routePath.split(separator: "/").last.map(String.init)
            handleListModels(fd: fd, singleModelId: mid)
        case ("POST", "/v1/messages/count_tokens"):
            handleAnthropicCountTokens(fd: fd, body: req.body)
        case ("POST", "/v1/messages"):
            handleAnthropicMessages(fd: fd, body: req.body)
        case ("POST", "/v1/responses"), ("POST", "/responses"):
            handleOpenAIResponses(fd: fd, body: req.body)
        case ("POST", "/v1/chat/completions"), ("POST", "/chat/completions"):
            handleOpenAIChatCompletions(fd: fd, body: req.body)
        case ("OPTIONS", _):
            let resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n"
            _ = writeAll(fd: fd, data: Data(resp.utf8))
        default:
            sendJSON(fd: fd, status: 404, obj: [
                "type": "error",
                "error": ["type": "not_found_error", "message": "Unknown endpoint: \(req.method) \(routePath)"]
            ])
        }
    }

    private func readHTTPRequest(fd: Int32) -> ParsedHTTPRequest? {
        var buffer = Data()
        buffer.reserveCapacity(16384)
        let sep = Data("\r\n\r\n".utf8)
        var chunk = [UInt8](repeating: 0, count: 16384)

        var headerEndRange: Range<Data.Index>? = nil
        while headerEndRange == nil {
            let n = Darwin.recv(fd, &chunk, chunk.count, 0)
            if n <= 0 { return nil }
            buffer.append(chunk, count: n)
            headerEndRange = buffer.range(of: sep)
            if buffer.count > 256 * 1024 && headerEndRange == nil { return nil }
        }

        guard let hdrRange = headerEndRange,
              let headerStr = String(data: buffer[..<hdrRange.lowerBound], encoding: .utf8) else {
            return nil
        }
        let lines = headerStr.components(separatedBy: "\r\n")
        guard let reqLine = lines.first else { return nil }
        let parts = reqLine.split(separator: " ")
        guard parts.count >= 2 else { return nil }
        let method = String(parts[0]).uppercased()
        let path   = String(parts[1])

        var headers: [String: String] = [:]
        for line in lines.dropFirst() {
            if let colon = line.firstIndex(of: ":") {
                let k = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
                let v = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
                headers[k] = v
            }
        }

        if let expect = headers["expect"], expect.lowercased().contains("100-continue") {
            _ = writeAll(fd: fd, data: Data("HTTP/1.1 100 Continue\r\n\r\n".utf8))
        }

        var bodyData = Data(buffer[hdrRange.upperBound...])

        if let te = headers["transfer-encoding"], te.lowercased().contains("chunked") {
            guard let decoded = readChunkedBody(fd: fd, initial: bodyData) else { return nil }
            bodyData = decoded
        } else if let clStr = headers["content-length"], let contentLen = Int(clStr), contentLen > 0 {
            let maxBody = 64 * 1024 * 1024 // 64 MB safety cap
            guard contentLen <= maxBody else { return nil }
            while bodyData.count < contentLen {
                let n = Darwin.recv(fd, &chunk, chunk.count, 0)
                if n <= 0 { break }
                bodyData.append(chunk, count: n)
            }
            if bodyData.count > contentLen {
                bodyData = bodyData.prefix(contentLen)
            }
        }

        return ParsedHTTPRequest(method: method, path: path, headers: headers, body: bodyData)
    }

    private func readChunkedBody(fd: Int32, initial: Data) -> Data? {
        var raw = initial
        var decoded = Data()
        var buf = [UInt8](repeating: 0, count: 16384)
        let crlf = Data("\r\n".utf8)

        func ensureBytes(_ minCount: Int) -> Bool {
            while raw.count < minCount {
                let n = Darwin.recv(fd, &buf, buf.count, 0)
                if n <= 0 { return false }
                raw.append(buf, count: n)
            }
            return true
        }

        while true {
            var lineRange = raw.range(of: crlf)
            while lineRange == nil {
                let n = Darwin.recv(fd, &buf, buf.count, 0)
                if n <= 0 { return nil }
                raw.append(buf, count: n)
                lineRange = raw.range(of: crlf)
            }
            guard let lr = lineRange,
                  let sizeLine = String(data: raw[..<lr.lowerBound], encoding: .utf8) else {
                return nil
            }
            raw.removeSubrange(..<lr.upperBound)
            let hexPart = sizeLine.split(separator: ";").first?.trimmingCharacters(in: .whitespaces) ?? ""
            guard let chunkSize = Int(hexPart, radix: 16) else { return nil }
            if chunkSize == 0 {
                return decoded
            }
            guard ensureBytes(chunkSize + 2) else { return nil }
            decoded.append(raw.prefix(chunkSize))
            raw.removeSubrange(..<raw.index(raw.startIndex, offsetBy: chunkSize + 2))
        }
    }

    @discardableResult
    private func writeAll(fd: Int32, data: Data) -> Bool {
        data.withUnsafeBytes { rawBuf in
            guard let base = rawBuf.baseAddress else { return true }
            var sent = 0
            let total = rawBuf.count
            while sent < total {
                let n = Darwin.send(fd, base.advanced(by: sent), total - sent, 0)
                if n <= 0 {
                    if n < 0 && errno == EINTR { continue }
                    return false
                }
                sent += n
            }
            return true
        }
    }

    private func sendJSON(fd: Int32, status: Int, obj: Any) {
        let body = (try? JSONSerialization.data(withJSONObject: obj, options: [])) ?? Data("{}".utf8)
        let reason: String
        switch status {
        case 200: reason = "OK"
        case 400: reason = "Bad Request"
        case 404: reason = "Not Found"
        case 503: reason = "Service Unavailable"
        default:  reason = "Internal Server Error"
        }
        let header = "HTTP/1.1 \(status) \(reason)\r\nContent-Type: application/json\r\nContent-Length: \(body.count)\r\nConnection: close\r\n\r\n"
        var payload = Data(header.utf8)
        payload.append(body)
        _ = writeAll(fd: fd, data: payload)
    }

    private func sendSSEHeaders(fd: Int32) -> Bool {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
        return writeAll(fd: fd, data: Data(hdr.utf8))
    }

    private func sendSSEEvent(fd: Int32, eventName: String?, payload: Any) -> Bool {
        guard let jsonData = try? JSONSerialization.data(withJSONObject: payload, options: []),
              let jsonStr = String(data: jsonData, encoding: .utf8) else {
            return true
        }
        var frame = ""
        if let ev = eventName, !ev.isEmpty {
            frame += "event: \(ev)\n"
        }
        frame += "data: \(jsonStr)\n\n"
        return writeAll(fd: fd, data: Data(frame.utf8))
    }

    // MARK: - GET /v1/models

    private func handleListModels(fd: Int32, singleModelId: String?) {
        var meta = LomRunnerModelMeta()
        lom_runner_get_model_meta(runner, &meta)
        let disp = lomCString(meta.display_name)
        let arch = lomCString(meta.arch)
        let modelId = (singleModelId?.isEmpty == false) ? singleModelId! : (disp.isEmpty ? "lom-local" : disp)
        let activeCtx = max(4096, Int(meta.max_seq))
        // Advertise >= 65536 to satisfy agent frameworks (e.g. Hermes Agent's 64K floor)
        // while LOM's own context compactor enforces the true active Metal GPU max_seq.
        let advertisedCtx = max(65536, activeCtx)
        let modelObj: [String: Any] = [
            "id": modelId,
            "object": "model",
            "owned_by": "lom-metal",
            "architecture": arch,
            "context_length": advertisedCtx,
            "max_model_len": advertisedCtx,
            "max_context": activeCtx,
            "ready": meta.ready != 0
        ]
        if singleModelId != nil {
            sendJSON(fd: fd, status: 200, obj: modelObj)
        } else {
            sendJSON(fd: fd, status: 200, obj: [
                "object": "list",
                "data": [modelObj]
            ])
        }
    }

    // MARK: - POST /v1/messages/count_tokens (Anthropic)

    private func handleAnthropicCountTokens(fd: Int32, body: Data) {
        guard let req = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any] else {
            sendJSON(fd: fd, status: 400, obj: ["type": "error", "error": ["type": "invalid_request_error", "message": "Invalid JSON"]])
            return
        }
        var meta = LomRunnerModelMeta()
        lom_runner_get_model_meta(runner, &meta)
        let arch = lomCString(meta.arch)
        let (messages, tools) = parseAnthropicPayload(req, arch: arch)
        let defs = currentDefaults()
        let count = countTokensViaRunner(messages: messages, tools: tools, effort: defs.reasoningEffort)
        sendJSON(fd: fd, status: 200, obj: ["input_tokens": max(1, count)])
    }

    // MARK: - POST /v1/messages (Anthropic Messages API for Claude Code)

    private func handleAnthropicMessages(fd: Int32, body: Data) {
        guard let req = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any] else {
            sendJSON(fd: fd, status: 400, obj: [
                "type": "error",
                "error": ["type": "invalid_request_error", "message": "Invalid JSON body"]
            ])
            return
        }

        var meta = LomRunnerModelMeta()
        lom_runner_get_model_meta(runner, &meta)
        guard meta.ready != 0 else {
            sendJSON(fd: fd, status: 503, obj: [
                "type": "error",
                "error": ["type": "overloaded_error", "message": "LOM Metal model is still loading"]
            ])
            return
        }

        let arch = lomCString(meta.arch)
        let modelName = (req["model"] as? String) ?? lomCString(meta.display_name)
        let isStream = (req["stream"] as? Bool) ?? false
        let defs = currentDefaults()
        var (messages, tools) = parseAnthropicPayload(req, arch: arch)

        let effort = resolveAnthropicEffort(req: req, defaults: defs, arch: arch)
        let reqMaxTokens = (req["max_tokens"] as? Int) ?? Int(defs.maxNewTokens)
        let effMaxTokens = Int32(max(256, min(reqMaxTokens, max(512, Int(defs.maxNewTokens)))))

        // Guard context budget by compacting oldest tool outputs if nearing max_seq
        let maxSeq = max(2048, Int(meta.max_seq))
        let estTokens = compactMessagesToFit(messages: &messages, tools: tools, effort: effort, maxSeq: maxSeq, minReplyRoom: 512)
        if estTokens >= maxSeq - 64 {
            let msg = "Prompt (\(estTokens) tokens) exceeds active LOM context window (\(maxSeq) tokens). Increase Context Window in LOM Settings."
            emitLiveEvent(.stepError(msg))
            sendJSON(fd: fd, status: 400, obj: [
                "type": "error",
                "error": ["type": "invalid_request_error", "message": msg]
            ])
            return
        }

        emitLiveEvent(.stepStarted(endpoint: "/v1/messages"))

        let msgId = "msg_\(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(20))"
        let startsInThinking = (meta.eom_id < 0) && (effort != "off")
        let parser = LomModelStreamParser(meta: meta, startsInThinking: startsInThinking, tools: tools, idPrefix: "toolu_")

        if isStream {
            guard sendSSEHeaders(fd: fd) else { return }
            let startPayload: [String: Any] = [
                "type": "message_start",
                "message": [
                    "id": msgId,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": modelName,
                    "stop_reason": NSNull(),
                    "stop_sequence": NSNull(),
                    "usage": [
                        "input_tokens": max(1, estTokens),
                        "output_tokens": 1
                    ]
                ]
            ]
            guard sendSSEEvent(fd: fd, eventName: "message_start", payload: startPayload) else { return }
        }

        // Stream state for Anthropic content blocks
        var nextBlockIndex = 0
        enum ActiveBlock { case none, thinking(Int), text(Int) }
        var activeBlock: ActiveBlock = .none
        var pipeBroken = false

        func closeActiveBlockIfNeeded() {
            guard isStream, !pipeBroken else { activeBlock = .none; return }
            switch activeBlock {
            case .none:
                break
            case .thinking(let idx):
                if !sendSSEEvent(fd: fd, eventName: "content_block_delta", payload: [
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": ["type": "signature_delta", "signature": "lom_local_metal_thinking"]
                ]) { pipeBroken = true }
                if !pipeBroken && !sendSSEEvent(fd: fd, eventName: "content_block_stop", payload: [
                    "type": "content_block_stop",
                    "index": idx
                ]) { pipeBroken = true }
            case .text(let idx):
                if !sendSSEEvent(fd: fd, eventName: "content_block_stop", payload: [
                    "type": "content_block_stop",
                    "index": idx
                ]) { pipeBroken = true }
            }
            activeBlock = .none
        }

        parser.onThinkingDelta = { [weak self] delta in
            guard let self = self else { return }
            self.emitLiveEvent(.thinkingDelta(delta))
            guard isStream, !pipeBroken else { return }
            let idx: Int
            switch activeBlock {
            case .thinking(let existing):
                idx = existing
            default:
                closeActiveBlockIfNeeded()
                idx = nextBlockIndex
                nextBlockIndex += 1
                activeBlock = .thinking(idx)
                if !self.sendSSEEvent(fd: fd, eventName: "content_block_start", payload: [
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": ["type": "thinking", "thinking": ""]
                ]) { pipeBroken = true; return }
            }
            if !self.sendSSEEvent(fd: fd, eventName: "content_block_delta", payload: [
                "type": "content_block_delta",
                "index": idx,
                "delta": ["type": "thinking_delta", "thinking": delta]
            ]) { pipeBroken = true }
        }

        parser.onTextDelta = { [weak self] delta in
            guard let self = self else { return }
            self.emitLiveEvent(.textDelta(delta))
            guard isStream, !pipeBroken else { return }
            let idx: Int
            switch activeBlock {
            case .text(let existing):
                idx = existing
            default:
                closeActiveBlockIfNeeded()
                idx = nextBlockIndex
                nextBlockIndex += 1
                activeBlock = .text(idx)
                if !self.sendSSEEvent(fd: fd, eventName: "content_block_start", payload: [
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": ["type": "text", "text": ""]
                ]) { pipeBroken = true; return }
            }
            if !self.sendSSEEvent(fd: fd, eventName: "content_block_delta", payload: [
                "type": "content_block_delta",
                "index": idx,
                "delta": ["type": "text_delta", "text": delta]
            ]) { pipeBroken = true }
        }

        parser.onToolCall = { [weak self] tc in
            guard let self = self else { return }
            self.emitLiveEvent(.toolCallEmitted(name: tc.name))
            guard isStream, !pipeBroken else { return }
            closeActiveBlockIfNeeded()
            let idx = nextBlockIndex
            nextBlockIndex += 1
            if !self.sendSSEEvent(fd: fd, eventName: "content_block_start", payload: [
                "type": "content_block_start",
                "index": idx,
                "content_block": [
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.name,
                    "input": [:]
                ]
            ]) { pipeBroken = true; return }
            if !self.sendSSEEvent(fd: fd, eventName: "content_block_delta", payload: [
                "type": "content_block_delta",
                "index": idx,
                "delta": ["type": "input_json_delta", "partial_json": tc.argumentsJSON]
            ]) { pipeBroken = true; return }
            if !self.sendSSEEvent(fd: fd, eventName: "content_block_stop", payload: [
                "type": "content_block_stop",
                "index": idx
            ]) { pipeBroken = true; return }
        }

        let res = runCompletionViaRunner(
            messages: messages,
            tools: tools,
            defaults: defs,
            effort: effort,
            maxNewTokens: effMaxTokens,
            onToken: { tokenId, piece, isSpecial in
                if pipeBroken {
                    lom_runner_cancel(self.runner)
                    return
                }
                parser.feed(tokenId: tokenId, piece: piece, isSpecial: isSpecial)
            }
        )
        parser.finish()
        closeActiveBlockIfNeeded()

        emitLiveEvent(.stepCompleted(
            inputTokens: Int(res.input_tokens),
            outputTokens: Int(res.output_tokens),
            cacheHitTokens: Int(res.cache_hit_tokens)
        ))

        if res.error_code != 0 && !isStream {
            let errMsg = lomCString(res.error_msg)
            sendJSON(fd: fd, status: res.error_code == -2 ? 400 : 500, obj: [
                "type": "error",
                "error": ["type": "api_error", "message": errMsg.isEmpty ? "Inference failed" : errMsg]
            ])
            return
        }

        let stopReason: String
        if !parser.toolCalls.isEmpty {
            stopReason = "tool_use"
        } else if res.stop_token_id < 0 && res.output_tokens >= effMaxTokens {
            stopReason = "max_tokens"
        } else {
            stopReason = "end_turn"
        }

        if isStream {
            if !pipeBroken {
                _ = sendSSEEvent(fd: fd, eventName: "message_delta", payload: [
                    "type": "message_delta",
                    "delta": ["stop_reason": stopReason, "stop_sequence": NSNull()],
                    "usage": ["output_tokens": max(1, Int(res.output_tokens))]
                ])
                _ = sendSSEEvent(fd: fd, eventName: "message_stop", payload: [
                    "type": "message_stop"
                ])
            }
        } else {
            var contentBlocks: [[String: Any]] = []
            if !parser.fullThinking.isEmpty {
                contentBlocks.append([
                    "type": "thinking",
                    "thinking": parser.fullThinking,
                    "signature": "lom_local_metal_thinking"
                ])
            }
            if !parser.fullText.isEmpty || parser.toolCalls.isEmpty {
                contentBlocks.append([
                    "type": "text",
                    "text": parser.fullText
                ])
            }
            for tc in parser.toolCalls {
                contentBlocks.append([
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.name,
                    "input": tc.arguments
                ])
            }
            sendJSON(fd: fd, status: 200, obj: [
                "id": msgId,
                "type": "message",
                "role": "assistant",
                "model": modelName,
                "content": contentBlocks,
                "stop_reason": stopReason,
                "stop_sequence": NSNull(),
                "usage": [
                    "input_tokens": max(1, Int(res.input_tokens)),
                    "output_tokens": max(1, Int(res.output_tokens))
                ]
            ])
        }
    }

    // MARK: - POST /v1/responses (OpenAI Responses API for Codex CLI)

    private func handleOpenAIResponses(fd: Int32, body: Data) {
        guard let req = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any] else {
            sendJSON(fd: fd, status: 400, obj: [
                "error": ["type": "invalid_request_error", "message": "Invalid JSON body"]
            ])
            return
        }

        var meta = LomRunnerModelMeta()
        lom_runner_get_model_meta(runner, &meta)
        guard meta.ready != 0 else {
            sendJSON(fd: fd, status: 503, obj: [
                "error": ["type": "server_error", "message": "LOM Metal model is still loading"]
            ])
            return
        }

        let arch = lomCString(meta.arch)
        let modelName = (req["model"] as? String) ?? lomCString(meta.display_name)
        let isStream = (req["stream"] as? Bool) ?? true
        let defs = currentDefaults()
        var (messages, tools) = parseOpenAIResponsesPayload(req, arch: arch)

        let effort = resolveOpenAIEffort(req: req, defaults: defs, arch: arch)
        let reqMaxTok = (req["max_output_tokens"] as? Int) ?? Int(defs.maxNewTokens)
        let effMaxTokens = Int32(max(256, min(reqMaxTok, max(512, Int(defs.maxNewTokens)))))

        let maxSeq = max(2048, Int(meta.max_seq))
        let estTokens = compactMessagesToFit(messages: &messages, tools: tools, effort: effort, maxSeq: maxSeq, minReplyRoom: 512)
        if estTokens >= maxSeq - 64 {
            let msg = "Prompt (\(estTokens) tokens) exceeds active LOM context window (\(maxSeq) tokens). Increase Context Window to 16K or 32K in LOM Settings."
            emitLiveEvent(.stepError(msg))
            sendJSON(fd: fd, status: 400, obj: [
                "error": ["type": "invalid_request_error", "code": "context_length_exceeded", "message": msg]
            ])
            return
        }

        emitLiveEvent(.stepStarted(endpoint: "/v1/responses"))

        let respId = "resp_\(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(20))"
        let createdAt = Int(Date().timeIntervalSince1970)
        let startsInThinking = (meta.eom_id < 0) && (effort != "off")
        let parser = LomModelStreamParser(meta: meta, startsInThinking: startsInThinking, tools: tools, idPrefix: "call_")

        var seqNum = 0
        var pipeBroken = false
        func sendRespEvent(_ eventType: String, extra: [String: Any]) {
            guard isStream, !pipeBroken else { return }
            var body = extra
            body["type"] = eventType
            body["sequence_number"] = seqNum
            seqNum += 1
            if !sendSSEEvent(fd: fd, eventName: eventType, payload: body) {
                pipeBroken = true
            }
        }

        func baseResponseObj(status: String, output: [[String: Any]], usage: [String: Any]? = nil) -> [String: Any] {
            var r: [String: Any] = [
                "id": respId,
                "object": "response",
                "created_at": createdAt,
                "status": status,
                "model": modelName,
                "output": output
            ]
            if let u = usage { r["usage"] = u }
            return r
        }

        if isStream {
            guard sendSSEHeaders(fd: fd) else { return }
            sendRespEvent("response.created", extra: [
                "response": baseResponseObj(status: "in_progress", output: [])
            ])
            sendRespEvent("response.in_progress", extra: [
                "response": baseResponseObj(status: "in_progress", output: [])
            ])
        }

        var nextOutputIndex = 0
        var completedOutputItems: [[String: Any]] = []

        enum RespActiveItem {
            case none
            case reasoning(index: Int, itemId: String, text: String)
            case message(index: Int, itemId: String, text: String)
        }
        var activeItem: RespActiveItem = .none

        func closeActiveRespItem() {
            switch activeItem {
            case .none:
                break
            case .reasoning(let idx, let itemId, let text):
                let summaryPart: [String: Any] = ["type": "summary_text", "text": text]
                let doneItem: [String: Any] = [
                    "id": itemId,
                    "type": "reasoning",
                    "status": "completed",
                    "summary": [summaryPart]
                ]
                if isStream {
                    sendRespEvent("response.reasoning_summary_text.done", extra: [
                        "item_id": itemId,
                        "output_index": idx,
                        "summary_index": 0,
                        "text": text
                    ])
                    sendRespEvent("response.reasoning_summary_part.done", extra: [
                        "item_id": itemId,
                        "output_index": idx,
                        "summary_index": 0,
                        "part": summaryPart
                    ])
                    sendRespEvent("response.output_item.done", extra: [
                        "output_index": idx,
                        "item": doneItem
                    ])
                }
                completedOutputItems.append(doneItem)
            case .message(let idx, let itemId, let text):
                let textPart: [String: Any] = [
                    "type": "output_text",
                    "text": text,
                    "annotations": []
                ]
                let doneItem: [String: Any] = [
                    "id": itemId,
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [textPart]
                ]
                if isStream {
                    sendRespEvent("response.output_text.done", extra: [
                        "item_id": itemId,
                        "output_index": idx,
                        "content_index": 0,
                        "text": text
                    ])
                    sendRespEvent("response.content_part.done", extra: [
                        "item_id": itemId,
                        "output_index": idx,
                        "content_index": 0,
                        "part": textPart
                    ])
                    sendRespEvent("response.output_item.done", extra: [
                        "output_index": idx,
                        "item": doneItem
                    ])
                }
                completedOutputItems.append(doneItem)
            }
            activeItem = .none
        }

        parser.onThinkingDelta = { [weak self] delta in
            self?.emitLiveEvent(.thinkingDelta(delta))
            switch activeItem {
            case .reasoning(let idx, let itemId, let acc):
                activeItem = .reasoning(index: idx, itemId: itemId, text: acc + delta)
                sendRespEvent("response.reasoning_summary_text.delta", extra: [
                    "item_id": itemId,
                    "output_index": idx,
                    "summary_index": 0,
                    "delta": delta
                ])
            default:
                closeActiveRespItem()
                let idx = nextOutputIndex
                nextOutputIndex += 1
                let itemId = "rs_\(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(16))"
                activeItem = .reasoning(index: idx, itemId: itemId, text: delta)
                sendRespEvent("response.output_item.added", extra: [
                    "output_index": idx,
                    "item": [
                        "id": itemId,
                        "type": "reasoning",
                        "status": "in_progress",
                        "summary": []
                    ]
                ])
                sendRespEvent("response.reasoning_summary_part.added", extra: [
                    "item_id": itemId,
                    "output_index": idx,
                    "summary_index": 0,
                    "part": ["type": "summary_text", "text": ""]
                ])
                sendRespEvent("response.reasoning_summary_text.delta", extra: [
                    "item_id": itemId,
                    "output_index": idx,
                    "summary_index": 0,
                    "delta": delta
                ])
            }
        }

        parser.onTextDelta = { [weak self] delta in
            self?.emitLiveEvent(.textDelta(delta))
            switch activeItem {
            case .message(let idx, let itemId, let acc):
                activeItem = .message(index: idx, itemId: itemId, text: acc + delta)
                sendRespEvent("response.output_text.delta", extra: [
                    "item_id": itemId,
                    "output_index": idx,
                    "content_index": 0,
                    "delta": delta
                ])
            default:
                closeActiveRespItem()
                let idx = nextOutputIndex
                nextOutputIndex += 1
                let itemId = "msg_\(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(16))"
                activeItem = .message(index: idx, itemId: itemId, text: delta)
                sendRespEvent("response.output_item.added", extra: [
                    "output_index": idx,
                    "item": [
                        "id": itemId,
                        "type": "message",
                        "role": "assistant",
                        "status": "in_progress",
                        "content": []
                    ]
                ])
                sendRespEvent("response.content_part.added", extra: [
                    "item_id": itemId,
                    "output_index": idx,
                    "content_index": 0,
                    "part": ["type": "output_text", "text": "", "annotations": []]
                ])
                sendRespEvent("response.output_text.delta", extra: [
                    "item_id": itemId,
                    "output_index": idx,
                    "content_index": 0,
                    "delta": delta
                ])
            }
        }

        parser.onToolCall = { [weak self] tc in
            self?.emitLiveEvent(.toolCallEmitted(name: tc.name))
            closeActiveRespItem()
            let idx = nextOutputIndex
            nextOutputIndex += 1

            if tc.isCustomTool {
                let itemId = "ctc_\(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(16))"
                let payload = tc.customInput ?? tc.argumentsJSON
                let doneItem: [String: Any] = [
                    "id": itemId,
                    "type": "custom_tool_call",
                    "call_id": tc.id,
                    "name": tc.name,
                    "input": payload,
                    "status": "completed"
                ]
                sendRespEvent("response.output_item.added", extra: [
                    "output_index": idx,
                    "item": [
                        "id": itemId,
                        "type": "custom_tool_call",
                        "call_id": tc.id,
                        "name": tc.name,
                        "input": "",
                        "status": "in_progress"
                    ]
                ])
                sendRespEvent("response.custom_tool_call_input.delta", extra: [
                    "item_id": itemId,
                    "output_index": idx,
                    "delta": payload
                ])
                sendRespEvent("response.custom_tool_call_input.done", extra: [
                    "item_id": itemId,
                    "output_index": idx,
                    "input": payload
                ])
                sendRespEvent("response.output_item.done", extra: [
                    "output_index": idx,
                    "item": doneItem
                ])
                completedOutputItems.append(doneItem)
            } else {
                let itemId = "fc_\(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(16))"
                let doneItem: [String: Any] = [
                    "id": itemId,
                    "type": "function_call",
                    "call_id": tc.id,
                    "name": tc.name,
                    "arguments": tc.argumentsJSON,
                    "status": "completed"
                ]
                sendRespEvent("response.output_item.added", extra: [
                    "output_index": idx,
                    "item": [
                        "id": itemId,
                        "type": "function_call",
                        "call_id": tc.id,
                        "name": tc.name,
                        "arguments": "",
                        "status": "in_progress"
                    ]
                ])
                sendRespEvent("response.function_call_arguments.delta", extra: [
                    "item_id": itemId,
                    "output_index": idx,
                    "delta": tc.argumentsJSON
                ])
                sendRespEvent("response.function_call_arguments.done", extra: [
                    "item_id": itemId,
                    "output_index": idx,
                    "arguments": tc.argumentsJSON
                ])
                sendRespEvent("response.output_item.done", extra: [
                    "output_index": idx,
                    "item": doneItem
                ])
                completedOutputItems.append(doneItem)
            }
        }

        let res = runCompletionViaRunner(
            messages: messages,
            tools: tools,
            defaults: defs,
            effort: effort,
            maxNewTokens: effMaxTokens,
            onToken: { tokenId, piece, isSpecial in
                if pipeBroken {
                    lom_runner_cancel(self.runner)
                    return
                }
                parser.feed(tokenId: tokenId, piece: piece, isSpecial: isSpecial)
            }
        )
        parser.finish()
        closeActiveRespItem()

        emitLiveEvent(.stepCompleted(
            inputTokens: Int(res.input_tokens),
            outputTokens: Int(res.output_tokens),
            cacheHitTokens: Int(res.cache_hit_tokens)
        ))

        let usage: [String: Any] = [
            "input_tokens": max(1, Int(res.input_tokens)),
            "output_tokens": max(1, Int(res.output_tokens)),
            "total_tokens": max(1, Int(res.input_tokens)) + max(1, Int(res.output_tokens)),
            "input_tokens_details": [
                "cached_tokens": max(0, Int(res.cache_hit_tokens))
            ]
        ]

        if isStream {
            if !pipeBroken {
                if res.error_code != 0 && res.stopped_by_cancel == 0 {
                    let errMsg = lomCString(res.error_msg)
                    sendRespEvent("response.failed", extra: [
                        "response": [
                            "id": respId,
                            "object": "response",
                            "status": "failed",
                            "error": ["code": "server_error", "message": errMsg]
                        ]
                    ])
                } else {
                    sendRespEvent("response.completed", extra: [
                        "response": baseResponseObj(status: "completed", output: completedOutputItems, usage: usage)
                    ])
                }
            }
        } else {
            if res.error_code != 0 {
                let errMsg = lomCString(res.error_msg)
                sendJSON(fd: fd, status: res.error_code == -2 ? 400 : 500, obj: [
                    "error": ["type": "server_error", "message": errMsg]
                ])
            } else {
                sendJSON(fd: fd, status: 200, obj: baseResponseObj(status: "completed", output: completedOutputItems, usage: usage))
            }
        }
    }

    // MARK: - POST /v1/chat/completions (OpenAI Chat Completions — used by Hermes Agent & OpenAI-compat clients)

    private func handleOpenAIChatCompletions(fd: Int32, body: Data) {
        guard let req = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any] else {
            sendJSON(fd: fd, status: 400, obj: ["error": ["type": "invalid_request_error", "message": "Invalid JSON"]])
            return
        }
        var meta = LomRunnerModelMeta()
        lom_runner_get_model_meta(runner, &meta)
        guard meta.ready != 0 else {
            sendJSON(fd: fd, status: 503, obj: ["error": ["type": "server_error", "message": "LOM Metal model is still loading"]])
            return
        }

        let arch = lomCString(meta.arch)
        let modelName = (req["model"] as? String) ?? lomCString(meta.display_name)
        let isStream = (req["stream"] as? Bool) ?? false
        let defs = currentDefaults()
        var (messages, tools) = parseOpenAIChatPayload(req, arch: arch)

        let effort = resolveOpenAIChatEffort(req: req, defaults: defs, arch: arch)
        let reqMax = (req["max_completion_tokens"] as? Int) ?? (req["max_tokens"] as? Int) ?? Int(defs.maxNewTokens)
        let effMax = Int32(max(256, min(reqMax, max(512, Int(defs.maxNewTokens)))))

        let maxSeq = max(2048, Int(meta.max_seq))
        let estTokens = compactMessagesToFit(messages: &messages, tools: tools, effort: effort, maxSeq: maxSeq, minReplyRoom: 512)
        if estTokens >= maxSeq - 64 {
            let msg = "Prompt (\(estTokens) tokens) exceeds active LOM context window (\(maxSeq) tokens). Increase Context Window in LOM Settings."
            emitLiveEvent(.stepError(msg))
            sendJSON(fd: fd, status: 400, obj: [
                "error": ["type": "invalid_request_error", "code": "context_length_exceeded", "message": msg]
            ])
            return
        }

        emitLiveEvent(.stepStarted(endpoint: "/v1/chat/completions"))

        let compId = "chatcmpl-\(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(16))"
        let created = Int(Date().timeIntervalSince1970)
        let startsInThinking = (meta.eom_id < 0) && (effort != "off")
        let parser = LomModelStreamParser(meta: meta, startsInThinking: startsInThinking, tools: tools, idPrefix: "call_")

        var pipeBroken = false
        var sentRoleHeader = false
        if isStream {
            guard sendSSEHeaders(fd: fd) else { return }
        }

        func makeDelta(_ fields: [String: Any]) -> [String: Any] {
            var d = fields
            if !sentRoleHeader {
                d["role"] = "assistant"
                sentRoleHeader = true
            }
            return d
        }

        parser.onThinkingDelta = { [weak self] delta in
            guard let self = self else { return }
            self.emitLiveEvent(.thinkingDelta(delta))
            guard isStream, !pipeBroken else { return }
            let chunk: [String: Any] = [
                "id": compId, "object": "chat.completion.chunk", "created": created, "model": modelName,
                "choices": [["index": 0, "delta": makeDelta(["reasoning_content": delta]), "finish_reason": NSNull()]]
            ]
            if !self.sendSSEEvent(fd: fd, eventName: nil, payload: chunk) { pipeBroken = true }
        }

        parser.onTextDelta = { [weak self] delta in
            guard let self = self else { return }
            self.emitLiveEvent(.textDelta(delta))
            guard isStream, !pipeBroken else { return }
            let chunk: [String: Any] = [
                "id": compId, "object": "chat.completion.chunk", "created": created, "model": modelName,
                "choices": [["index": 0, "delta": makeDelta(["content": delta]), "finish_reason": NSNull()]]
            ]
            if !self.sendSSEEvent(fd: fd, eventName: nil, payload: chunk) { pipeBroken = true }
        }

        var tcIdx = 0
        parser.onToolCall = { [weak self] tc in
            guard let self = self else { return }
            self.emitLiveEvent(.toolCallEmitted(name: tc.name))
            guard isStream, !pipeBroken else { return }
            let chunk: [String: Any] = [
                "id": compId, "object": "chat.completion.chunk", "created": created, "model": modelName,
                "choices": [[
                    "index": 0,
                    "delta": makeDelta([
                        "tool_calls": [[
                            "index": tcIdx,
                            "id": tc.id,
                            "type": "function",
                            "function": ["name": tc.name, "arguments": tc.argumentsJSON]
                        ]]
                    ]),
                    "finish_reason": NSNull()
                ]]
            ]
            tcIdx += 1
            if !self.sendSSEEvent(fd: fd, eventName: nil, payload: chunk) { pipeBroken = true }
        }

        let res = runCompletionViaRunner(messages: messages, tools: tools, defaults: defs, effort: effort, maxNewTokens: effMax) { tid, piece, isSp in
            if pipeBroken { lom_runner_cancel(self.runner); return }
            parser.feed(tokenId: tid, piece: piece, isSpecial: isSp)
        }
        parser.finish()

        emitLiveEvent(.stepCompleted(
            inputTokens: Int(res.input_tokens),
            outputTokens: Int(res.output_tokens),
            cacheHitTokens: Int(res.cache_hit_tokens)
        ))

        let finishReason: String
        if !parser.toolCalls.isEmpty {
            finishReason = "tool_calls"
        } else if res.stop_token_id < 0 && res.output_tokens >= effMax {
            finishReason = "length"
        } else {
            finishReason = "stop"
        }

        let usage: [String: Any] = [
            "prompt_tokens": max(1, Int(res.input_tokens)),
            "completion_tokens": max(1, Int(res.output_tokens)),
            "total_tokens": max(1, Int(res.input_tokens)) + max(1, Int(res.output_tokens)),
            "prompt_tokens_details": [
                "cached_tokens": max(0, Int(res.cache_hit_tokens))
            ]
        ]

        if isStream {
            if !pipeBroken {
                _ = sendSSEEvent(fd: fd, eventName: nil, payload: [
                    "id": compId, "object": "chat.completion.chunk", "created": created, "model": modelName,
                    "choices": [["index": 0, "delta": [:], "finish_reason": finishReason]]
                ])
                _ = sendSSEEvent(fd: fd, eventName: nil, payload: [
                    "id": compId, "object": "chat.completion.chunk", "created": created, "model": modelName,
                    "choices": [],
                    "usage": usage
                ])
                _ = writeAll(fd: fd, data: Data("data: [DONE]\n\n".utf8))
            }
        } else {
            if res.error_code != 0 {
                let errMsg = lomCString(res.error_msg)
                sendJSON(fd: fd, status: res.error_code == -2 ? 400 : 500, obj: [
                    "error": ["type": "server_error", "message": errMsg.isEmpty ? "Inference failed" : errMsg]
                ])
                return
            }
            var msgObj: [String: Any] = ["role": "assistant"]
            if !parser.fullText.isEmpty || parser.toolCalls.isEmpty {
                msgObj["content"] = parser.fullText
            } else {
                msgObj["content"] = NSNull()
            }
            if !parser.fullThinking.isEmpty {
                msgObj["reasoning_content"] = parser.fullThinking
            }
            if !parser.toolCalls.isEmpty {
                msgObj["tool_calls"] = parser.toolCalls.map { tc in
                    ["id": tc.id, "type": "function", "function": ["name": tc.name, "arguments": tc.argumentsJSON]]
                }
            }
            sendJSON(fd: fd, status: 200, obj: [
                "id": compId, "object": "chat.completion", "created": created, "model": modelName,
                "choices": [["index": 0, "message": msgObj, "finish_reason": finishReason]],
                "usage": usage
            ])
        }
    }

    // MARK: - Payload Converters (Anthropic / OpenAI Responses / OpenAI Chat)

    private func parseAnthropicPayload(_ req: [String: Any], arch: String) -> ([InternalApiMessage], [LomToolSchemaInfo]) {
        var outMsgs: [InternalApiMessage] = []
        var outTools: [LomToolSchemaInfo] = []

        // 1. System prompt (string or content-block array)
        if let sysStr = req["system"] as? String, !sysStr.isEmpty {
            outMsgs.append(InternalApiMessage(role: "system", content: sysStr))
        } else if let sysArr = req["system"] as? [[String: Any]] {
            let joined = sysArr.compactMap { $0["text"] as? String }.joined(separator: "\n\n")
            if !joined.isEmpty {
                outMsgs.append(InternalApiMessage(role: "system", content: joined))
            }
        }

        // 2. Tools
        if let rawTools = req["tools"] as? [[String: Any]] {
            for t in rawTools {
                guard let name = t["name"] as? String, !name.isEmpty else { continue }
                let desc = (t["description"] as? String) ?? ""
                let schemaObj = t["input_schema"] ?? ["type": "object", "properties": [:]]
                let paramsJSON = LomModelStreamParser.serializeJSON(schemaObj)
                outTools.append(LomToolSchemaInfo(name: name, description: desc, parametersJSON: paramsJSON))
            }
        }

        // 3. Messages
        var toolIdToName: [String: String] = [:]
        if let rawMsgs = req["messages"] as? [[String: Any]] {
            for m in rawMsgs {
                let role = (m["role"] as? String) ?? "user"
                if let strContent = m["content"] as? String {
                    outMsgs.append(InternalApiMessage(role: role, content: strContent))
                    continue
                }
                guard let blocks = m["content"] as? [[String: Any]] else {
                    outMsgs.append(InternalApiMessage(role: role, content: ""))
                    continue
                }

                if role == "assistant" {
                    var textParts: [String] = []
                    var thinkParts: [String] = []
                    var calls: [InternalApiToolCall] = []
                    for b in blocks {
                        let btype = (b["type"] as? String) ?? ""
                        switch btype {
                        case "thinking":
                            if let th = b["thinking"] as? String, !th.isEmpty { thinkParts.append(th) }
                        case "text":
                            if let tx = b["text"] as? String, !tx.isEmpty { textParts.append(tx) }
                        case "tool_use":
                            let cid = (b["id"] as? String) ?? ""
                            let name = (b["name"] as? String) ?? ""
                            let inputObj = b["input"] ?? [:]
                            let argsJSON = LomModelStreamParser.serializeJSON(inputObj)
                            if !cid.isEmpty && !name.isEmpty { toolIdToName[cid] = name }
                            calls.append(InternalApiToolCall(id: cid, name: name, argumentsJSON: argsJSON))
                        default:
                            break
                        }
                    }
                    outMsgs.append(InternalApiMessage(
                        role: "assistant",
                        content: textParts.joined(separator: "\n"),
                        reasoning: thinkParts.joined(separator: "\n"),
                        toolCalls: calls
                    ))
                } else {
                    // User turn: may contain tool_result blocks + text/image blocks
                    var userTexts: [String] = []
                    var userImages: [PreparedRGBImage] = []
                    for b in blocks {
                        let btype = (b["type"] as? String) ?? ""
                        switch btype {
                        case "tool_result":
                            let tid = (b["tool_use_id"] as? String) ?? ""
                            let isErr = (b["is_error"] as? Bool) ?? false
                            let tname = toolIdToName[tid] ?? ""
                            var resText = ""
                            if let s = b["content"] as? String {
                                resText = s
                            } else if let arr = b["content"] as? [[String: Any]] {
                                var parts: [String] = []
                                for sub in arr {
                                    if let tx = sub["text"] as? String { parts.append(tx) }
                                    else if (sub["type"] as? String) == "image",
                                            let img = Self.decodeAnthropicImageBlock(sub, arch: arch) {
                                        userImages.append(img)
                                    }
                                }
                                resText = parts.joined(separator: "\n")
                            }
                            if isErr && !resText.lowercased().hasPrefix("error") {
                                resText = "[Error] " + resText
                            }
                            outMsgs.append(InternalApiMessage(
                                role: "tool",
                                content: resText,
                                toolName: tname,
                                toolCallId: tid
                            ))
                        case "text":
                            if let tx = b["text"] as? String, !tx.isEmpty { userTexts.append(tx) }
                        case "image":
                            if let img = Self.decodeAnthropicImageBlock(b, arch: arch) {
                                userImages.append(img)
                            }
                        default:
                            break
                        }
                    }
                    if !userTexts.isEmpty || !userImages.isEmpty {
                        outMsgs.append(InternalApiMessage(
                            role: "user",
                            content: userTexts.joined(separator: "\n"),
                            images: userImages
                        ))
                    }
                }
            }
        }

        return (outMsgs, outTools)
    }

    private func parseOpenAIResponsesPayload(_ req: [String: Any], arch: String) -> ([InternalApiMessage], [LomToolSchemaInfo]) {
        var outMsgs: [InternalApiMessage] = []
        var outTools: [LomToolSchemaInfo] = []

        // 1. Top-level instructions -> leading system message
        if let instr = req["instructions"] as? String, !instr.isEmpty {
            outMsgs.append(InternalApiMessage(role: "system", content: instr))
        }

        // 2. Tools (function + custom; skip server-side web_search etc.)
        if let rawTools = req["tools"] as? [[String: Any]] {
            for t in rawTools {
                let ttype = (t["type"] as? String) ?? "function"
                if ttype == "function" {
                    let fnObj = (t["function"] as? [String: Any]) ?? t
                    guard let name = fnObj["name"] as? String, !name.isEmpty else { continue }
                    let desc = (fnObj["description"] as? String) ?? ""
                    let paramsObj = fnObj["parameters"] ?? ["type": "object", "properties": [:]]
                    let paramsJSON = LomModelStreamParser.serializeJSON(paramsObj)
                    outTools.append(LomToolSchemaInfo(name: name, description: desc, parametersJSON: paramsJSON, isCustomTool: false))
                } else if ttype == "custom" {
                    guard let name = t["name"] as? String, !name.isEmpty else { continue }
                    let desc = (t["description"] as? String) ?? ""
                    let schema = "{\"type\":\"object\",\"properties\":{\"input\":{\"type\":\"string\",\"description\":\"Tool input payload\"}},\"required\":[\"input\"]}"
                    outTools.append(LomToolSchemaInfo(name: name, description: desc, parametersJSON: schema, isCustomTool: true))
                }
            }
        }

        // 3. Input items (merge consecutive assistant reasoning + message + function_calls into ONE assistant turn!)
        if let inputStr = req["input"] as? String {
            outMsgs.append(InternalApiMessage(role: "user", content: inputStr))
            return (outMsgs, outTools)
        }

        guard let items = req["input"] as? [[String: Any]] else {
            return (outMsgs, outTools)
        }

        var callIdToName: [String: String] = [:]
        var pendingAsst: InternalApiMessage? = nil

        func flushPendingAsst() {
            if let a = pendingAsst {
                outMsgs.append(a)
                pendingAsst = nil
            }
        }

        func ensurePendingAsst() -> InternalApiMessage {
            if let a = pendingAsst { return a }
            return InternalApiMessage(role: "assistant", content: "")
        }

        for item in items {
            let itemType = (item["type"] as? String) ?? "message"
            switch itemType {
            case "reasoning":
                var a = ensurePendingAsst()
                var parts: [String] = []
                if let summary = item["summary"] as? [[String: Any]] {
                    for s in summary {
                        if let tx = s["text"] as? String, !tx.isEmpty { parts.append(tx) }
                    }
                }
                if let content = item["content"] as? [[String: Any]] {
                    for c in content {
                        if let tx = c["text"] as? String, !tx.isEmpty { parts.append(tx) }
                    }
                }
                let joined = parts.joined(separator: "\n")
                if !joined.isEmpty {
                    a.reasoning = a.reasoning.isEmpty ? joined : (a.reasoning + "\n" + joined)
                }
                pendingAsst = a

            case "function_call":
                var a = ensurePendingAsst()
                let cid = (item["call_id"] as? String) ?? (item["id"] as? String) ?? ""
                let name = (item["name"] as? String) ?? ""
                let args: String
                if let s = item["arguments"] as? String {
                    args = s
                } else if let obj = item["arguments"] {
                    args = LomModelStreamParser.serializeJSON(obj)
                } else {
                    args = "{}"
                }
                if !cid.isEmpty && !name.isEmpty { callIdToName[cid] = name }
                a.toolCalls.append(InternalApiToolCall(id: cid, name: name, argumentsJSON: args))
                pendingAsst = a

            case "custom_tool_call":
                var a = ensurePendingAsst()
                let cid = (item["call_id"] as? String) ?? (item["id"] as? String) ?? ""
                let name = (item["name"] as? String) ?? ""
                let rawIn = (item["input"] as? String) ?? ""
                let argsJSON = LomModelStreamParser.serializeJSON(["input": rawIn])
                if !cid.isEmpty && !name.isEmpty { callIdToName[cid] = name }
                a.toolCalls.append(InternalApiToolCall(id: cid, name: name, argumentsJSON: argsJSON))
                pendingAsst = a

            case "function_call_output", "custom_tool_call_output":
                flushPendingAsst()
                let cid = (item["call_id"] as? String) ?? ""
                let tname = callIdToName[cid] ?? ""
                var textOut = ""
                var extraImgs: [PreparedRGBImage] = []
                if let s = item["output"] as? String {
                    textOut = s
                } else if let arr = item["output"] as? [[String: Any]] {
                    var parts: [String] = []
                    for sub in arr {
                        let st = (sub["type"] as? String) ?? ""
                        if st == "input_text" || st == "output_text" || st == "text" {
                            if let tx = sub["text"] as? String { parts.append(tx) }
                        } else if st == "input_image" {
                            if let urlStr = sub["image_url"] as? String,
                               let img = Self.decodeDataURLImage(urlStr, arch: arch) {
                                extraImgs.append(img)
                            }
                        }
                    }
                    textOut = parts.joined(separator: "\n")
                }
                outMsgs.append(InternalApiMessage(role: "tool", content: textOut, toolName: tname, toolCallId: cid))
                if !extraImgs.isEmpty {
                    outMsgs.append(InternalApiMessage(role: "user", content: "[Attached image from tool \(tname)]", images: extraImgs))
                }

            case "message":
                let role = (item["role"] as? String) ?? "user"
                let (text, imgs) = Self.extractResponsesMessageParts(item["content"], arch: arch)
                if role == "assistant" {
                    var a = ensurePendingAsst()
                    if !text.isEmpty {
                        a.content = a.content.isEmpty ? text : (a.content + "\n" + text)
                    }
                    pendingAsst = a
                } else {
                    flushPendingAsst()
                    outMsgs.append(InternalApiMessage(role: role, content: text, images: imgs))
                }

            default:
                break
            }
        }
        flushPendingAsst()
        return (outMsgs, outTools)
    }

    private func parseOpenAIChatPayload(_ req: [String: Any], arch: String) -> ([InternalApiMessage], [LomToolSchemaInfo]) {
        var outMsgs: [InternalApiMessage] = []
        var outTools: [LomToolSchemaInfo] = []
        if let rawTools = req["tools"] as? [[String: Any]] {
            for t in rawTools {
                let fn = (t["function"] as? [String: Any]) ?? t
                guard let name = fn["name"] as? String, !name.isEmpty else { continue }
                let desc = (fn["description"] as? String) ?? ""
                let pjson = LomModelStreamParser.serializeJSON(fn["parameters"] ?? [:])
                outTools.append(LomToolSchemaInfo(name: name, description: desc, parametersJSON: pjson))
            }
        }
        var callIdToName: [String: String] = [:]
        if let rawMsgs = req["messages"] as? [[String: Any]] {
            for m in rawMsgs {
                let role = (m["role"] as? String) ?? "user"
                let (text, imgs) = Self.extractResponsesMessageParts(m["content"], arch: arch)
                var calls: [InternalApiToolCall] = []
                if let tcs = m["tool_calls"] as? [[String: Any]] {
                    for tc in tcs {
                        let fn = (tc["function"] as? [String: Any]) ?? tc
                        let cid = (tc["id"] as? String) ?? ""
                        let name = (fn["name"] as? String) ?? ""
                        let args = (fn["arguments"] as? String) ?? LomModelStreamParser.serializeJSON(fn["arguments"] ?? [:])
                        if !cid.isEmpty && !name.isEmpty { callIdToName[cid] = name }
                        calls.append(InternalApiToolCall(id: cid, name: name, argumentsJSON: args))
                    }
                }
                let tcid = (m["tool_call_id"] as? String) ?? ""
                var tname = (m["name"] as? String) ?? ""
                if tname.isEmpty && !tcid.isEmpty {
                    tname = callIdToName[tcid] ?? ""
                }
                let reasoning = (m["reasoning_content"] as? String) ?? (m["reasoning"] as? String) ?? ""
                outMsgs.append(InternalApiMessage(
                    role: role,
                    content: text,
                    reasoning: reasoning,
                    toolName: tname,
                    toolCallId: tcid,
                    toolCalls: calls,
                    images: imgs
                ))
            }
        }
        return (outMsgs, outTools)
    }

    private static func extractResponsesMessageParts(_ rawContent: Any?, arch: String) -> (String, [PreparedRGBImage]) {
        if let s = rawContent as? String { return (s, []) }
        guard let arr = rawContent as? [[String: Any]] else { return ("", []) }
        var texts: [String] = []
        var imgs: [PreparedRGBImage] = []
        for p in arr {
            let t = (p["type"] as? String) ?? ""
            if t == "text" || t == "input_text" || t == "output_text" {
                if let tx = p["text"] as? String { texts.append(tx) }
            } else if t == "input_image" || t == "image_url" {
                let urlStr: String?
                if let s = p["image_url"] as? String {
                    urlStr = s
                } else if let d = p["image_url"] as? [String: Any] {
                    urlStr = d["url"] as? String
                } else {
                    urlStr = nil
                }
                if let u = urlStr, let img = decodeDataURLImage(u, arch: arch) {
                    imgs.append(img)
                }
            }
        }
        return (texts.joined(separator: "\n"), imgs)
    }

    // MARK: - Image Base64 Decoding (Native Metal Vision inside Claude Code & Codex!)

    private static func decodeAnthropicImageBlock(_ block: [String: Any], arch: String) -> PreparedRGBImage? {
        guard let src = block["source"] as? [String: Any],
              (src["type"] as? String) == "base64",
              let b64 = src["data"] as? String,
              let data = Data(base64Encoded: b64, options: .ignoreUnknownCharacters) else {
            return nil
        }
        return decodeImageDataToRGB(data, arch: arch, keyTag: "anth_\(data.count)_\(b64.prefix(24))")
    }

    private static func decodeDataURLImage(_ urlStr: String, arch: String) -> PreparedRGBImage? {
        if urlStr.hasPrefix("data:"), let comma = urlStr.firstIndex(of: ",") {
            let b64 = String(urlStr[urlStr.index(after: comma)...])
            guard let data = Data(base64Encoded: b64, options: .ignoreUnknownCharacters) else { return nil }
            return decodeImageDataToRGB(data, arch: arch, keyTag: "durl_\(data.count)_\(b64.prefix(24))")
        }
        return nil
    }

    private static func decodeImageDataToRGB(_ data: Data, arch: String, keyTag: String) -> PreparedRGBImage? {
        guard let nsImg = NSImage(data: data),
              let cgImg = nsImg.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
            return nil
        }
        let maxPixels: Int32 = 0 // 0 => architecture backend default
        let w = cgImg.width
        let h = cgImg.height
        guard w > 0 && h > 0 else { return nil }

        let bytesPerRow = w * 4
        var rgba = [UInt8](repeating: 0, count: h * bytesPerRow)
        guard let cs = CGColorSpace(name: CGColorSpace.sRGB),
              let ctx = CGContext(
                  data: &rgba, width: w, height: h, bitsPerComponent: 8,
                  bytesPerRow: bytesPerRow, space: cs,
                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
              ) else {
            return nil
        }
        ctx.draw(cgImg, in: CGRect(x: 0, y: 0, width: w, height: h))

        var rgb = Data(count: w * h * 3)
        rgb.withUnsafeMutableBytes { outBuf in
            let dst = outBuf.bindMemory(to: UInt8.self)
            var s = 0, d = 0
            let n = w * h
            for _ in 0..<n {
                dst[d]     = rgba[s]
                dst[d + 1] = rgba[s + 1]
                dst[d + 2] = rgba[s + 2]
                s += 4
                d += 3
            }
        }
        return PreparedRGBImage(
            width: Int32(w),
            height: Int32(h),
            maxPixels: maxPixels,
            cacheKey: keyTag,
            rgbBytes: rgb
        )
    }

    // MARK: - Effort Resolution & Context Budget Compaction

    private func resolveAnthropicEffort(req: [String: Any], defaults: LomApiDefaults, arch: String) -> String {
        if let outCfg = req["output_config"] as? [String: Any], let eff = outCfg["effort"] as? String {
            return normalizeEffort(eff, arch: arch)
        }
        return normalizeEffort(defaults.reasoningEffort, arch: arch)
    }

    private func resolveOpenAIEffort(req: [String: Any], defaults: LomApiDefaults, arch: String) -> String {
        if let r = req["reasoning"] as? [String: Any], let eff = r["effort"] as? String {
            return normalizeEffort(eff, arch: arch)
        }
        return normalizeEffort(defaults.reasoningEffort, arch: arch)
    }

    private func resolveOpenAIChatEffort(req: [String: Any], defaults: LomApiDefaults, arch: String) -> String {
        if let eff = req["reasoning_effort"] as? String, !eff.isEmpty {
            return normalizeEffort(eff, arch: arch)
        }
        if let r = req["reasoning"] as? [String: Any], let eff = r["effort"] as? String, !eff.isEmpty {
            return normalizeEffort(eff, arch: arch)
        }
        return normalizeEffort(defaults.reasoningEffort, arch: arch)
    }

    private func normalizeEffort(_ raw: String, arch: String) -> String {
        let lower = raw.lowercased()
        if arch.caseInsensitiveCompare("muse_glimmer") == .orderedSame {
            switch lower {
            case "none", "off", "minimal", "low": return "low"
            case "medium", "med":                 return "medium"
            case "high":                          return "high"
            case "xhigh", "max":                  return "xhigh"
            default:                              return "high"
            }
        } else {
            switch lower {
            case "none", "off":           return "off"
            case "minimal", "low", "medium", "med": return "low"
            case "high":                  return "high"
            case "xhigh", "max":          return "xhigh"
            default:                      return "high"
            }
        }
    }

    private func compactMessagesToFit(
        messages: inout [InternalApiMessage],
        tools: [LomToolSchemaInfo],
        effort: String,
        maxSeq: Int,
        minReplyRoom: Int
    ) -> Int {
        var cnt = countTokensViaRunner(messages: messages, tools: tools, effort: effort)
        let targetBudget = max(512, maxSeq - minReplyRoom)
        if cnt <= targetBudget { return cnt }

        // Pass 1: truncate large older tool outputs (keeping the most recent 2 messages untouched)
        let safeEnd = max(0, messages.count - 2)
        for i in 0..<safeEnd where cnt > targetBudget {
            if messages[i].role == "tool" && messages[i].content.count > 1200 {
                let head = String(messages[i].content.prefix(500))
                let tail = String(messages[i].content.suffix(300))
                messages[i].content = "\(head)\n...[truncated \(messages[i].content.count - 800) chars for local context window]...\n\(tail)"
                cnt = countTokensViaRunner(messages: messages, tools: tools, effort: effort)
            }
        }
        if cnt <= targetBudget { return cnt }

        // Pass 2: trim older assistant reasoning blocks
        for i in 0..<safeEnd where cnt > targetBudget {
            if messages[i].role == "assistant" && !messages[i].reasoning.isEmpty {
                messages[i].reasoning = ""
                cnt = countTokensViaRunner(messages: messages, tools: tools, effort: effort)
            }
        }
        return cnt
    }

    // MARK: - C Bridge Helpers to LomSessionRunner

    private func withCBridgedPayload<R>(
        messages: [InternalApiMessage],
        tools: [LomToolSchemaInfo],
        body: (
            UnsafeBufferPointer<LomApiMessageC>,
            UnsafeBufferPointer<LomToolDefC>,
            UnsafeBufferPointer<LomAttachImageC>
        ) -> R
    ) -> R {
        var strAllocs: [UnsafeMutablePointer<CChar>] = []
        var tcBuffers: [UnsafeMutableBufferPointer<LomToolCallC>] = []
        var imgBuffers: [UnsafeMutablePointer<UInt8>] = []

        func dup(_ s: String) -> UnsafePointer<CChar> {
            let p = strdup(s)!
            strAllocs.append(p)
            return UnsafePointer(p)
        }
        func dupOpt(_ s: String) -> UnsafePointer<CChar>? {
            s.isEmpty ? nil : dup(s)
        }

        var cMsgs: [LomApiMessageC] = []
        cMsgs.reserveCapacity(messages.count)
        var cImgs: [LomAttachImageC] = []

        for (idx, m) in messages.enumerated() {
            var tcPtr: UnsafePointer<LomToolCallC>? = nil
            var tcCount: Int32 = 0
            if !m.toolCalls.isEmpty {
                let buf = UnsafeMutableBufferPointer<LomToolCallC>.allocate(capacity: m.toolCalls.count)
                for (j, tc) in m.toolCalls.enumerated() {
                    buf[j] = LomToolCallC(
                        id: dupOpt(tc.id),
                        name: dup(tc.name),
                        arguments_json: dup(tc.argumentsJSON)
                    )
                }
                tcBuffers.append(buf)
                tcPtr = UnsafePointer(buf.baseAddress)
                tcCount = Int32(m.toolCalls.count)
            }

            cMsgs.append(LomApiMessageC(
                role: dup(m.role),
                content: dup(m.content),
                reasoning_content: dupOpt(m.reasoning),
                tool_name: dupOpt(m.toolName),
                tool_call_id: dupOpt(m.toolCallId),
                tool_calls: tcPtr,
                n_tool_calls: tcCount,
                raw_tokens: nil,
                n_raw_tokens: 0,
                generated_think_off: 0
            ))

            for im in m.images {
                let nBytes = im.rgbBytes.count
                let dPtr = UnsafeMutablePointer<UInt8>.allocate(capacity: max(1, nBytes))
                im.rgbBytes.copyBytes(to: dPtr, count: nBytes)
                imgBuffers.append(dPtr)
                cImgs.append(LomAttachImageC(
                    message_index: Int32(idx),
                    rgb_data: dPtr,
                    width: im.width,
                    height: im.height,
                    max_pixels: im.maxPixels,
                    cache_key: dup(im.cacheKey)
                ))
            }
        }

        var cTools: [LomToolDefC] = []
        cTools.reserveCapacity(tools.count)
        for t in tools {
            cTools.append(LomToolDefC(
                name: dup(t.name),
                description: dupOpt(t.description),
                parameters_json: dupOpt(t.parametersJSON)
            ))
        }

        defer {
            for b in tcBuffers { b.deallocate() }
            for b in imgBuffers { b.deallocate() }
            for p in strAllocs { free(p) }
        }

        return cMsgs.withUnsafeBufferPointer { mBuf in
            cTools.withUnsafeBufferPointer { tBuf in
                cImgs.withUnsafeBufferPointer { iBuf in
                    body(mBuf, tBuf, iBuf)
                }
            }
        }
    }

    private func countTokensViaRunner(
        messages: [InternalApiMessage],
        tools: [LomToolSchemaInfo],
        effort: String
    ) -> Int {
        guard !messages.isEmpty else { return 0 }
        return withCBridgedPayload(messages: messages, tools: tools) { mBuf, tBuf, _ in
            effort.withCString { ePtr in
                let cnt = lom_runner_count_tokens(
                    runner,
                    mBuf.baseAddress, Int32(mBuf.count),
                    tBuf.isEmpty ? nil : tBuf.baseAddress, Int32(tBuf.count),
                    ePtr
                )
                return Int(cnt)
            }
        }
    }

    private final class TokenCallbackBox {
        let onToken: (Int32, String, Bool) -> Void
        init(_ onToken: @escaping (Int32, String, Bool) -> Void) {
            self.onToken = onToken
        }
    }

    private func runCompletionViaRunner(
        messages: [InternalApiMessage],
        tools: [LomToolSchemaInfo],
        defaults: LomApiDefaults,
        effort: String,
        maxNewTokens: Int32,
        onToken: @escaping (Int32, String, Bool) -> Void
    ) -> LomApiResultC {
        var genParams = LomGenParams()
        genParams.max_new_tokens    = maxNewTokens
        genParams.temperature       = defaults.temperature
        genParams.top_p             = defaults.topP
        genParams.top_k             = defaults.topK
        genParams.seed              = UInt64.random(in: 1...UInt64.max)
        genParams.mtp_k             = defaults.mtpK
        genParams.preserve_thinking = defaults.preserveThinking ? 1 : 0
        let effortBytes = Array(effort.utf8)
        withUnsafeMutableBytes(of: &genParams.reasoning_effort) { buf in
            buf.initializeMemory(as: UInt8.self, repeating: 0)
            for (i, b) in effortBytes.prefix(15).enumerated() { buf[i] = b }
        }

        let box = TokenCallbackBox(onToken)
        let boxPtr = Unmanaged.passUnretained(box).toOpaque()
        var outRes = LomApiResultC()

        let cCallback: LomApiTokenCallback = { tokenId, piecePtr, pieceLen, isSpecial, ctx in
            guard let ctx = ctx else { return }
            let b = Unmanaged<TokenCallbackBox>.fromOpaque(ctx).takeUnretainedValue()
            let piece: String
            if let p = piecePtr, pieceLen > 0 {
                piece = String(decoding: UnsafeBufferPointer(
                    start: UnsafeRawPointer(p).assumingMemoryBound(to: UInt8.self),
                    count: pieceLen
                ), as: UTF8.self)
            } else {
                piece = ""
            }
            b.onToken(tokenId, piece, isSpecial != 0)
        }

        withCBridgedPayload(messages: messages, tools: tools) { mBuf, tBuf, iBuf in
            withUnsafePointer(to: &genParams) { pPtr in
                _ = lom_runner_api_complete(
                    runner,
                    mBuf.baseAddress, Int32(mBuf.count),
                    tBuf.isEmpty ? nil : tBuf.baseAddress, Int32(tBuf.count),
                    iBuf.isEmpty ? nil : iBuf.baseAddress, Int32(iBuf.count),
                    pPtr,
                    cCallback,
                    boxPtr,
                    &outRes
                )
            }
        }
        return outRes
    }
}
