import Foundation

// ============================================================================
// LOM — Native Multi-Architecture Tool-Call & Reasoning Stream Parser
// Supports:
//   - Muse-Glimmer-1.5 channel framing (`to=self`, `to=commentary`, `to=user`,
//     `to=<tool_name>` + `<atem:function_calls>...</atem:function_calls>`)
//   - Qwen4 XML tool calling (`<think>...</think>` +
//     `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>\n</tool_call>`)
//   - Schema-aware JSON parameter coercion so string arguments never accidentally
//     turn into numbers/booleans and numeric/boolean/array/object arguments
//     always satisfy strict Claude Code & Codex JSON Schema validation.
// ============================================================================

struct LomToolSchemaInfo {
    let name: String
    let description: String
    let parametersJSON: String
    let propertyTypes: [String: Set<String>] // paramName -> {"string", "integer", "number", "boolean", "array", "object", "null"}
    let isCustomTool: Bool                   // true for OpenAI Responses `type: "custom"` tools (e.g. apply_patch)

    init(name: String, description: String, parametersJSON: String, isCustomTool: Bool = false) {
        self.name = name
        self.description = description
        self.parametersJSON = parametersJSON
        self.isCustomTool = isCustomTool
        self.propertyTypes = Self.extractPropertyTypes(from: parametersJSON)
    }

    private static func extractPropertyTypes(from jsonStr: String) -> [String: Set<String>] {
        guard let data = jsonStr.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let props = obj["properties"] as? [String: Any] else {
            return [:]
        }
        var map: [String: Set<String>] = [:]
        for (k, rawSpec) in props {
            guard let spec = rawSpec as? [String: Any] else { continue }
            var types = Set<String>()
            if let t = spec["type"] as? String {
                types.insert(t.lowercased())
            } else if let arr = spec["type"] as? [String] {
                for t in arr { types.insert(t.lowercased()) }
            }
            if let anyOf = spec["anyOf"] as? [[String: Any]] {
                for sub in anyOf {
                    if let t = sub["type"] as? String { types.insert(t.lowercased()) }
                }
            }
            if let oneOf = spec["oneOf"] as? [[String: Any]] {
                for sub in oneOf {
                    if let t = sub["type"] as? String { types.insert(t.lowercased()) }
                }
            }
            if !types.isEmpty { map[k] = types }
        }
        return map
    }
}

struct LomParsedToolCall {
    let id: String
    let name: String
    let arguments: [String: Any]
    let argumentsJSON: String
    let isCustomTool: Bool
    let customInput: String?
}

final class LomModelStreamParser {
    private let isMuseGlimmer: Bool
    private let eomId: Int32
    private let imStartId: Int32
    private let messageId: Int32
    private let thinkStartId: Int32
    private let thinkEndId: Int32
    private let toolCallOpenId: Int32
    private let toolCallCloseId: Int32
    private let toolSchemasByName: [String: LomToolSchemaInfo]
    private let idPrefix: String
    private var nextCallSeq: Int = 0

    // Callbacks fired synchronously on token arrival
    var onThinkingDelta: ((String) -> Void)?
    var onTextDelta: ((String) -> Void)?
    var onToolCall: ((LomParsedToolCall) -> Void)?

    // Accumulated finalized results
    private(set) var fullThinking: String = ""
    private(set) var fullText: String = ""
    private(set) var toolCalls: [LomParsedToolCall] = []

    // Muse-Glimmer channel state
    private enum MGState {
        case header
        case thinking
        case text
        case toolBody(recipient: String)
    }
    private var mgState: MGState = .header
    private var mgHeaderBuf: String = ""
    private var mgTextHoldBuf: String = ""
    private var mgToolBodyBuf: String = ""
    private var mgHasEmittedTextBlock: Bool = false

    // Qwen4 state
    private enum Q4State {
        case thinking
        case text
        case toolBody
    }
    private var q4State: Q4State
    private var q4TextHoldBuf: String = ""
    private var q4ToolBodyBuf: String = ""

    init(
        meta: LomRunnerModelMeta,
        startsInThinking: Bool,
        tools: [LomToolSchemaInfo],
        idPrefix: String = "toolu_"
    ) {
        self.isMuseGlimmer = (meta.eom_id >= 0 && meta.message_id >= 0)
        self.eomId = meta.eom_id
        self.imStartId = meta.im_start_id
        self.messageId = meta.message_id
        self.thinkStartId = meta.think_start_id
        self.thinkEndId = meta.think_end_id
        self.toolCallOpenId = meta.tool_call_open_id
        self.toolCallCloseId = meta.tool_call_close_id
        self.idPrefix = idPrefix
        var byName: [String: LomToolSchemaInfo] = [:]
        for t in tools { byName[t.name] = t }
        self.toolSchemasByName = byName
        self.q4State = startsInThinking ? .thinking : .text
    }

    func feed(tokenId: Int32, piece: String, isSpecial: Bool) {
        if isMuseGlimmer {
            feedMuseGlimmer(tokenId: tokenId, piece: piece, isSpecial: isSpecial)
        } else {
            feedQwen4(tokenId: tokenId, piece: piece, isSpecial: isSpecial)
        }
    }

    func finish() {
        if isMuseGlimmer {
            switch mgState {
            case .header:
                // Safety: if non-channel text accumulated without ever seeing <|message|>, emit it
                if !mgHeaderBuf.isEmpty && !mgHeaderBuf.contains("to=") {
                    emitText(mgHeaderBuf)
                }
                mgHeaderBuf.removeAll()
            case .thinking:
                break
            case .text:
                flushMuseGlimmerTextHold(final: true)
            case .toolBody(let recipient):
                finalizeMuseGlimmerToolBody(recipient: recipient)
            }
            mgState = .header
        } else {
            switch q4State {
            case .thinking:
                break
            case .text:
                flushQwen4TextHold(final: true)
            case .toolBody:
                finalizeQwen4ToolBody()
            }
        }
    }

    // MARK: - Muse-Glimmer-1.5 Channel Framing + ATEM Parser

    private func feedMuseGlimmer(tokenId: Int32, piece: String, isSpecial: Bool) {
        if isSpecial && (tokenId == eomId || tokenId == imStartId) {
            // Close active channel block cleanly
            switch mgState {
            case .text:
                flushMuseGlimmerTextHold(final: true)
            case .toolBody(let recipient):
                finalizeMuseGlimmerToolBody(recipient: recipient)
            case .header, .thinking:
                break
            }
            mgState = .header
            mgHeaderBuf.removeAll()
            return
        }

        switch mgState {
        case .header:
            if isSpecial && tokenId == messageId {
                let recipient = Self.extractMuseRecipient(from: mgHeaderBuf)
                mgHeaderBuf.removeAll()
                if recipient == "self" {
                    mgState = .thinking
                } else if recipient == "user" || recipient == "commentary" || recipient.isEmpty {
                    mgState = .text
                    mgTextHoldBuf.removeAll()
                } else {
                    mgState = .toolBody(recipient: recipient)
                    mgToolBodyBuf.removeAll()
                }
            } else if !isSpecial {
                mgHeaderBuf.append(piece)
                if mgHeaderBuf.count >= 120 {
                    // Safety fallback if generation bypassed channel framing
                    let fallback = mgHeaderBuf
                    mgHeaderBuf.removeAll()
                    mgState = .text
                    emitText(fallback)
                }
            }

        case .thinking:
            if !isSpecial && !piece.isEmpty {
                emitThinking(piece)
            }

        case .text:
            if !isSpecial && !piece.isEmpty {
                mgTextHoldBuf.append(piece)
                flushMuseGlimmerTextHold(final: false)
            }

        case .toolBody:
            if !isSpecial && !piece.isEmpty {
                mgToolBodyBuf.append(piece)
            }
        }
    }

    private static func extractMuseRecipient(from header: String) -> String {
        if let range = header.range(of: "to=") {
            let after = header[range.upperBound...]
            return after.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return header.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func flushMuseGlimmerTextHold(final: Bool) {
        guard !mgTextHoldBuf.isEmpty else { return }

        // If the model accidentally emitted an inline <atem:function_calls> inside commentary/user text, parse it!
        if let openRange = mgTextHoldBuf.range(of: "<atem:function_calls>") {
            let before = String(mgTextHoldBuf[..<openRange.lowerBound])
            if !before.isEmpty { emitText(before) }
            let rest = String(mgTextHoldBuf[openRange.lowerBound...])
            if let closeRange = rest.range(of: "</atem:function_calls>") {
                let block = String(rest[..<closeRange.upperBound])
                let after = String(rest[closeRange.upperBound...])
                parseAndEmitATEMBlock(block, fallbackName: nil)
                mgTextHoldBuf = after
                if final && !mgTextHoldBuf.isEmpty {
                    emitText(mgTextHoldBuf)
                    mgTextHoldBuf.removeAll()
                }
            } else if final {
                parseAndEmitATEMBlock(rest, fallbackName: nil)
                mgTextHoldBuf.removeAll()
            } else {
                mgTextHoldBuf = rest
            }
            return
        }

        if final {
            emitText(mgTextHoldBuf)
            mgTextHoldBuf.removeAll()
            mgHasEmittedTextBlock = true
            return
        }

        // Hold back only a short trailing prefix of "<atem:function_calls>" (at most 20 chars)
        let holdLen = Self.trailingPrefixOverlap(mgTextHoldBuf, target: "<atem:function_calls>")
        if mgTextHoldBuf.count > holdLen {
            let splitIdx = mgTextHoldBuf.index(mgTextHoldBuf.endIndex, offsetBy: -holdLen)
            let safe = String(mgTextHoldBuf[..<splitIdx])
            mgTextHoldBuf = String(mgTextHoldBuf[splitIdx...])
            if !safe.isEmpty { emitText(safe) }
        }
    }

    private func finalizeMuseGlimmerToolBody(recipient: String) {
        let body = mgToolBodyBuf
        mgToolBodyBuf.removeAll()
        let trimmed = body.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }

        let beforeCount = toolCalls.count
        parseAndEmitATEMBlock(body, fallbackName: recipient)
        if toolCalls.count > beforeCount { return }

        // Fallback 1: model emitted raw JSON arguments directly in `to=<ToolName>` body
        if let jsonData = trimmed.data(using: .utf8),
           let dict = try? JSONSerialization.jsonObject(with: jsonData) as? [String: Any] {
            let coerced = coerceArguments(dict, forTool: recipient)
            emitToolCall(name: recipient, arguments: coerced)
            return
        }

        // Fallback 2: if recipient is a registered custom tool (e.g. apply_patch), pass raw body as input
        if let schema = toolSchemasByName[recipient], schema.isCustomTool {
            emitToolCall(name: recipient, arguments: ["input": body])
            return
        }

        // Fallback 3: unrecognized channel that wasn't a tool -> surface as text so nothing is lost
        if toolSchemasByName[recipient] == nil {
            emitText(body)
        }
    }

    private func parseAndEmitATEMBlock(_ text: String, fallbackName: String?) {
        let ns = text as NSString
        // Match each <atem:invoke name="...">...</atem:invoke> (also tolerate missing closing tag on truncation)
        let invokePattern = #"<atem:invoke\s+name="([^"]+)">([\s\S]*?)(?:</atem:invoke>|$)"#
        guard let invokeRx = try? NSRegularExpression(pattern: invokePattern, options: []) else { return }
        let matches = invokeRx.matches(in: text, options: [], range: NSRange(location: 0, length: ns.length))
        guard !matches.isEmpty else { return }

        let paramPattern = #"<atem:parameter\s+name="([^"]+)">([\s\S]*?)</atem:parameter>"#
        let paramRx = try? NSRegularExpression(pattern: paramPattern, options: [])

        for m in matches {
            let rawName = ns.substring(with: m.range(at: 1))
            let fnName = Self.unescapeXMLAttr(rawName).trimmingCharacters(in: .whitespacesAndNewlines)
            let resolvedName = fnName.isEmpty ? (fallbackName ?? "") : fnName
            guard !resolvedName.isEmpty else { continue }

            let bodyStr = ns.substring(with: m.range(at: 2))
            let bodyNS = bodyStr as NSString
            var rawParams: [String: String] = [:]
            if let prx = paramRx {
                let pMatches = prx.matches(in: bodyStr, options: [], range: NSRange(location: 0, length: bodyNS.length))
                for pm in pMatches {
                    let key = Self.unescapeXMLAttr(bodyNS.substring(with: pm.range(at: 1)))
                    let val = bodyNS.substring(with: pm.range(at: 2))
                    rawParams[key] = val
                }
            }
            let coerced = coerceStringParams(rawParams, forTool: resolvedName)
            emitToolCall(name: resolvedName, arguments: coerced)
        }
    }

    // MARK: - Qwen4 XML Tool-Call Parser

    private func feedQwen4(tokenId: Int32, piece: String, isSpecial: Bool) {
        if isSpecial {
            if thinkStartId >= 0 && tokenId == thinkStartId {
                q4State = .thinking
                return
            }
            if thinkEndId >= 0 && tokenId == thinkEndId {
                q4State = .text
                return
            }
            if toolCallOpenId >= 0 && tokenId == toolCallOpenId {
                if q4State == .text { flushQwen4TextHold(final: true) }
                q4State = .toolBody
                q4ToolBodyBuf.removeAll()
                return
            }
            if toolCallCloseId >= 0 && tokenId == toolCallCloseId {
                if q4State == .toolBody { finalizeQwen4ToolBody() }
                q4State = .text
                return
            }
            return
        }

        switch q4State {
        case .thinking:
            if !piece.isEmpty { emitThinking(piece) }
        case .text:
            if !piece.isEmpty {
                q4TextHoldBuf.append(piece)
                flushQwen4TextHold(final: false)
            }
        case .toolBody:
            if !piece.isEmpty { q4ToolBodyBuf.append(piece) }
        }
    }

    private func flushQwen4TextHold(final: Bool) {
        guard !q4TextHoldBuf.isEmpty else { return }

        // Handle literal "<tool_call>...</tool_call>" fallback if emitted as plain text
        if let openRange = q4TextHoldBuf.range(of: "<tool_call>") {
            let before = String(q4TextHoldBuf[..<openRange.lowerBound])
            if !before.isEmpty { emitText(before) }
            let rest = String(q4TextHoldBuf[openRange.upperBound...])
            if let closeRange = rest.range(of: "</tool_call>") {
                q4ToolBodyBuf = String(rest[..<closeRange.lowerBound])
                finalizeQwen4ToolBody()
                q4TextHoldBuf = String(rest[closeRange.upperBound...])
                if final && !q4TextHoldBuf.isEmpty {
                    emitText(q4TextHoldBuf)
                    q4TextHoldBuf.removeAll()
                }
            } else if final {
                q4ToolBodyBuf = rest
                finalizeQwen4ToolBody()
                q4TextHoldBuf.removeAll()
            } else {
                q4TextHoldBuf = "<tool_call>" + rest
            }
            return
        }

        if final {
            emitText(q4TextHoldBuf)
            q4TextHoldBuf.removeAll()
            return
        }

        let holdLen = Self.trailingPrefixOverlap(q4TextHoldBuf, target: "<tool_call>")
        if q4TextHoldBuf.count > holdLen {
            let splitIdx = q4TextHoldBuf.index(q4TextHoldBuf.endIndex, offsetBy: -holdLen)
            let safe = String(q4TextHoldBuf[..<splitIdx])
            q4TextHoldBuf = String(q4TextHoldBuf[splitIdx...])
            if !safe.isEmpty { emitText(safe) }
        }
    }

    private func finalizeQwen4ToolBody() {
        let body = q4ToolBodyBuf
        q4ToolBodyBuf.removeAll()
        let trimmed = body.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }

        // Official Qwen4 format (encoding_qwen4.py lines 720-740):
        // <function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>
        let fnPattern = #"<function=([^>\r\n]+)>\r?\n([\s\S]*?)(?:</function>|$)"#
        if let fnRx = try? NSRegularExpression(pattern: fnPattern, options: []) {
            let ns = body as NSString
            if let m = fnRx.firstMatch(in: body, options: [], range: NSRange(location: 0, length: ns.length)) {
                let fnName = ns.substring(with: m.range(at: 1)).trimmingCharacters(in: .whitespacesAndNewlines)
                let inner = ns.substring(with: m.range(at: 2))
                let innerNS = inner as NSString
                let paramPattern = #"(?:^|\r?\n)<parameter=([^>\r\n]+)>\r?\n([\s\S]*?)\r?\n</parameter>"#
                var rawParams: [String: String] = [:]
                if let prx = try? NSRegularExpression(pattern: paramPattern, options: []) {
                    let pMatches = prx.matches(in: inner, options: [], range: NSRange(location: 0, length: innerNS.length))
                    for pm in pMatches {
                        let key = innerNS.substring(with: pm.range(at: 1))
                        let val = innerNS.substring(with: pm.range(at: 2))
                        rawParams[key] = val
                    }
                }
                if !fnName.isEmpty {
                    let coerced = coerceStringParams(rawParams, forTool: fnName)
                    emitToolCall(name: fnName, arguments: coerced)
                    return
                }
            }
        }

        // Fallback: JSON tool call {"name": "...", "arguments": {...}}
        if let data = trimmed.data(using: .utf8),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let fnName = obj["name"] as? String {
            let args: [String: Any]
            if let d = obj["arguments"] as? [String: Any] {
                args = coerceArguments(d, forTool: fnName)
            } else if let s = obj["arguments"] as? String,
                      let sd = s.data(using: .utf8),
                      let d = try? JSONSerialization.jsonObject(with: sd) as? [String: Any] {
                args = coerceArguments(d, forTool: fnName)
            } else {
                args = [:]
            }
            emitToolCall(name: fnName, arguments: args)
        }
    }

    // MARK: - Emission & Schema-Aware Coercion

    private func emitThinking(_ delta: String) {
        fullThinking.append(delta)
        onThinkingDelta?(delta)
    }

    private func emitText(_ delta: String) {
        fullText.append(delta)
        onTextDelta?(delta)
    }

    private func emitToolCall(name: String, arguments: [String: Any]) {
        nextCallSeq += 1
        let shortRand = UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(12)
        let callId = "\(idPrefix)\(shortRand)_\(nextCallSeq)"
        let schema = toolSchemasByName[name]
        let isCustom = schema?.isCustomTool ?? false
        let customIn: String? = isCustom ? (arguments["input"] as? String ?? Self.serializeJSON(arguments)) : nil
        let argsJSON = Self.serializeJSON(arguments)

        let tc = LomParsedToolCall(
            id: callId,
            name: name,
            arguments: arguments,
            argumentsJSON: argsJSON,
            isCustomTool: isCustom,
            customInput: customIn
        )
        toolCalls.append(tc)
        onToolCall?(tc)
    }

    private func coerceStringParams(_ rawParams: [String: String], forTool toolName: String) -> [String: Any] {
        let propTypes = toolSchemasByName[toolName]?.propertyTypes ?? [:]
        var out: [String: Any] = [:]
        for (k, rawVal) in rawParams {
            out[k] = Self.coerceValue(rawVal, expectedTypes: propTypes[k])
        }
        return out
    }

    private func coerceArguments(_ dict: [String: Any], forTool toolName: String) -> [String: Any] {
        let propTypes = toolSchemasByName[toolName]?.propertyTypes ?? [:]
        var out: [String: Any] = [:]
        for (k, v) in dict {
            if let s = v as? String, let types = propTypes[k], !types.contains("string") {
                out[k] = Self.coerceValue(s, expectedTypes: types)
            } else {
                out[k] = v
            }
        }
        return out
    }

    static func coerceValue(_ rawVal: String, expectedTypes: Set<String>?) -> Any {
        let trimmed = rawVal.trimmingCharacters(in: .whitespacesAndNewlines)

        if let types = expectedTypes, !types.isEmpty {
            // Explicit null
            if types.contains("null") && trimmed == "null" {
                return NSNull()
            }
            // If schema accepts ONLY string (or string+null) -> NEVER coerce to number/bool/json!
            let nonNull = types.subtracting(["null"])
            if nonNull == ["string"] {
                return rawVal
            }
            if nonNull.contains("boolean") {
                if trimmed.caseInsensitiveCompare("true") == .orderedSame { return true }
                if trimmed.caseInsensitiveCompare("false") == .orderedSame { return false }
            }
            if nonNull.contains("integer") {
                if let iv = Int64(trimmed) { return iv }
                if let dv = Double(trimmed) { return Int64(dv) }
            }
            if nonNull.contains("number") {
                if let iv = Int64(trimmed) { return iv }
                if let dv = Double(trimmed) { return dv }
            }
            if nonNull.contains("array") || nonNull.contains("object") {
                if let data = trimmed.data(using: .utf8),
                   let parsed = try? JSONSerialization.jsonObject(with: data, options: [.fragmentsAllowed]) {
                    return parsed
                }
            }
            if nonNull.contains("string") {
                return rawVal
            }
        }

        // Untyped fallback: parse structured JSON values, keep plain strings verbatim
        if trimmed == "true" { return true }
        if trimmed == "false" { return false }
        if trimmed == "null" { return NSNull() }
        if let iv = Int64(trimmed), String(iv) == trimmed { return iv }
        if (trimmed.hasPrefix("{") && trimmed.hasSuffix("}")) ||
           (trimmed.hasPrefix("[") && trimmed.hasSuffix("]")) {
            if let data = trimmed.data(using: .utf8),
               let parsed = try? JSONSerialization.jsonObject(with: data, options: []) {
                return parsed
            }
        }
        return rawVal
    }

    static func serializeJSON(_ obj: Any) -> String {
        guard JSONSerialization.isValidJSONObject(obj),
              let data = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]),
              let str = String(data: data, encoding: .utf8) else {
            return "{}"
        }
        return str
    }

    private static func unescapeXMLAttr(_ s: String) -> String {
        s.replacingOccurrences(of: "&quot;", with: "\"")
         .replacingOccurrences(of: "&#39;", with: "'")
         .replacingOccurrences(of: "&lt;", with: "<")
         .replacingOccurrences(of: "&gt;", with: ">")
         .replacingOccurrences(of: "&amp;", with: "&")
    }

    private static func trailingPrefixOverlap(_ text: String, target: String) -> Int {
        let maxCheck = min(text.count, target.count - 1)
        guard maxCheck > 0 else { return 0 }
        for len in stride(from: maxCheck, through: 1, by: -1) {
            if text.hasSuffix(String(target.prefix(len))) {
                return len
            }
        }
        return 0
    }
}
