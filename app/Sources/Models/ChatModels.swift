import Foundation

// Helper to safely decode fixed-size C char array fields imported as Swift tuples
func lomCString<T>(_ value: T) -> String {
    withUnsafeBytes(of: value) { raw in
        let bytes = raw.bindMemory(to: UInt8.self)
        let len = bytes.firstIndex(of: 0) ?? bytes.count
        return String(decoding: bytes.prefix(len), as: UTF8.self)
    }
}

enum ReasoningEffort: String, CaseIterable, Codable {
    case off    = "off"
    case low    = "low"
    case medium = "medium"
    case high   = "high"
    case xhigh  = "xhigh"

    var displayName: String {
        switch self {
        case .off:    return "Off"
        case .low:    return "Low"
        case .medium: return "Med"
        case .high:   return "High"
        case .xhigh:  return "XHigh"
        }
    }

    static func segmentLabels(forArch arch: String) -> [String] {
        if arch.caseInsensitiveCompare("muse_glimmer") == .orderedSame {
            return ["Low", "Med", "High", "XHigh"]
        }
        return ["Off", "Low", "High", "XHigh"]
    }

    static func segmentToolTip(forArch arch: String) -> String {
        if arch.caseInsensitiveCompare("muse_glimmer") == .orderedSame {
            return "Reasoning Strength (Low=8 / Med=32 / High=256 / XHigh=512)"
        }
        return "Reasoning Effort (Off / Low / High / XHigh)"
    }

    func segmentIndex(forArch arch: String) -> Int {
        if arch.caseInsensitiveCompare("muse_glimmer") == .orderedSame {
            switch self {
            case .off, .low: return 0
            case .medium:    return 1
            case .high:      return 2
            case .xhigh:     return 3
            }
        }
        switch self {
        case .off:          return 0
        case .low, .medium: return 1
        case .high:         return 2
        case .xhigh:        return 3
        }
    }

    static func fromSegment(_ idx: Int, forArch arch: String) -> ReasoningEffort {
        if arch.caseInsensitiveCompare("muse_glimmer") == .orderedSame {
            switch idx {
            case 0:  return .low
            case 1:  return .medium
            case 2:  return .high
            case 3:  return .xhigh
            default: return .high
            }
        }
        switch idx {
        case 1:  return .low
        case 2:  return .high
        case 3:  return .xhigh
        default: return .off
        }
    }
}

enum UIRefreshMode: String, CaseIterable, Codable {
    case maxSpeed15Hz     = "15hz"
    case zeroOverhead30Hz = "30hz"
    case smooth60Hz       = "60hz"

    var intervalSeconds: Double {
        switch self {
        case .maxSpeed15Hz:     return 1.0 / 15.0
        case .zeroOverhead30Hz: return 1.0 / 30.0
        case .smooth60Hz:       return 1.0 / 60.0
        }
    }

    var displayName: String {
        switch self {
        case .maxSpeed15Hz:     return "15 Hz (Max Speed)"
        case .zeroOverhead30Hz: return "30 Hz (Zero-Overhead)"
        case .smooth60Hz:       return "60 Hz (Silky)"
        }
    }
}

enum AgentHarness: String, CaseIterable, Codable {
    case direct     = "direct"
    case claudeCode = "claude"
    case codex      = "codex"
    case hermes     = "hermes"

    var displayName: String {
        switch self {
        case .direct:     return "Direct Chat"
        case .claudeCode: return "Claude Code"
        case .codex:      return "Codex"
        case .hermes:     return "Hermes Agent"
        }
    }

    var shortLabel: String {
        switch self {
        case .direct:     return "Direct"
        case .claudeCode: return "Claude Code"
        case .codex:      return "Codex"
        case .hermes:     return "Hermes"
        }
    }

    var symbolName: String {
        switch self {
        case .direct:     return "bolt.fill"
        case .claudeCode: return "terminal.fill"
        case .codex:      return "chevron.left.forwardslash.chevron.right"
        case .hermes:     return "sparkles"
        }
    }

    static func parseCLI(_ s: String) -> AgentHarness? {
        switch s.lowercased() {
        case "direct", "native", "chat":              return .direct
        case "claude", "claude-code", "cc":           return .claudeCode
        case "codex", "openai-codex":                 return .codex
        case "hermes", "hermes-agent", "nous-hermes": return .hermes
        default:                                      return nil
        }
    }
}

enum HermesToolsetPreset: String, CaseIterable, Codable {
    case compactCoding = "terminal,file"
    case fullCoding    = "coding"
    case filesOnly     = "file"
    case allDefault    = "default"

    var displayName: String {
        switch self {
        case .compactCoding: return "Terminal & Files (Recommended)"
        case .fullCoding:    return "Full Coding (Terminal, Files, Web)"
        case .filesOnly:     return "Files Only (No Terminal)"
        case .allDefault:    return "All Hermes Default Tools"
        }
    }

    var cliToolsetsArg: String? {
        self == .allDefault ? nil : rawValue
    }
}

enum ClaudePermissionMode: String, CaseIterable, Codable {
    case acceptEdits       = "acceptEdits"
    case bypassPermissions = "bypassPermissions"
    case plan              = "plan"
    case dontAsk           = "dontAsk"

    var displayName: String {
        switch self {
        case .acceptEdits:       return "Accept Edits (Recommended)"
        case .bypassPermissions: return "Bypass Permissions (Full)"
        case .plan:              return "Plan Only (Read-Only)"
        case .dontAsk:           return "Don't Ask (Deny Unapproved)"
        }
    }
}

enum CodexSandboxMode: String, CaseIterable, Codable {
    case workspaceWrite   = "workspace-write"
    case readOnly         = "read-only"
    case dangerFullAccess = "danger-full-access"

    var displayName: String {
        switch self {
        case .workspaceWrite:   return "Workspace Write (Recommended)"
        case .readOnly:         return "Read-Only"
        case .dangerFullAccess: return "Full Access (Unrestricted)"
        }
    }
}

struct ToolActivityItem: Codable, Identifiable, Equatable {
    enum Status: String, Codable {
        case running
        case completed
        case failed
    }

    var id: String
    var name: String
    var summary: String
    var inputDetail: String = ""
    var output: String = ""
    var status: Status = .running
}

struct MessageMetrics: Codable, Equatable {
    var wallTps: Double
    var gpuTps: Double
    var hostOverheadPct: Double
    var ttftMs: Double
    var prefillTps: Double
    var effBwGbs: Double
    var pctCeiling: Double
    var generatedTokens: Int
    var thinkingTokens: Int
    var thinkingSec: Double
    var cacheHitTokens: Int
    var prefilledTokens: Int
}

struct ChatAttachment: Codable, Identifiable, Equatable {
    enum Kind: String, Codable {
        case image
        case pdf
    }

    var id: UUID = UUID()
    var kind: Kind
    var fileName: String
    var storedPath: String
    var pixelWidth: Int = 0
    var pixelHeight: Int = 0
    var pageCount: Int = 1
    var estimatedVisionTokens: Int = 0

    var subtitleText: String {
        switch kind {
        case .image:
            if pixelWidth > 0 && pixelHeight > 0 {
                return "\(pixelWidth)×\(pixelHeight)"
            }
            return "Image"
        case .pdf:
            return pageCount == 1 ? "PDF · 1 page" : "PDF · \(pageCount) pages"
        }
    }
}

struct ChatMessage: Codable, Identifiable {
    enum Role: String, Codable {
        case system
        case user
        case assistant
    }

    var id: UUID = UUID()
    var role: Role
    var content: String
    var reasoning: String = ""
    var timestamp: Date = Date()
    var rawTokenIds: [Int32]? = nil
    var generatedThinkOff: Bool = true
    var metrics: MessageMetrics? = nil
    var attachments: [ChatAttachment] = []
    var toolActivities: [ToolActivityItem] = []
    var harness: AgentHarness? = nil

    enum CodingKeys: String, CodingKey {
        case id, role, content, reasoning, timestamp, rawTokenIds, generatedThinkOff, metrics, attachments, toolActivities, harness
    }

    init(
        id: UUID = UUID(),
        role: Role,
        content: String,
        reasoning: String = "",
        timestamp: Date = Date(),
        rawTokenIds: [Int32]? = nil,
        generatedThinkOff: Bool = true,
        metrics: MessageMetrics? = nil,
        attachments: [ChatAttachment] = [],
        toolActivities: [ToolActivityItem] = [],
        harness: AgentHarness? = nil
    ) {
        self.id = id
        self.role = role
        self.content = content
        self.reasoning = reasoning
        self.timestamp = timestamp
        self.rawTokenIds = rawTokenIds
        self.generatedThinkOff = generatedThinkOff
        self.metrics = metrics
        self.attachments = attachments
        self.toolActivities = toolActivities
        self.harness = harness
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.id = try c.decodeIfPresent(UUID.self, forKey: .id) ?? UUID()
        self.role = try c.decode(Role.self, forKey: .role)
        self.content = try c.decodeIfPresent(String.self, forKey: .content) ?? ""
        self.reasoning = try c.decodeIfPresent(String.self, forKey: .reasoning) ?? ""
        self.timestamp = try c.decodeIfPresent(Date.self, forKey: .timestamp) ?? Date()
        self.rawTokenIds = try c.decodeIfPresent([Int32].self, forKey: .rawTokenIds)
        self.generatedThinkOff = try c.decodeIfPresent(Bool.self, forKey: .generatedThinkOff) ?? true
        self.metrics = try c.decodeIfPresent(MessageMetrics.self, forKey: .metrics)
        self.attachments = try c.decodeIfPresent([ChatAttachment].self, forKey: .attachments) ?? []
        self.toolActivities = try c.decodeIfPresent([ToolActivityItem].self, forKey: .toolActivities) ?? []
        self.harness = try c.decodeIfPresent(AgentHarness.self, forKey: .harness)
    }
}

struct ChatSession: Codable, Identifiable {
    var id: UUID = UUID()
    var title: String = "New Chat"
    var createdAt: Date = Date()
    var updatedAt: Date = Date()
    var messages: [ChatMessage] = []
    var claudeSessionId: String? = nil
    var codexThreadId: String? = nil
    var hermesSessionId: String? = nil

    enum CodingKeys: String, CodingKey {
        case id, title, createdAt, updatedAt, messages, claudeSessionId, codexThreadId, hermesSessionId
    }

    init(
        id: UUID = UUID(),
        title: String = "New Chat",
        createdAt: Date = Date(),
        updatedAt: Date = Date(),
        messages: [ChatMessage] = [],
        claudeSessionId: String? = nil,
        codexThreadId: String? = nil,
        hermesSessionId: String? = nil
    ) {
        self.id = id
        self.title = title
        self.createdAt = createdAt
        self.updatedAt = updatedAt
        self.messages = messages
        self.claudeSessionId = claudeSessionId
        self.codexThreadId = codexThreadId
        self.hermesSessionId = hermesSessionId
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.id = try c.decodeIfPresent(UUID.self, forKey: .id) ?? UUID()
        self.title = try c.decodeIfPresent(String.self, forKey: .title) ?? "New Chat"
        self.createdAt = try c.decodeIfPresent(Date.self, forKey: .createdAt) ?? Date()
        self.updatedAt = try c.decodeIfPresent(Date.self, forKey: .updatedAt) ?? Date()
        self.messages = try c.decodeIfPresent([ChatMessage].self, forKey: .messages) ?? []
        self.claudeSessionId = try c.decodeIfPresent(String.self, forKey: .claudeSessionId)
        self.codexThreadId = try c.decodeIfPresent(String.self, forKey: .codexThreadId)
        self.hermesSessionId = try c.decodeIfPresent(String.self, forKey: .hermesSessionId)
    }

    var previewText: String {
        if let first = messages.first(where: { $0.role == .user }) {
            let trimmed = first.content.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty { return String(trimmed.prefix(80)) }
            if !first.attachments.isEmpty {
                let names = first.attachments.map(\.fileName).joined(separator: ", ")
                return "📎 " + String(names.prefix(74))
            }
            return "New Chat"
        }
        return "Empty conversation"
    }
}

struct DiscoveredModel: Equatable {
    let name: String
    let arch: String
    let archDisplayName: String
    let path: String
    let sizeDescription: String
    let hasVision: Bool
    let isTuned: Bool
}

struct AppSettings: Codable {
    var selectedModelPath: String = "/Users/shunta/Models/Qwen4-35B-A3B-metal"
    var tokenizerPath: String     = "/Users/shunta/Models/Qwen--Qwen4-35B-A3B"
    var reasoningEffort: ReasoningEffort = .off
    var temperature: Float        = 0.7
    var topP: Float               = 0.95
    var topK: Int32               = 20
    var maxNewTokens: Int32       = 2048
    var contextLength: Int32      = 1_048_576
    var mtpK: Int32               = -1   // speculative decoding: -1 = auto (when a draft model is loaded), 0 = off, 1..3 = level
    var preserveThinking: Bool    = true
    var systemPrompt: String      = ""
    var uiRefreshMode: UIRefreshMode = .zeroOverhead30Hz
    var warmWeightsOnLaunch: Bool = true
    var selectedHarness: AgentHarness = .direct
    var workspacePath: String     = FileManager.default.currentDirectoryPath
    var claudeCliPath: String     = ""
    var codexCliPath: String      = ""
    var hermesCliPath: String     = ""
    var claudePermissionMode: ClaudePermissionMode = .acceptEdits
    var codexSandboxMode: CodexSandboxMode = .workspaceWrite
    var hermesToolsetPreset: HermesToolsetPreset = .compactCoding
    var hermesYoloMode: Bool      = true

    enum CodingKeys: String, CodingKey {
        case selectedModelPath, tokenizerPath, reasoningEffort, temperature, topP, topK
        case maxNewTokens, contextLength, preserveThinking, systemPrompt, uiRefreshMode, warmWeightsOnLaunch
        case mtpK = "speculativeLevel"
        case selectedHarness, workspacePath, claudeCliPath, codexCliPath, hermesCliPath
        case claudePermissionMode, codexSandboxMode, hermesToolsetPreset, hermesYoloMode
    }

    private enum LegacyKeys: String, CodingKey { case mtpK }

    init() {}

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let d = AppSettings()
        selectedModelPath    = try c.decodeIfPresent(String.self, forKey: .selectedModelPath) ?? d.selectedModelPath
        tokenizerPath        = try c.decodeIfPresent(String.self, forKey: .tokenizerPath) ?? d.tokenizerPath
        reasoningEffort      = try c.decodeIfPresent(ReasoningEffort.self, forKey: .reasoningEffort) ?? d.reasoningEffort
        temperature          = try c.decodeIfPresent(Float.self, forKey: .temperature) ?? d.temperature
        topP                 = try c.decodeIfPresent(Float.self, forKey: .topP) ?? d.topP
        topK                 = try c.decodeIfPresent(Int32.self, forKey: .topK) ?? d.topK
        maxNewTokens         = try c.decodeIfPresent(Int32.self, forKey: .maxNewTokens) ?? d.maxNewTokens
        contextLength        = try c.decodeIfPresent(Int32.self, forKey: .contextLength) ?? d.contextLength
        // Settings written before "auto" existed stored 0 under "mtpK" whether or not the user had chosen "Off".
        let oldLevel         = try decoder.container(keyedBy: LegacyKeys.self).decodeIfPresent(Int32.self, forKey: .mtpK) ?? 0
        mtpK                 = try c.decodeIfPresent(Int32.self, forKey: .mtpK) ?? (oldLevel > 0 ? oldLevel : d.mtpK)
        preserveThinking     = try c.decodeIfPresent(Bool.self, forKey: .preserveThinking) ?? d.preserveThinking
        systemPrompt         = try c.decodeIfPresent(String.self, forKey: .systemPrompt) ?? d.systemPrompt
        uiRefreshMode        = try c.decodeIfPresent(UIRefreshMode.self, forKey: .uiRefreshMode) ?? d.uiRefreshMode
        warmWeightsOnLaunch  = try c.decodeIfPresent(Bool.self, forKey: .warmWeightsOnLaunch) ?? d.warmWeightsOnLaunch
        selectedHarness      = try c.decodeIfPresent(AgentHarness.self, forKey: .selectedHarness) ?? d.selectedHarness
        workspacePath        = try c.decodeIfPresent(String.self, forKey: .workspacePath) ?? d.workspacePath
        claudeCliPath        = try c.decodeIfPresent(String.self, forKey: .claudeCliPath) ?? d.claudeCliPath
        codexCliPath         = try c.decodeIfPresent(String.self, forKey: .codexCliPath) ?? d.codexCliPath
        hermesCliPath        = try c.decodeIfPresent(String.self, forKey: .hermesCliPath) ?? d.hermesCliPath
        claudePermissionMode = try c.decodeIfPresent(ClaudePermissionMode.self, forKey: .claudePermissionMode) ?? d.claudePermissionMode
        codexSandboxMode     = try c.decodeIfPresent(CodexSandboxMode.self, forKey: .codexSandboxMode) ?? d.codexSandboxMode
        hermesToolsetPreset  = try c.decodeIfPresent(HermesToolsetPreset.self, forKey: .hermesToolsetPreset) ?? d.hermesToolsetPreset
        hermesYoloMode       = try c.decodeIfPresent(Bool.self, forKey: .hermesYoloMode) ?? d.hermesYoloMode
    }

    private static let defaultsKey              = "LOM.AppSettings.v1"
    private static let legacyDefaultsKey        = "Qwen4MetalChat.AppSettings.v1"
    private static let migratedDynamic1MCtxKey  = "LOM.MigratedDynamic1MContext.v1"

    static func load() -> AppSettings {
        var settings: AppSettings?
        if let data = UserDefaults.standard.data(forKey: defaultsKey),
           let decoded = try? JSONDecoder().decode(AppSettings.self, from: data) {
            settings = decoded
        } else if let legacyData = UserDefaults.standard.data(forKey: legacyDefaultsKey),
                  let decoded = try? JSONDecoder().decode(AppSettings.self, from: legacyData) {
            // Seamlessly migrate settings from legacy Qwen4MetalChat key
            settings = decoded
            decoded.save()
        }

        let models = ModelDiscovery.discoverModels()
        var s = settings ?? AppSettings()
        // One-time upgrade for existing installs from old static 16K/32K cap to dynamic 1M context
        // (dynamic on-demand KV starts at 16K -> zero extra idle RAM!).
        if !UserDefaults.standard.bool(forKey: migratedDynamic1MCtxKey) {
            if s.contextLength == 16384 || s.contextLength == 32768 {
                s.contextLength = 1_048_576
                s.save()
            }
            UserDefaults.standard.set(true, forKey: migratedDynamic1MCtxKey)
        }
        var switchedToDefault = (settings == nil)
        if !FileManager.default.fileExists(atPath: s.selectedModelPath),
           let preferred = models.first(where: { !$0.isTuned }) ?? models.first {
            s.selectedModelPath = preferred.path
            switchedToDefault = true
        }
        let arch = ModelDiscovery.detectArch(at: s.selectedModelPath)
        if switchedToDefault, let a = arch {
            s.applyRecommendedDefaults(forArch: a)
        }
        if !FileManager.default.fileExists(atPath: s.tokenizerPath),
           let tok = ModelDiscovery.discoverTokenizerDir(forArch: arch, preferredModelDir: s.selectedModelPath) {
            s.tokenizerPath = tok
        }
        var wsIsDir: ObjCBool = false
        if s.workspacePath.isEmpty || s.workspacePath == "/" ||
           !FileManager.default.fileExists(atPath: s.workspacePath, isDirectory: &wsIsDir) || !wsIsDir.boolValue {
            let cwd = FileManager.default.currentDirectoryPath
            s.workspacePath = (cwd != "/" && !cwd.isEmpty) ? cwd : NSHomeDirectory()
        }
        return s
    }

    mutating func applyRecommendedDefaults(forArch arch: String) {
        if arch.caseInsensitiveCompare("muse_glimmer") == .orderedSame {
            // Official Muse-Glimmer-1.5-30B benchmark sampling defaults (zero score degradation!)
            temperature = 1.0
            topP = 0.95
            topK = 64
            if maxNewTokens < 4096 { maxNewTokens = 4096 }
            if reasoningEffort == .off { reasoningEffort = .high }
        } else if arch.caseInsensitiveCompare("qwen4") == .orderedSame {
            temperature = 0.7
            topP = 0.95
            topK = 20
            if reasoningEffort == .medium { reasoningEffort = .low }
        }
    }

    func save() {
        if let data = try? JSONEncoder().encode(self) {
            UserDefaults.standard.set(data, forKey: Self.defaultsKey)
        }
    }
}

enum ModelDiscovery {
    static let defaultModelsRoot = "/Users/shunta/Models"

    static func detectArch(at modelDir: String) -> String? {
        var buf = [CChar](repeating: 0, count: 32)
        let ok = modelDir.withCString { cPath in
            lom_detect_arch(cPath, &buf, Int32(buf.count))
        }
        guard ok != 0 else { return nil }
        let s = String(cString: buf)
        return s.isEmpty ? nil : s
    }

    static func archInfo(for arch: String) -> LomModelInfo? {
        var info = LomModelInfo()
        let ok = arch.withCString { lom_get_arch_info($0, &info) }
        return ok != 0 ? info : nil
    }

    static func discoverModels(root: String = defaultModelsRoot) -> [DiscoveredModel] {
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(atPath: root) else { return [] }
        var result: [DiscoveredModel] = []

        for entry in entries.sorted() {
            let fullPath = (root as NSString).appendingPathComponent(entry)
            let manifestPath = (fullPath as NSString).appendingPathComponent("manifest.json")
            guard fm.fileExists(atPath: manifestPath),
                  let arch = detectArch(at: fullPath) else {
                continue
            }

            // Sum weight file sizes & read optional model_name / quant_scheme from manifest.json
            var totalBytes: UInt64 = 0
            var manifestModelName: String? = nil
            var manifestQuantScheme: String? = nil
            if let data = try? Data(contentsOf: URL(fileURLWithPath: manifestPath)),
               let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                if let mn = json["model_name"] as? String, !mn.isEmpty { manifestModelName = mn }
                if let qs = json["quant_scheme"] as? String, !qs.isEmpty { manifestQuantScheme = qs }
                let fileKeys = ["core_file", "weights_file", "ple_q4_file", "ple_file"]
                var counted = Set<String>()
                for key in fileKeys {
                    if let fname = json[key] as? String, !fname.isEmpty, !counted.contains(fname) {
                        let fpath = (fullPath as NSString).appendingPathComponent(fname)
                        if let sz = (try? fm.attributesOfItem(atPath: fpath)[.size] as? UInt64) {
                            totalBytes += sz
                            counted.insert(fname)
                            if key == "ple_q4_file" { counted.insert((json["ple_file"] as? String) ?? "") }
                        }
                    }
                }
            }
            let totalGB = Double(totalBytes) / 1e9
            let isTuned = entry.localizedCaseInsensitiveContains("tuned") || entry.localizedCaseInsensitiveContains("abliterated")
            let hasVision = arch.withCString { aPtr in
                fullPath.withCString { pPtr in
                    lom_probe_vision_available(aPtr, pPtr) != 0
                }
            }
            let info = archInfo(for: arch)
            let archDisplay = info.map { lomCString($0.display_name) } ?? arch

            let quantTag: String? = {
                guard let qs = manifestQuantScheme?.lowercased() else { return nil }
                if qs.contains("q4") && qs.contains("q8") { return "Q4/Q8 Mixed" }
                if qs.contains("q4") { return "Q4 Ultra-Fast" }
                if qs.contains("q8") { return "Q8 Lossless" }
                return manifestQuantScheme
            }()

            let friendlyName: String
            if entry == "Qwen4-35B-A3B-metal" {
                friendlyName = "Qwen4-35B-A3B (Base Q4)"
            } else if entry == "Qwen4-35B-A3B-metal-tuned" {
                friendlyName = "Qwen4-35B-A3B (Tuned Q4)"
            } else if entry == "Qwen4-35B-A3B-metal-tuned-v4" {
                friendlyName = "Qwen4-35B-A3B (Tuned v4 Q4)"
            } else if entry == "Muse-Glimmer-1.5-30B-metal" {
                friendlyName = "Muse-Glimmer-1.5-30B (Q8 Lossless)"
            } else if entry == "Muse-Glimmer-1.5-30B-CHiPS-Abliterated-metal-q4" {
                friendlyName = "Muse-Glimmer-1.5-30B CHiPS-Abliterated (Q4)"
            } else if entry == "Muse-Glimmer-1.5-30B-CHiPS-Abliterated-metal" {
                friendlyName = "Muse-Glimmer-1.5-30B CHiPS-Abliterated (Q8)"
            } else if let mn = manifestModelName, let qt = quantTag {
                friendlyName = "\(mn) (\(qt))"
            } else if let mn = manifestModelName {
                friendlyName = mn
            } else {
                friendlyName = entry
            }

            result.append(DiscoveredModel(
                name: friendlyName,
                arch: arch,
                archDisplayName: archDisplay,
                path: fullPath,
                sizeDescription: totalGB > 0 ? String(format: "%.1f GB", totalGB) : "Metal",
                hasVision: hasVision,
                isTuned: isTuned
            ))
        }

        // Prefer Base models first, then alphabetical
        result.sort { a, b in
            if a.arch != b.arch { return a.arch < b.arch }
            if a.isTuned != b.isTuned { return !a.isTuned }
            return a.name < b.name
        }
        return result
    }

    static func discoverTokenizerDir(forArch arch: String? = nil, preferredModelDir: String? = nil) -> String? {
        let fm = FileManager.default
        let resolvedArch = arch ?? preferredModelDir.flatMap { detectArch(at: $0) } ?? "qwen4"

        var candidates: [String] = []
        if let p = preferredModelDir { candidates.append(p) }

        if resolvedArch.caseInsensitiveCompare("qwen4") == .orderedSame {
            candidates.append("/Users/shunta/Models/Qwen--Qwen4-35B-A3B")
            if let entries = try? fm.contentsOfDirectory(atPath: defaultModelsRoot) {
                for e in entries where e.localizedCaseInsensitiveContains("Qwen4") {
                    candidates.append((defaultModelsRoot as NSString).appendingPathComponent(e))
                }
            }
            for dir in candidates {
                let tik = (dir as NSString).appendingPathComponent("tiktoken.model")
                let cfg = (dir as NSString).appendingPathComponent("tokenizer_config.json")
                if fm.fileExists(atPath: tik) && fm.fileExists(atPath: cfg) {
                    return dir
                }
            }
        } else if resolvedArch.caseInsensitiveCompare("muse_glimmer") == .orderedSame {
            candidates.append("/Users/shunta/Models/meta-models--Muse-Glimmer-1.5-30B")
            if let entries = try? fm.contentsOfDirectory(atPath: defaultModelsRoot) {
                for e in entries where e.localizedCaseInsensitiveContains("Muse-Glimmer") {
                    candidates.append((defaultModelsRoot as NSString).appendingPathComponent(e))
                }
            }
            for dir in candidates {
                let tj = (dir as NSString).appendingPathComponent("tokenizer.json")
                if fm.fileExists(atPath: tj) {
                    return dir
                }
            }
        } else {
            // Generic fallback for future LOM architectures (tokenizer.json / tokenizer.model / tiktoken.model)
            for dir in candidates {
                for fname in ["tokenizer.json", "tokenizer.model", "tiktoken.model"] {
                    if fm.fileExists(atPath: (dir as NSString).appendingPathComponent(fname)) {
                        return dir
                    }
                }
            }
        }
        return nil
    }

    static func shaderPath(forArch arch: String? = nil) -> String {
        let resolvedArch = (arch?.isEmpty == false) ? arch! : "qwen4"
        var shaderFile = "\(resolvedArch)_kernels.metal"
        if let info = archInfo(for: resolvedArch) {
            let defShader = lomCString(info.default_shader)
            if !defShader.isEmpty { shaderFile = defShader }
        }
        let stem = (shaderFile as NSString).deletingPathExtension
        let ext  = (shaderFile as NSString).pathExtension

        if let res = Bundle.main.path(forResource: stem, ofType: ext.isEmpty ? "metal" : ext) {
            return res
        }
        let cwd = FileManager.default.currentDirectoryPath as NSString
        let devPaths = [
            cwd.appendingPathComponent("engine/\(resolvedArch)/\(shaderFile)"),
            "/Users/shunta/Codes/lom/engine/\(resolvedArch)/\(shaderFile)"
        ]
        for p in devPaths where FileManager.default.fileExists(atPath: p) {
            return p
        }
        return devPaths[0]
    }

    static func shaderCacheDir() -> String {
        let base = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first!
        return base.appendingPathComponent("LOM").path
    }
}

final class SessionStore {
    private let fileURL: URL

    init() {
        let fm = FileManager.default
        let appSup = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        let dir = appSup.appendingPathComponent("LOM", isDirectory: true)
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        let target = dir.appendingPathComponent("sessions.json")

        // One-time seamless migration from legacy Qwen4MetalChat storage
        if !fm.fileExists(atPath: target.path) {
            let legacy = appSup
                .appendingPathComponent("Qwen4MetalChat", isDirectory: true)
                .appendingPathComponent("sessions.json")
            if fm.fileExists(atPath: legacy.path) {
                try? fm.copyItem(at: legacy, to: target)
            }
        }
        self.fileURL = target
    }

    func load() -> [ChatSession] {
        guard let data = try? Data(contentsOf: fileURL),
              let sessions = try? JSONDecoder().decode([ChatSession].self, from: data) else {
            return []
        }
        return sessions.sorted { $0.updatedAt > $1.updatedAt }
    }

    func save(_ sessions: [ChatSession]) {
        let encoder = JSONEncoder()
        if let data = try? encoder.encode(sessions) {
            try? data.write(to: fileURL, options: .atomic)
        }
    }
}
