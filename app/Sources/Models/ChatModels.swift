import Foundation

enum ReasoningEffort: String, CaseIterable, Codable {
    case off   = "off"
    case low   = "low"
    case high  = "high"
    case xhigh = "xhigh"

    var displayName: String {
        switch self {
        case .off:   return "Off"
        case .low:   return "Low"
        case .high:  return "High"
        case .xhigh: return "XHigh"
        }
    }

    var segmentIndex: Int {
        switch self {
        case .off:   return 0
        case .low:   return 1
        case .high:  return 2
        case .xhigh: return 3
        }
    }

    static func fromSegment(_ idx: Int) -> ReasoningEffort {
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

    enum CodingKeys: String, CodingKey {
        case id, role, content, reasoning, timestamp, rawTokenIds, generatedThinkOff, metrics, attachments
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
        attachments: [ChatAttachment] = []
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
    }
}

struct ChatSession: Codable, Identifiable {
    var id: UUID = UUID()
    var title: String = "New Chat"
    var createdAt: Date = Date()
    var updatedAt: Date = Date()
    var messages: [ChatMessage] = []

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
    let path: String
    let sizeDescription: String
    let hasPleQ4: Bool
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
    var contextLength: Int32      = 16384
    var mtpK: Int32               = 0
    var preserveThinking: Bool    = true
    var systemPrompt: String      = ""
    var uiRefreshMode: UIRefreshMode = .zeroOverhead30Hz
    var warmWeightsOnLaunch: Bool = true

    private static let defaultsKey = "Qwen4MetalChat.AppSettings.v1"

    static func load() -> AppSettings {
        if let data = UserDefaults.standard.data(forKey: defaultsKey),
           let decoded = try? JSONDecoder().decode(AppSettings.self, from: data) {
            return decoded
        }
        var s = AppSettings()
        let models = ModelDiscovery.discoverModels()
        if let base = models.first(where: { !$0.isTuned }) ?? models.first {
            s.selectedModelPath = base.path
        }
        if let tok = ModelDiscovery.discoverTokenizerDir() {
            s.tokenizerPath = tok
        }
        return s
    }

    func save() {
        if let data = try? JSONEncoder().encode(self) {
            UserDefaults.standard.set(data, forKey: Self.defaultsKey)
        }
    }
}

enum ModelDiscovery {
    static let defaultModelsRoot = "/Users/shunta/Models"

    static func discoverModels(root: String = defaultModelsRoot) -> [DiscoveredModel] {
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(atPath: root) else { return [] }
        var result: [DiscoveredModel] = []
        for entry in entries.sorted() {
            let fullPath = (root as NSString).appendingPathComponent(entry)
            let manifestPath = (fullPath as NSString).appendingPathComponent("manifest.json")
            guard fm.fileExists(atPath: manifestPath),
                  let data = try? Data(contentsOf: URL(fileURLWithPath: manifestPath)),
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  (json["hc_up_interleaved"] as? Bool) == true,
                  let coreFile = json["core_file"] as? String else {
                continue
            }
            let corePath = (fullPath as NSString).appendingPathComponent(coreFile)
            guard fm.fileExists(atPath: corePath) else { continue }
            let hasPleQ4 = (json["ple_q4_file"] as? String).map {
                fm.fileExists(atPath: (fullPath as NSString).appendingPathComponent($0))
            } ?? false
            let coreBytes = (try? fm.attributesOfItem(atPath: corePath)[.size] as? UInt64) ?? 0
            let pleName = (json["ple_q4_file"] as? String) ?? (json["ple_file"] as? String) ?? ""
            let plePath = (fullPath as NSString).appendingPathComponent(pleName)
            let pleBytes = (try? fm.attributesOfItem(atPath: plePath)[.size] as? UInt64) ?? 0
            let totalGB = Double(coreBytes + pleBytes) / 1e9
            let isTuned = entry.localizedCaseInsensitiveContains("tuned")
            let friendlyName: String
            if entry == "Qwen4-35B-A3B-metal" {
                friendlyName = "Qwen4-35B-A3B (Base Q4)"
            } else if entry == "Qwen4-35B-A3B-metal-tuned" {
                friendlyName = "Qwen4-35B-A3B (Tuned Q4)"
            } else if entry == "Qwen4-35B-A3B-metal-tuned-v4" {
                friendlyName = "Qwen4-35B-A3B (Tuned v4 Q4)"
            } else {
                friendlyName = entry
            }
            result.append(DiscoveredModel(
                name: friendlyName,
                path: fullPath,
                sizeDescription: String(format: "%.1f GB", totalGB),
                hasPleQ4: hasPleQ4,
                isTuned: isTuned
            ))
        }
        // Prefer Base model first for general chat
        result.sort { a, b in
            if a.isTuned != b.isTuned { return !a.isTuned }
            return a.name < b.name
        }
        return result
    }

    static func discoverTokenizerDir(preferredModelDir: String? = nil) -> String? {
        let fm = FileManager.default
        var candidates: [String] = []
        if let p = preferredModelDir { candidates.append(p) }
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
        return nil
    }

    static func shaderPath() -> String {
        if let res = Bundle.main.path(forResource: "qwen4_kernels", ofType: "metal") {
            return res
        }
        let devPaths = [
            "/Users/shunta/Codes/qwen4-metal/engine/qwen4_kernels.metal",
            (FileManager.default.currentDirectoryPath as NSString).appendingPathComponent("engine/qwen4_kernels.metal")
        ]
        for p in devPaths where FileManager.default.fileExists(atPath: p) {
            return p
        }
        return devPaths[0]
    }

    static func shaderCacheDir() -> String {
        let base = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first!
        return base.appendingPathComponent("Qwen4MetalChat").path
    }
}

final class SessionStore {
    private let fileURL: URL

    init() {
        let appSup = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        let dir = appSup.appendingPathComponent("Qwen4MetalChat", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        self.fileURL = dir.appendingPathComponent("sessions.json")
    }

    func load() -> [ChatSession] {
        guard let data = try? Data(contentsOf: fileURL),
              let sessions = try? JSONDecoder().decode([ChatSession].self, from: data) else {
            return []
        }
        return sessions.sorted { $0.updatedAt > $1.updatedAt }
    }

    func save(_ sessions: [ChatSession]) {
        // Strip rawTokenIds when saving older sessions if huge, or keep them compactly (just ints, very small!)
        let encoder = JSONEncoder()
        if let data = try? encoder.encode(sessions) {
            try? data.write(to: fileURL, options: .atomic)
        }
    }
}
