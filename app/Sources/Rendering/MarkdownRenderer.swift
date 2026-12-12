import AppKit

struct MarkdownBlock {
    enum Kind {
        case prose(NSAttributedString)
        case code(language: String, code: String, attributed: NSAttributedString)
    }
    let kind: Kind
}

enum MarkdownRenderer {
    static let bodyFontSize: CGFloat = 14.0
    static let codeFontSize: CGFloat = 12.5

    static var bodyFont: NSFont {
        NSFont.systemFont(ofSize: bodyFontSize, weight: .regular)
    }

    static var monoFont: NSFont {
        NSFont.monospacedSystemFont(ofSize: codeFontSize, weight: .regular)
    }

    static var streamingParagraphStyle: NSParagraphStyle {
        let ps = NSMutableParagraphStyle()
        ps.lineSpacing = 4.0
        ps.paragraphSpacing = 6.0
        return ps
    }

    static var streamingAttributes: [NSAttributedString.Key: Any] {
        [
            .font: bodyFont,
            .foregroundColor: NSColor.labelColor,
            .paragraphStyle: streamingParagraphStyle
        ]
    }

    static var thinkingAttributes: [NSAttributedString.Key: Any] {
        let ps = NSMutableParagraphStyle()
        ps.lineSpacing = 3.0
        ps.paragraphSpacing = 4.0
        return [
            .font: NSFont.systemFont(ofSize: 12.5, weight: .regular),
            .foregroundColor: NSColor.secondaryLabelColor,
            .paragraphStyle: ps
        ]
    }

    // Parse full Markdown into alternating prose & code blocks (called ONLY once message finishes!)
    static func parseBlocks(_ markdown: String) -> [MarkdownBlock] {
        let lines = markdown.components(separatedBy: "\n")
        var blocks: [MarkdownBlock] = []
        var proseLines: [String] = []
        var inCode = false
        var codeLang = ""
        var codeLines: [String] = []

        func flushProse() {
            let joined = proseLines.joined(separator: "\n").trimmingCharacters(in: .newlines)
            proseLines.removeAll(keepingCapacity: true)
            if !joined.isEmpty {
                blocks.append(MarkdownBlock(kind: .prose(renderProse(joined))))
            }
        }

        for line in lines {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if !inCode && trimmed.hasPrefix("```") {
                flushProse()
                inCode = true
                codeLang = String(trimmed.dropFirst(3)).trimmingCharacters(in: .whitespaces)
                codeLines.removeAll(keepingCapacity: true)
            } else if inCode && trimmed.hasPrefix("```") {
                let code = codeLines.joined(separator: "\n")
                blocks.append(MarkdownBlock(kind: .code(
                    language: codeLang,
                    code: code,
                    attributed: highlightCode(code, language: codeLang)
                )))
                inCode = false
                codeLang = ""
                codeLines.removeAll(keepingCapacity: true)
            } else if inCode {
                codeLines.append(line)
            } else {
                proseLines.append(line)
            }
        }
        if inCode {
            let code = codeLines.joined(separator: "\n")
            blocks.append(MarkdownBlock(kind: .code(
                language: codeLang,
                code: code,
                attributed: highlightCode(code, language: codeLang)
            )))
        } else {
            flushProse()
        }
        return blocks
    }

    // Render complete markdown into a single rich NSAttributedString (used for single-NSTextView messages!)
    static func renderFull(_ markdown: String) -> NSAttributedString {
        let blocks = parseBlocks(markdown)
        let out = NSMutableAttributedString()
        for (idx, block) in blocks.enumerated() {
            if idx > 0 {
                out.append(NSAttributedString(string: "\n", attributes: [.font: NSFont.systemFont(ofSize: 6)]))
            }
            switch block.kind {
            case .prose(let attr):
                out.append(attr)
            case .code(let lang, _, let attr):
                if !lang.isEmpty {
                    let hdrPs = NSMutableParagraphStyle()
                    hdrPs.headIndent = 10
                    hdrPs.firstLineHeadIndent = 10
                    hdrPs.paragraphSpacingBefore = 6
                    hdrPs.paragraphSpacing = 2
                    let hdr = NSAttributedString(
                        string: "\(lang.uppercased())\n",
                        attributes: [
                            .font: NSFont.monospacedSystemFont(ofSize: 10.5, weight: .semibold),
                            .foregroundColor: NSColor.tertiaryLabelColor,
                            .paragraphStyle: hdrPs
                        ]
                    )
                    out.append(hdr)
                }
                let codeAttr = NSMutableAttributedString(attributedString: attr)
                let codePs = NSMutableParagraphStyle()
                codePs.lineSpacing = 3.0
                codePs.headIndent = 10
                codePs.firstLineHeadIndent = 10
                codePs.tailIndent = -10
                codePs.paragraphSpacing = 8
                codeAttr.addAttributes([
                    .paragraphStyle: codePs,
                    .backgroundColor: NSColor.quaternaryLabelColor.withAlphaComponent(0.18)
                ], range: NSRange(location: 0, length: codeAttr.length))
                out.append(codeAttr)
                out.append(NSAttributedString(string: "\n", attributes: [.font: NSFont.systemFont(ofSize: 4)]))
            }
        }
        return out
    }

    static func renderProse(_ text: String) -> NSAttributedString {
        let out = NSMutableAttributedString()
        let lines = text.components(separatedBy: "\n")
        for (idx, rawLine) in lines.enumerated() {
            let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
            let isLast = (idx == lines.count - 1)
            let nl = isLast ? "" : "\n"

            if trimmed.isEmpty {
                if !isLast {
                    out.append(NSAttributedString(string: "\n", attributes: [.font: NSFont.systemFont(ofSize: 7)]))
                }
                continue
            }

            // Horizontal rule
            if trimmed == "---" || trimmed == "***" || trimmed == "___" {
                let ps = NSMutableParagraphStyle()
                ps.paragraphSpacing = 6
                ps.paragraphSpacingBefore = 4
                out.append(NSAttributedString(
                    string: "────────────────────────────────────────\(nl)",
                    attributes: [
                        .font: NSFont.systemFont(ofSize: 11),
                        .foregroundColor: NSColor.separatorColor,
                        .paragraphStyle: ps
                    ]
                ))
                continue
            }

            // Headings
            if let (level, body) = parseHeading(trimmed) {
                let size: CGFloat = (level == 1) ? 19.0 : (level == 2 ? 16.5 : 15.0)
                let ps = NSMutableParagraphStyle()
                ps.paragraphSpacingBefore = (idx == 0) ? 0 : 10
                ps.paragraphSpacing = 4
                let hFont = NSFont.systemFont(ofSize: size, weight: .semibold)
                let lineAttr = renderInline(body, baseFont: hFont, baseColor: .labelColor, paragraphStyle: ps)
                out.append(lineAttr)
                if !nl.isEmpty { out.append(NSAttributedString(string: nl, attributes: [.font: hFont])) }
                continue
            }

            // Blockquote
            if trimmed.hasPrefix("> ") || trimmed == ">" {
                let body = trimmed.hasPrefix("> ") ? String(trimmed.dropFirst(2)) : ""
                let ps = NSMutableParagraphStyle()
                ps.firstLineHeadIndent = 14
                ps.headIndent = 14
                ps.lineSpacing = 3.5
                ps.paragraphSpacing = 4
                let qFont = NSFont.systemFont(ofSize: bodyFontSize, weight: .regular)
                let bar = NSAttributedString(string: "▎ ", attributes: [
                    .font: qFont, .foregroundColor: NSColor.controlAccentColor, .paragraphStyle: ps
                ])
                out.append(bar)
                out.append(renderInline(body, baseFont: qFont, baseColor: .secondaryLabelColor, paragraphStyle: ps))
                if !nl.isEmpty { out.append(NSAttributedString(string: nl, attributes: [.font: qFont])) }
                continue
            }

            // Bullet list
            if let (indent, marker, body) = parseListLine(rawLine) {
                let ps = NSMutableParagraphStyle()
                let baseIndent = CGFloat(indent) * 8.0 + 16.0
                ps.firstLineHeadIndent = baseIndent - 12.0
                ps.headIndent = baseIndent + 4.0
                ps.lineSpacing = 3.5
                ps.paragraphSpacing = 4
                let mAttr = NSAttributedString(string: marker + " ", attributes: [
                    .font: NSFont.systemFont(ofSize: bodyFontSize, weight: .medium),
                    .foregroundColor: NSColor.secondaryLabelColor,
                    .paragraphStyle: ps
                ])
                out.append(mAttr)
                out.append(renderInline(body, baseFont: bodyFont, baseColor: .labelColor, paragraphStyle: ps))
                if !nl.isEmpty { out.append(NSAttributedString(string: nl, attributes: [.font: bodyFont])) }
                continue
            }

            // Regular paragraph line
            let ps = NSMutableParagraphStyle()
            ps.lineSpacing = 4.0
            ps.paragraphSpacing = 5.0
            out.append(renderInline(rawLine, baseFont: bodyFont, baseColor: .labelColor, paragraphStyle: ps))
            if !nl.isEmpty { out.append(NSAttributedString(string: nl, attributes: [.font: bodyFont])) }
        }
        return out
    }

    private static func parseHeading(_ s: String) -> (Int, String)? {
        var hashes = 0
        for ch in s {
            if ch == "#" { hashes += 1 } else { break }
        }
        guard hashes >= 1 && hashes <= 6 else { return nil }
        let rest = s.dropFirst(hashes)
        guard rest.first == " " else { return nil }
        return (hashes, String(rest.dropFirst()).trimmingCharacters(in: .whitespaces))
    }

    private static func parseListLine(_ raw: String) -> (Int, String, String)? {
        var spaces = 0
        for ch in raw {
            if ch == " " { spaces += 1 }
            else if ch == "\t" { spaces += 2 }
            else { break }
        }
        let rest = raw.dropFirst(raw.prefix(while: { $0 == " " || $0 == "\t" }).count)
        if rest.hasPrefix("- ") || rest.hasPrefix("* ") || rest.hasPrefix("+ ") {
            return (spaces / 2, "•", String(rest.dropFirst(2)))
        }
        // Numbered list: e.g. "1. foo"
        var digits = 0
        for ch in rest {
            if ch.isNumber { digits += 1 } else { break }
        }
        if digits >= 1 && digits <= 3 {
            let afterDigits = rest.dropFirst(digits)
            if afterDigits.hasPrefix(". ") {
                let num = String(rest.prefix(digits)) + "."
                return (spaces / 2, num, String(afterDigits.dropFirst(2)))
            }
        }
        return nil
    }

    // Fast single-pass inline parser: `code`, **bold**, *italic*
    private static func renderInline(
        _ s: String,
        baseFont: NSFont,
        baseColor: NSColor,
        paragraphStyle: NSParagraphStyle
    ) -> NSAttributedString {
        let baseAttrs: [NSAttributedString.Key: Any] = [
            .font: baseFont,
            .foregroundColor: baseColor,
            .paragraphStyle: paragraphStyle
        ]
        let boldFont = NSFontManager.shared.convert(baseFont, toHaveTrait: .boldFontMask)
        let italicFont = NSFontManager.shared.convert(baseFont, toHaveTrait: .italicFontMask)
        let codeBg = NSColor.labelColor.withAlphaComponent(0.07)
        let inlineCodeAttrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedSystemFont(ofSize: max(11.5, baseFont.pointSize - 1.0), weight: .regular),
            .foregroundColor: NSColor.labelColor,
            .backgroundColor: codeBg,
            .paragraphStyle: paragraphStyle
        ]

        let result = NSMutableAttributedString()
        let chars = Array(s)
        let n = chars.count
        var i = 0
        var plainStart = 0

        func flushPlain(_ end: Int) {
            if end > plainStart {
                result.append(NSAttributedString(string: String(chars[plainStart..<end]), attributes: baseAttrs))
            }
        }

        while i < n {
            // Inline code `...`
            if chars[i] == "`" {
                if let close = (i + 1 ..< n).first(where: { chars[$0] == "`" }), close > i + 1 {
                    flushPlain(i)
                    let inner = String(chars[(i + 1)..<close])
                    result.append(NSAttributedString(string: " \(inner) ", attributes: inlineCodeAttrs))
                    i = close + 1
                    plainStart = i
                    continue
                }
            }
            // Bold **...**
            if chars[i] == "*" && i + 1 < n && chars[i + 1] == "*" {
                var j = i + 2
                var found = -1
                while j + 1 < n {
                    if chars[j] == "*" && chars[j + 1] == "*" { found = j; break }
                    j += 1
                }
                if found > i + 2 {
                    flushPlain(i)
                    let inner = String(chars[(i + 2)..<found])
                    var attrs = baseAttrs
                    attrs[.font] = boldFont
                    result.append(NSAttributedString(string: inner, attributes: attrs))
                    i = found + 2
                    plainStart = i
                    continue
                }
            }
            // Italic *...*
            if chars[i] == "*" && (i + 1 < n && chars[i + 1] != " " && chars[i + 1] != "*") {
                if let close = (i + 1 ..< n).first(where: { chars[$0] == "*" && chars[$0 - 1] != " " }), close > i + 1 {
                    flushPlain(i)
                    let inner = String(chars[(i + 1)..<close])
                    var attrs = baseAttrs
                    attrs[.font] = italicFont
                    result.append(NSAttributedString(string: inner, attributes: attrs))
                    i = close + 1
                    plainStart = i
                    continue
                }
            }
            i += 1
        }
        flushPlain(n)
        return result
    }

    // Lightweight fast syntax tinting for code blocks (zero external dependencies)
    static func highlightCode(_ code: String, language: String) -> NSAttributedString {
        let baseAttrs: [NSAttributedString.Key: Any] = [
            .font: monoFont,
            .foregroundColor: NSColor.labelColor
        ]
        let attr = NSMutableAttributedString(string: code, attributes: baseAttrs)
        let fullRange = NSRange(location: 0, length: (code as NSString).length)
        guard fullRange.length > 0 && fullRange.length < 40_000 else { return attr }

        let kwColor      = NSColor.systemPink
        let typeColor    = NSColor.systemTeal
        let stringColor  = NSColor.systemOrange
        let numberColor  = NSColor.systemBlue
        let commentColor = NSColor.secondaryLabelColor

        func applyRegex(_ pattern: String, color: NSColor, options: NSRegularExpression.Options = []) {
            guard let rx = try? NSRegularExpression(pattern: pattern, options: options) else { return }
            for m in rx.matches(in: code, options: [], range: fullRange) {
                attr.addAttribute(.foregroundColor, value: color, range: m.range)
            }
        }

        // Numbers
        applyRegex("\\b(0x[0-9a-fA-F]+|\\d+(\\.\\d+)?)\\b", color: numberColor)
        // Keywords (common across Swift, C/C++, Metal, Python, JS/TS, Rust, Go)
        applyRegex("\\b(func|def|fn|class|struct|enum|protocol|extension|import|from|return|if|else|elif|for|while|switch|case|break|continue|let|var|const|static|public|private|internal|final|override|async|await|try|catch|throw|throws|guard|in|as|is|self|Self|super|nil|null|None|true|false|True|False|kernel|device|constant|threadgroup|void|int|uint|float|double|half|bool|auto|typename|template|namespace|using|sizeof|nullptr|mut|pub|impl|match|use)\\b", color: kwColor)
        // Capitalized type names
        applyRegex("\\b[A-Z][A-Za-z0-9_]{1,}\\b", color: typeColor)
        // Strings
        applyRegex("\"([^\"\\\\]|\\\\.)*\"|'([^'\\\\]|\\\\.)*'", color: stringColor)
        // Comments (override strings/keywords inside comments)
        let isHashComment = ["python", "py", "bash", "sh", "zsh", "yaml", "yml", "ruby", "makefile"].contains(language.lowercased())
        if isHashComment {
            applyRegex("#[^\\n]*", color: commentColor)
        } else {
            applyRegex("//[^\\n]*", color: commentColor)
            applyRegex("/\\*[\\s\\S]*?\\*/", color: commentColor)
        }
        return attr
    }
}
