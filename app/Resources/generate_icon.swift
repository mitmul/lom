#!/usr/bin/env swift
import AppKit

// Generate crisp squircle macOS app icon for LOM (LLMs Optimized for Metal) directly to .icns
let outPath = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "app/Resources/AppIcon.icns"

func renderIcon(size: Int) -> Data? {
    let s = CGFloat(size)
    let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil,
        pixelsWide: size, pixelsHigh: size,
        bitsPerSample: 8, samplesPerPixel: 4,
        hasAlpha: true, isPlanar: false,
        colorSpaceName: .deviceRGB,
        bytesPerRow: 0, bitsPerPixel: 0
    )!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    guard let ctx = NSGraphicsContext.current?.cgContext else { return nil }

    // Continuous squircle background with deep metallic obsidian-indigo gradient
    let inset = s * 0.08
    let rect = CGRect(x: inset, y: inset, width: s - inset * 2, height: s - inset * 2)
    let path = NSBezierPath(roundedRect: rect, xRadius: s * 0.20, yRadius: s * 0.20)
    path.addClip()

    let colors = [
        NSColor(calibratedRed: 0.09, green: 0.11, blue: 0.22, alpha: 1.0).cgColor,
        NSColor(calibratedRed: 0.05, green: 0.06, blue: 0.11, alpha: 1.0).cgColor
    ] as CFArray
    let grad = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: colors, locations: [0.0, 1.0])!
    ctx.drawLinearGradient(grad, start: CGPoint(x: 0, y: s), end: CGPoint(x: s, y: 0), options: [])

    // Subtle radial electric cyan glow behind bolt
    let glowColors = [
        NSColor(calibratedRed: 0.22, green: 0.68, blue: 1.0, alpha: 0.32).cgColor,
        NSColor(calibratedRed: 0.22, green: 0.68, blue: 1.0, alpha: 0.0).cgColor
    ] as CFArray
    let glow = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: glowColors, locations: [0.0, 1.0])!
    ctx.drawRadialGradient(glow, startCenter: CGPoint(x: s * 0.5, y: s * 0.52), startRadius: 0,
                           endCenter: CGPoint(x: s * 0.5, y: s * 0.52), endRadius: s * 0.42, options: [])

    // Metallic rim
    NSColor(calibratedWhite: 1.0, alpha: 0.14).setStroke()
    path.lineWidth = max(1.0, s * 0.015)
    path.stroke()

    // Crisp geometric lightning bolt (representing zero-overhead Metal GPU speed)
    let bolt = NSBezierPath()
    bolt.move(to: CGPoint(x: s * 0.55, y: s * 0.80))
    bolt.line(to: CGPoint(x: s * 0.30, y: s * 0.48))
    bolt.line(to: CGPoint(x: s * 0.49, y: s * 0.48))
    bolt.line(to: CGPoint(x: s * 0.44, y: s * 0.20))
    bolt.line(to: CGPoint(x: s * 0.70, y: s * 0.53))
    bolt.line(to: CGPoint(x: s * 0.51, y: s * 0.53))
    bolt.close()

    ctx.saveGState()
    bolt.addClip()
    let bColors = [
        NSColor(calibratedRed: 0.55, green: 0.90, blue: 1.0, alpha: 1.0).cgColor,
        NSColor(calibratedRed: 0.25, green: 0.58, blue: 1.0, alpha: 1.0).cgColor
    ] as CFArray
    let bGrad = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: bColors, locations: [0.0, 1.0])!
    ctx.drawLinearGradient(bGrad, start: CGPoint(x: s * 0.5, y: s * 0.80), end: CGPoint(x: s * 0.5, y: s * 0.20), options: [])
    ctx.restoreGState()

    // Subtle "LOM" monospaced stamp at bottom-right
    if size >= 64 {
        let attrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedSystemFont(ofSize: s * 0.11, weight: .bold),
            .foregroundColor: NSColor(calibratedWhite: 1.0, alpha: 0.78)
        ]
        let str = NSAttributedString(string: "LOM", attributes: attrs)
        let sz = str.size()
        str.draw(at: CGPoint(x: rect.maxX - sz.width - s * 0.08, y: rect.minY + s * 0.055))
    }

    NSGraphicsContext.restoreGraphicsState()
    return rep.representation(using: .png, properties: [:])
}

// Standard Apple PNG-embedded ICNS chunk types
let specs: [(String, Int)] = [
    ("icp4", 16),   // 16x16
    ("ic11", 32),   // 16x16@2x
    ("icp5", 32),   // 32x32
    ("ic12", 64),   // 32x32@2x
    ("ic07", 128),  // 128x128
    ("ic13", 256),  // 128x128@2x
    ("ic08", 256),  // 256x256
    ("ic14", 512),  // 256x256@2x
    ("ic09", 512),  // 512x512
    ("ic10", 1024), // 512x512@2x
]

func appendBE32(_ data: inout Data, _ value: UInt32) {
    var be = value.bigEndian
    withUnsafeBytes(of: &be) { data.append(contentsOf: $0) }
}

var body = Data()
for (ostype, sz) in specs {
    if let png = renderIcon(size: sz) {
        body.append(contentsOf: ostype.utf8)
        appendBE32(&body, UInt32(8 + png.count))
        body.append(png)
    }
}

var icns = Data()
icns.append(contentsOf: "icns".utf8)
appendBE32(&icns, UInt32(8 + body.count))
icns.append(body)

let outURL = URL(fileURLWithPath: outPath)
try? FileManager.default.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
try icns.write(to: outURL)
guard let checkImg = NSImage(contentsOf: outURL), !checkImg.representations.isEmpty else {
    fputs("Failed to validate generated icns at \(outPath)\n", stderr)
    exit(1)
}
