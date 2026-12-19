import AppKit
import CoreGraphics
import ImageIO
import PDFKit
import UniformTypeIdentifiers

struct PreparedRGBImage {
    let width: Int32
    let height: Int32
    let maxPixels: Int32
    let cacheKey: String
    let rgbBytes: Data
}

struct PreparedMessageMedia {
    let images: [PreparedRGBImage]
    let supplementaryText: String
}

final class AttachmentProcessor {
    static let shared = AttachmentProcessor()

    static let maxPdfVisualPages = 8
    static let maxOverflowTextChars = 16_000

    private let attachmentsDir: URL
    private let legacyAttachmentsDir: URL
    private let thumbCache = NSCache<NSString, NSImage>()

    private init() {
        let appSup = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        let dir = appSup
            .appendingPathComponent("LOM", isDirectory: true)
            .appendingPathComponent("attachments", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        self.attachmentsDir = dir
        self.legacyAttachmentsDir = appSup
            .appendingPathComponent("Qwen4MetalChat", isDirectory: true)
            .appendingPathComponent("attachments", isDirectory: true)
        thumbCache.countLimit = 128
    }

    private static func visionPatchSize(forArch arch: String) -> Int {
        if let info = ModelDiscovery.archInfo(for: arch), info.vision_patch_size > 0 {
            return Int(info.vision_patch_size)
        }
        return 16
    }

    private static func calcVisionGrid(
        arch: String, width: Int32, height: Int32, maxPixels: Int32
    ) -> (gh: Int32, gw: Int32, nt: Int32) {
        var gh: Int32 = 0, gw: Int32 = 0, nt: Int32 = 0
        arch.withCString { aPtr in
            lom_vision_calc_grid(aPtr, width, height, maxPixels, &gh, &gw, &nt)
        }
        return (gh, gw, nt)
    }

    static var supportedContentTypes: [UTType] {
        [.image, .pdf]
    }

    static func isSupportedFileURL(_ url: URL) -> Bool {
        guard url.isFileURL else { return false }
        let ext = url.pathExtension.lowercased()
        if ext == "pdf" { return true }
        if let ut = UTType(filenameExtension: ext) {
            return ut.conforms(to: .image) || ut.conforms(to: .pdf)
        }
        return false
    }

    // MARK: - Importing Files & Clipboard Images

    func importFile(url: URL, arch: String = "qwen4") -> ChatAttachment? {
        guard url.isFileURL, FileManager.default.fileExists(atPath: url.path) else { return nil }
        let ext = url.pathExtension.lowercased()
        let isPdf = (ext == "pdf") || (UTType(filenameExtension: ext)?.conforms(to: .pdf) == true)
        let isImg = !isPdf && (UTType(filenameExtension: ext)?.conforms(to: .image) == true)
        guard isPdf || isImg else { return nil }

        let id = UUID()
        let safeExt = ext.isEmpty ? (isPdf ? "pdf" : "png") : ext
        let destURL = attachmentsDir.appendingPathComponent("\(id.uuidString).\(safeExt)")

        do {
            try FileManager.default.copyItem(at: url, to: destURL)
        } catch {
            return nil
        }

        if isPdf {
            guard let doc = PDFDocument(url: destURL), doc.pageCount > 0 else {
                try? FileManager.default.removeItem(at: destURL)
                return nil
            }
            let pages = doc.pageCount
            var pageW = 1190
            var pageH = 1684
            if let p0 = doc.page(at: 0) {
                let sz = effectivePageSize(p0)
                pageW = max(32, Int((sz.width * 2.0).rounded()))
                pageH = max(32, Int((sz.height * 2.0).rounded()))
            }
            let visPages = min(pages, Self.maxPdfVisualPages)
            let budget = Self.pixelBudgetPerFrame(totalFrames: visPages)
            let (_, _, nt) = Self.calcVisionGrid(arch: arch, width: Int32(pageW), height: Int32(pageH), maxPixels: budget)
            return ChatAttachment(
                id: id,
                kind: .pdf,
                fileName: url.lastPathComponent,
                storedPath: destURL.path,
                pixelWidth: pageW,
                pixelHeight: pageH,
                pageCount: pages,
                estimatedVisionTokens: Int(nt) * visPages
            )
        } else {
            guard let (w, h) = imagePixelSize(url: destURL), w > 0, h > 0 else {
                try? FileManager.default.removeItem(at: destURL)
                return nil
            }
            let budget = Self.pixelBudgetPerFrame(totalFrames: 1)
            let (_, _, nt) = Self.calcVisionGrid(arch: arch, width: Int32(w), height: Int32(h), maxPixels: budget)
            return ChatAttachment(
                id: id,
                kind: .image,
                fileName: url.lastPathComponent,
                storedPath: destURL.path,
                pixelWidth: w,
                pixelHeight: h,
                pageCount: 1,
                estimatedVisionTokens: Int(nt)
            )
        }
    }

    func importImage(_ image: NSImage, suggestedName: String? = nil, arch: String = "qwen4") -> ChatAttachment? {
        guard let tiff = image.tiffRepresentation,
              let rep = NSBitmapImageRep(data: tiff),
              let pngData = rep.representation(using: .png, properties: [:]) else {
            return nil
        }
        let id = UUID()
        let destURL = attachmentsDir.appendingPathComponent("\(id.uuidString).png")
        do {
            try pngData.write(to: destURL, options: .atomic)
        } catch {
            return nil
        }
        let w = rep.pixelsWide > 0 ? rep.pixelsWide : max(1, Int(image.size.width.rounded()))
        let h = rep.pixelsHigh > 0 ? rep.pixelsHigh : max(1, Int(image.size.height.rounded()))
        let budget = Self.pixelBudgetPerFrame(totalFrames: 1)
        let (_, _, nt) = Self.calcVisionGrid(arch: arch, width: Int32(w), height: Int32(h), maxPixels: budget)

        let name: String
        if let s = suggestedName, !s.isEmpty {
            name = s
        } else {
            let df = DateFormatter()
            df.dateFormat = "HHmmss"
            name = "Image-\(df.string(from: Date())).png"
        }
        return ChatAttachment(
            id: id,
            kind: .image,
            fileName: name,
            storedPath: destURL.path,
            pixelWidth: w,
            pixelHeight: h,
            pageCount: 1,
            estimatedVisionTokens: Int(nt)
        )
    }

    func removeStoredFile(for attachment: ChatAttachment) {
        if attachment.storedPath.hasPrefix(attachmentsDir.path) ||
           attachment.storedPath.hasPrefix(legacyAttachmentsDir.path) {
            try? FileManager.default.removeItem(atPath: attachment.storedPath)
        }
    }

    // MARK: - Thumbnails (Cached)

    func makeThumbnail(for attachment: ChatAttachment, maxDimension: CGFloat) -> NSImage? {
        let key = "\(attachment.id.uuidString):\(Int(maxDimension))" as NSString
        if let cached = thumbCache.object(forKey: key) {
            return cached
        }
        let url = URL(fileURLWithPath: attachment.storedPath)
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }

        let result: NSImage?
        switch attachment.kind {
        case .image:
            guard let img = NSImage(contentsOf: url) else { return nil }
            let sz = img.size
            guard sz.width > 0 && sz.height > 0 else { return nil }
            let scale = min(1.0, maxDimension / max(sz.width, sz.height))
            let dst = NSSize(width: max(1, (sz.width * scale).rounded()),
                             height: max(1, (sz.height * scale).rounded()))
            let out = NSImage(size: dst)
            out.lockFocus()
            NSColor.white.setFill()
            NSRect(origin: .zero, size: dst).fill()
            NSGraphicsContext.current?.imageInterpolation = .high
            img.draw(in: NSRect(origin: .zero, size: dst),
                     from: NSRect(origin: .zero, size: sz),
                     operation: .sourceOver,
                     fraction: 1.0)
            out.unlockFocus()
            result = out
        case .pdf:
            guard let doc = PDFDocument(url: url), let page = doc.page(at: 0) else { return nil }
            let eff = effectivePageSize(page)
            let scale = maxDimension / max(1.0, max(eff.width, eff.height))
            let dst = NSSize(width: max(1, (eff.width * scale).rounded()),
                             height: max(1, (eff.height * scale).rounded()))
            result = renderPdfPageToNSImage(page: page, size: dst)
        }

        if let r = result {
            thumbCache.setObject(r, forKey: key)
        }
        return result
    }

    // MARK: - Vision + PDF Payload Preparation (Zero Resize Blur for Vector PDFs!)

    static func pixelBudgetPerFrame(totalFrames: Int) -> Int32 {
        switch totalFrames {
        case ...1:   return 786_432  // ~768 visual tokens (ultra-crisp single image/page)
        case 2...3:  return 589_824  // ~576 visual tokens/frame
        case 4...6:  return 458_752  // ~448 visual tokens/frame
        default:     return 327_680  // ~320 visual tokens/frame (up to 8 pages = ~2560 toks)
        }
    }

    func preparePayload(
        for attachments: [ChatAttachment],
        arch: String = "qwen4",
        visionAvailable: Bool,
        maxVisualFrames: Int = 8
    ) -> PreparedMessageMedia {
        guard !attachments.isEmpty else {
            return PreparedMessageMedia(images: [], supplementaryText: "")
        }

        // Count how many visual frames this message will emit
        var plannedFrames = 0
        for att in attachments {
            switch att.kind {
            case .image:
                plannedFrames += 1
            case .pdf:
                plannedFrames += min(max(1, att.pageCount), Self.maxPdfVisualPages)
            }
        }
        let clampedTotal = min(plannedFrames, maxVisualFrames)
        let perFrameBudget = Self.pixelBudgetPerFrame(totalFrames: max(1, clampedTotal))

        var outImages: [PreparedRGBImage] = []
        var extraTextParts: [String] = []
        var framesRemaining = visionAvailable ? maxVisualFrames : 0

        for att in attachments {
            let url = URL(fileURLWithPath: att.storedPath)
            guard FileManager.default.fileExists(atPath: url.path) else { continue }

            switch att.kind {
            case .image:
                guard framesRemaining > 0 else { continue }
                if let prep = rasterizeImageToRGB(url: url, attachmentId: att.id, arch: arch, maxPixels: perFrameBudget) {
                    outImages.append(prep)
                    framesRemaining -= 1
                }

            case .pdf:
                guard let doc = PDFDocument(url: url), doc.pageCount > 0 else { continue }
                let visualCount = min(doc.pageCount, min(Self.maxPdfVisualPages, framesRemaining))
                for p in 0..<visualCount {
                    if let page = doc.page(at: p),
                       let prep = rasterizePdfPageToRGB(page: page, attachmentId: att.id, pageIndex: p, arch: arch, maxPixels: perFrameBudget) {
                        outImages.append(prep)
                        framesRemaining -= 1
                    }
                }
                // Extract selectable text for overflow pages (9..N), or ALL pages if vision binary is absent!
                if visualCount < doc.pageCount {
                    var extracted = ""
                    for p in visualCount..<doc.pageCount {
                        if let page = doc.page(at: p), let s = page.string {
                            let trimmed = s.trimmingCharacters(in: .whitespacesAndNewlines)
                            if !trimmed.isEmpty {
                                extracted += "--- Page \(p + 1) ---\n\(trimmed)\n"
                                if extracted.count >= Self.maxOverflowTextChars {
                                    extracted = String(extracted.prefix(Self.maxOverflowTextChars)) + "\n...(truncated)"
                                    break
                                }
                            }
                        }
                    }
                    if !extracted.isEmpty {
                        let startP = visualCount + 1
                        let endP = doc.pageCount
                        let header = (visualCount == 0)
                            ? "[PDF: \(att.fileName) (Pages 1-\(endP) extracted text)]"
                            : "[PDF: \(att.fileName) (Pages \(startP)-\(endP) additional extracted text; pages 1-\(visualCount) provided as images)]"
                        extraTextParts.append("\(header)\n\(extracted)")
                    }
                }
            }
        }

        let supp = extraTextParts.joined(separator: "\n\n")
        return PreparedMessageMedia(images: outImages, supplementaryText: supp)
    }

    // MARK: - CoreGraphics / PDFKit Rasterization Helpers

    private func effectivePageSize(_ page: PDFPage) -> CGSize {
        let box = page.bounds(for: .cropBox)
        let rot = ((page.rotation % 360) + 360) % 360
        if rot == 90 || rot == 270 {
            return CGSize(width: max(1, box.height), height: max(1, box.width))
        }
        return CGSize(width: max(1, box.width), height: max(1, box.height))
    }

    private func imagePixelSize(url: URL) -> (Int, Int)? {
        if let src = CGImageSourceCreateWithURL(url as CFURL, nil),
           let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
           let pw = props[kCGImagePropertyPixelWidth] as? Int,
           let ph = props[kCGImagePropertyPixelHeight] as? Int {
            let orient = (props[kCGImagePropertyOrientation] as? Int) ?? 1
            if orient >= 5 && orient <= 8 {
                return (ph, pw)
            }
            return (pw, ph)
        }
        if let img = NSImage(contentsOf: url) {
            return (max(1, Int(img.size.width.rounded())), max(1, Int(img.size.height.rounded())))
        }
        return nil
    }

    private func rasterizeImageToRGB(url: URL, attachmentId: UUID, arch: String, maxPixels: Int32) -> PreparedRGBImage? {
        guard let img = NSImage(contentsOf: url) else { return nil }
        let (origW, origH) = imagePixelSize(url: url) ?? (max(1, Int(img.size.width.rounded())), max(1, Int(img.size.height.rounded())))
        guard origW > 0 && origH > 0 else { return nil }

        // Compute exact native ViT grid dimensions so CoreGraphics renders cleanly with zero resize waste!
        let (gh, gw, _) = Self.calcVisionGrid(arch: arch, width: Int32(origW), height: Int32(origH), maxPixels: maxPixels)
        let patch = Self.visionPatchSize(forArch: arch)
        let dstW = Int(gw) * patch
        let dstH = Int(gh) * patch
        guard dstW > 0 && dstH > 0 else { return nil }

        guard let rgb = drawIntoRGB888(width: dstW, height: dstH, draw: { ctx in
            let nsCtx = NSGraphicsContext(cgContext: ctx, flipped: false)
            NSGraphicsContext.saveGraphicsState()
            NSGraphicsContext.current = nsCtx
            nsCtx.imageInterpolation = .high
            img.draw(in: NSRect(x: 0, y: 0, width: dstW, height: dstH),
                     from: .zero,
                     operation: .sourceOver,
                     fraction: 1.0)
            NSGraphicsContext.restoreGraphicsState()
        }) else {
            return nil
        }

        return PreparedRGBImage(
            width: Int32(dstW),
            height: Int32(dstH),
            maxPixels: maxPixels,
            cacheKey: "\(attachmentId.uuidString):img:\(maxPixels)",
            rgbBytes: rgb
        )
    }

    private func rasterizePdfPageToRGB(page: PDFPage, attachmentId: UUID, pageIndex: Int, arch: String, maxPixels: Int32) -> PreparedRGBImage? {
        let eff = effectivePageSize(page)
        // Compute native ViT pixel grid from 2x-point PDF dimensions (crisp vector rasterization directly at ViT grid!)
        let refW = Int32(max(32, Int((eff.width * 2.0).rounded())))
        let refH = Int32(max(32, Int((eff.height * 2.0).rounded())))
        let (gh, gw, _) = Self.calcVisionGrid(arch: arch, width: refW, height: refH, maxPixels: maxPixels)
        let patch = Self.visionPatchSize(forArch: arch)
        let dstW = Int(gw) * patch
        let dstH = Int(gh) * patch
        guard dstW > 0 && dstH > 0 else { return nil }

        guard let rgb = drawIntoRGB888(width: dstW, height: dstH, draw: { ctx in
            ctx.saveGState()
            ctx.interpolationQuality = .high
            ctx.setShouldAntialias(true)
            ctx.setShouldSmoothFonts(true)
            let sx = CGFloat(dstW) / max(1.0, eff.width)
            let sy = CGFloat(dstH) / max(1.0, eff.height)
            ctx.scaleBy(x: sx, y: sy)
            page.draw(with: .cropBox, to: ctx)
            ctx.restoreGState()
        }) else {
            return nil
        }

        return PreparedRGBImage(
            width: Int32(dstW),
            height: Int32(dstH),
            maxPixels: maxPixels,
            cacheKey: "\(attachmentId.uuidString):pdf:\(pageIndex):\(maxPixels)",
            rgbBytes: rgb
        )
    }

    private func renderPdfPageToNSImage(page: PDFPage, size: NSSize) -> NSImage? {
        let w = max(1, Int(size.width.rounded()))
        let h = max(1, Int(size.height.rounded()))
        let eff = effectivePageSize(page)
        guard let cs = CGColorSpace(name: CGColorSpace.sRGB),
              let ctx = CGContext(
                data: nil, width: w, height: h,
                bitsPerComponent: 8, bytesPerRow: w * 4,
                space: cs,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
              ) else {
            return nil
        }
        ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
        ctx.saveGState()
        ctx.interpolationQuality = .high
        ctx.scaleBy(x: CGFloat(w) / max(1.0, eff.width), y: CGFloat(h) / max(1.0, eff.height))
        page.draw(with: .cropBox, to: ctx)
        ctx.restoreGState()
        guard let cg = ctx.makeImage() else { return nil }
        return NSImage(cgImage: cg, size: NSSize(width: w, height: h))
    }

    private func drawIntoRGB888(width: Int, height: Int, draw: (CGContext) -> Void) -> Data? {
        guard let cs = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        let bytesPerRow = width * 4
        var rgba = [UInt8](repeating: 255, count: height * bytesPerRow)
        let ok: Bool = rgba.withUnsafeMutableBytes { rawBuf in
            guard let base = rawBuf.baseAddress,
                  let ctx = CGContext(
                    data: base,
                    width: width,
                    height: height,
                    bitsPerComponent: 8,
                    bytesPerRow: bytesPerRow,
                    space: cs,
                    bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
                  ) else {
                return false
            }
            // Crisp white canvas so transparent PNGs and vector PDFs have high contrast
            ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
            ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
            draw(ctx)
            return true
        }
        guard ok else { return nil }

        let pixelCount = width * height
        var rgb = Data(count: pixelCount * 3)
        rgb.withUnsafeMutableBytes { dstRaw in
            let dst = dstRaw.bindMemory(to: UInt8.self).baseAddress!
            rgba.withUnsafeBufferPointer { srcBuf in
                let src = srcBuf.baseAddress!
                var si = 0
                var di = 0
                for _ in 0..<pixelCount {
                    dst[di]     = src[si]
                    dst[di + 1] = src[si + 1]
                    dst[di + 2] = src[si + 2]
                    si += 4
                    di += 3
                }
            }
        }
        return rgb
    }
}
