import Foundation
import Vision

let maxInput = 2 * 1024 * 1024
let maxOutput = 8192
var data = Data()
while data.count <= maxInput {
    let chunk = FileHandle.standardInput.readData(ofLength: min(65536, maxInput + 1 - data.count))
    if chunk.isEmpty { break }
    data.append(chunk)
}
guard !data.isEmpty, data.count <= maxInput else { exit(2) }
let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.usesLanguageCorrection = false
let handler = VNImageRequestHandler(data: data, options: [:])
do {
    try handler.perform([request])
    let lines = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }
    let output = lines.joined(separator: "\n")
    guard let encoded = output.data(using: .utf8), encoded.count <= maxOutput else { exit(3) }
    FileHandle.standardOutput.write(encoded)
} catch { exit(4) }
