import Foundation
import Vision

let maxInput = 2 * 1024 * 1024
let maxOutput = 2048
var data = Data()
while data.count <= maxInput {
    let chunk = FileHandle.standardInput.readData(ofLength: min(65536, maxInput + 1 - data.count))
    if chunk.isEmpty { break }
    data.append(chunk)
}
guard !data.isEmpty, data.count <= maxInput else { exit(2) }
let classify = VNClassifyImageRequest()
let recognize = VNRecognizeTextRequest()
recognize.recognitionLevel = .accurate
recognize.usesLanguageCorrection = false
let handler = VNImageRequestHandler(data: data, options: [:])
do {
    try handler.perform([classify, recognize])
    let labels = (classify.results ?? []).filter { $0.confidence >= 0.15 }.prefix(5).map {
        "\($0.identifier) (\(Int($0.confidence * 100))%)"
    }
    let lines = (recognize.results ?? []).compactMap { $0.topCandidates(1).first?.string }.prefix(24)
    var observation = "Predicted image categories: " + (labels.isEmpty ? "none above threshold" : labels.joined(separator: ", "))
    observation += "\nRecognized visible text: "
    if lines.isEmpty { observation += "none detected" }
    for line in lines {
        let candidate = observation + line + "\n"
        if candidate.utf8.count > maxOutput - 32 { observation += "[additional text omitted]"; break }
        observation = candidate
    }
    guard let output = observation.data(using: .utf8), output.count <= maxOutput else { exit(3) }
    FileHandle.standardOutput.write(output)
} catch { exit(4) }
