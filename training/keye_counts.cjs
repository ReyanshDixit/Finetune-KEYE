const readline = require("node:readline")
const input = readline.createInterface({ input: process.stdin, crlfDelay: Infinity })
const bytes = Array.from({length: 256}, (_, i) => i)
let offset = 256
const symbols = bytes.map(i => String.fromCharCode(
  (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174 ? i : offset++
))
const cache = new Map()
let pattern, ranks

function length(word) {
  if (cache.has(word)) return cache.get(word)
  const parts = Array.from(Buffer.from(word), byte => symbols[byte])
  while (parts.length > 1) {
    let best = Infinity, at = -1
    for (let i = 1; i < parts.length; i++) {
      const rank = ranks.get(parts[i - 1] + " " + parts[i])
      if (rank < best) {
        best = rank
        at = i
      }
    }
    if (at < 0) break
    parts.splice(at - 1, 2, parts[at - 1] + parts[at])
  }
  if (cache.size < 250000) cache.set(word, parts.length)
  return parts.length
}

input.on("line", line => {
  const row = JSON.parse(line)
  if (!ranks) {
    const regex = row.pre_tokenizer.pretokenizers[0].pattern.Regex
    pattern = new RegExp(regex.replace("(?i:'s|'t|'re|'ve|'m|'ll|'d)", "(?:'[sStTmMdD]|'[rR][eE]|'[vV][eE]|'[lL][lL])"), "gu")
    ranks = new Map(row.model.merges.map(([a, b], rank) => [a + " " + b, rank]))
    return
  }
  let tokens = 0, labels = 0
  for (const {role, content} of row) {
    const text = (role + "\n" + content).normalize("NFC")
    const pieces = text.match(pattern) || []
    if (pieces.join("") !== text) throw Error("Incomplete pretokenization")
    let position = 0
    tokens += 3
    for (const piece of pieces) {
      const n = length(piece)
      tokens += n
      if (role === "assistant" && position > role.length) labels += n
      position += piece.length
    }
    if (role === "assistant") labels++
  }
  process.stdout.write(tokens + " " + labels + "\n")
})
