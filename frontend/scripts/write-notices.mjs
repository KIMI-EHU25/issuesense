// Collect the licence texts of the packages that are part of the built page.
// Usage: node scripts/write-notices.mjs > public/THIRD_PARTY_LICENSES.txt
import fs from "node:fs";
import path from "node:path";

const root = process.cwd();
const lock = JSON.parse(fs.readFileSync(path.join(root, "package-lock.json"), "utf8"));
const lines = [
  "The IssueSense page contains code of the following packages.",
  "Their licences require these notices.",
];

const shipped = Object.entries(lock.packages ?? {})
  .filter(([key, entry]) => key.startsWith("node_modules/") && !entry.dev)
  .sort(([left], [right]) => left.localeCompare(right));

for (const [key, entry] of shipped) {
  const folder = path.join(root, key);
  const file = fs.readdirSync(folder).find((name) => /^licen[cs]e(\.|$)/i.test(name));
  if (!file) {
    throw new Error(`no licence file in ${key}`);
  }
  const name = key.slice(key.lastIndexOf("node_modules/") + "node_modules/".length);
  const text = fs.readFileSync(path.join(folder, file), "utf8").trim();
  lines.push("", "=".repeat(72), `${name} ${entry.version}`, "=".repeat(72), "", text);
}

process.stdout.write(`${lines.join("\n")}\n`);
