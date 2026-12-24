// List the installed page packages and their declared licences.
// Usage: node scripts/list-licenses.mjs > LICENSES.md
import fs from "node:fs";
import path from "node:path";

const root = process.cwd();
const lock = JSON.parse(fs.readFileSync(path.join(root, "package-lock.json"), "utf8"));
const packages = lock.packages ?? {};
const rows = [];

for (const [key, entry] of Object.entries(packages)) {
  if (!key.startsWith("node_modules/")) {
    continue;
  }
  const manifestPath = path.join(root, key, "package.json");
  let license = "UNKNOWN";
  try {
    const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
    if (typeof manifest.license === "string") {
      license = manifest.license;
    } else if (manifest.license && typeof manifest.license.type === "string") {
      license = manifest.license.type;
    } else if (Array.isArray(manifest.licenses)) {
      license = manifest.licenses.map((item) => item.type).join(", ");
    }
  } catch {
    license = "UNKNOWN";
  }
  if (license === "UNKNOWN" && typeof entry.license === "string") {
    license = entry.license;
  }
  const marker = "node_modules/";
  const fallbackName = key.slice(key.lastIndexOf(marker) + marker.length);
  rows.push({
    name: entry.name ?? fallbackName,
    version: entry.version ?? "",
    license,
    scope: entry.dev ? "dev" : "production",
  });
}

const unique = new Map();
for (const row of rows) {
  const key = `${row.name}@${row.version}`;
  if (!unique.has(key)) {
    unique.set(key, row);
  }
}
const sorted = [...unique.values()].sort((left, right) =>
  left.name === right.name
    ? left.version.localeCompare(right.version)
    : left.name.localeCompare(right.name),
);

const lines = [
  "# Frontend package licences",
  "",
  "Generated from the installed packages and package-lock.json by",
  "`npm run licenses` (node scripts/list-licenses.mjs). Versions are pinned in",
  "package.json and package-lock.json.",
  "",
  "| Package | Version | Licence | Scope |",
  "| --- | --- | --- | --- |",
  ...sorted.map((row) => `| ${row.name} | ${row.version} | ${row.license} | ${row.scope} |`),
  "",
];
process.stdout.write(lines.join("\n"));
