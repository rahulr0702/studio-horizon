// Runs `vitest run` (extra CLI arguments are passed through).
//
// On Windows, a working directory with a lower-case drive letter ("c:\...",
// common in VS Code terminals) makes Vitest load two copies of itself and fail
// with "Vitest failed to find the runner". Starting it from the same folder
// spelled with an upper-case drive letter avoids that.
import { spawnSync } from "node:child_process";
import { createRequire } from "node:module";
import path from "node:path";

const require = createRequire(import.meta.url);
const upperDrive = (value) => value.replace(/^[a-z]:/, (drive) => drive.toUpperCase());
const cwd = upperDrive(process.cwd());
const vitest = upperDrive(path.join(path.dirname(require.resolve("vitest/package.json")), "vitest.mjs"));
const result = spawnSync(process.execPath, [vitest, "run", ...process.argv.slice(2)], {
  cwd,
  stdio: "inherit",
});
process.exit(result.status ?? 1);
