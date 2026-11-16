import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Vitest's "is jsdom installed?" probe walks up past this project and chokes
// on unrelated package.json files in parent folders. jsdom is a pinned
// devDependency here, so the probe adds nothing.
process.env.VITEST_SKIP_INSTALL_CHECKS ??= "1";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: process.env.VITE_API_TARGET ?? "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
  css: {
    postcss: {
      plugins: [],
    },
  },
  build: {
    outDir: "dist",
    sourcemap: false,
  },
  test: {
    environment: "jsdom",
    setupFiles: ["./src/test/setup.js"],
    include: ["src/**/*.test.{js,jsx}"],
    restoreMocks: true,
  },
});
