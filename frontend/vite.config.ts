/// <reference types="vitest" />
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The browser only ever talks to /api on its own origin; Vite forwards it to the backend.
// Defaults are for running natively (backend on loopback); docker-compose.yml overrides both
// so the frontend container reaches the backend container by its service name.
const apiProxyTarget = process.env.VITE_API_PROXY_TARGET ?? "http://127.0.0.1:8000";
const devHost = process.env.VITE_DEV_HOST ?? "127.0.0.1";

export default defineConfig({
  plugins: [react()],
  server: {
    host: devHost,
    port: 5173,
    proxy: { "/api": { target: apiProxyTarget, changeOrigin: false } },
  },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: ["./src/setupTests.ts"],
  },
});
