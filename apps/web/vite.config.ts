import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const backend = process.env.WORLDMIND_API_TARGET ?? "http://127.0.0.1:8870";

export default defineConfig({
  plugins: [react()],
  server: {
    strictPort: true,
    proxy: {
      "/api": backend,
      "/ws": { target: backend, ws: true },
      "/health": backend,
      "/ready": backend,
    },
  },
});
