import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The client talks to the backend over a same-origin /ws, proxied in dev so
// there is no CORS or port juggling in the browser.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/ws": { target: "ws://127.0.0.1:8000", ws: true },
      "/health": { target: "http://127.0.0.1:8000" },
    },
  },
});
