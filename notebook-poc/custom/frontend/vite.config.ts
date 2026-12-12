import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In development (`npm run dev`) the page is served by Vite and the WebSocket
// is proxied to the Python backend on port 8765.
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/ws": { target: "ws://127.0.0.1:8765", ws: true } } },
});
