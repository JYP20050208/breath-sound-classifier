import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/health": "http://127.0.0.1:5000",
      "/models": "http://127.0.0.1:5000",
      "/predict": "http://127.0.0.1:5000",
      "/tasks": "http://127.0.0.1:5000",
      "/history": "http://127.0.0.1:5000",
      "/feedback": "http://127.0.0.1:5000",
      "/metrics": "http://127.0.0.1:5000",
      "/advice": "http://127.0.0.1:5000",
    },
  },
});
