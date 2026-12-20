import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// base "./" lets the build work under any GitHub Pages path (user.github.io/repo-name/)
export default defineConfig({
  base: "./",
  plugins: [react()],
  test: { include: ["src/**/*.test.ts"] },
});
