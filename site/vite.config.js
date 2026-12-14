import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// base: '/' — корень кастомного домена stylometry.russkiykod.com,
// чтобы предрендеренные пути глав (/sholokhov/, /ageev/, ...) грузили общие ассеты и JSON.
export default defineConfig({
  plugins: [react()],
  base: "/",
  build: { outDir: "dist", assetsInlineLimit: 0 },
});
