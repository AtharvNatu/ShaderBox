
import { defineConfig } from "vite";
import { fileURLToPath } from "node:url";

export default defineConfig({
    root: ".",

    server: {
        host: "localhost",
        port: 5173,
        strictPort: true
    },

    build: {
        outDir: "dist",
        emptyOutDir: true
    },

    resolve: {
        alias: [{
            find: /^\.\/loader-freetype-extensions\.js$/,
            replacement: fileURLToPath(new URL("./node_modules/@mori2003/jsimgui/build/loader-extensions-freetype.js", import.meta.url))
        }]
    },
    optimizeDeps: { exclude: ["@mori2003/jsimgui"] },
});