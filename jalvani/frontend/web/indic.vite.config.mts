import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vite'
export default defineConfig({
  build: {
    outDir: '../../deployment/indic_web',
    emptyOutDir: true,
    rollupOptions: { input: fileURLToPath(new URL('./indic.html', import.meta.url)) },
  },
})
