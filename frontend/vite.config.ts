import { existsSync } from 'node:fs'
import { join } from 'node:path'
import { defineConfig, type Plugin } from 'vite'
import react from '@vitejs/plugin-react'

const instance = process.env.LUNA_SERVICE_INSTANCE
const directory = process.env.LUNA_SERVICE_DIR

function managedService(): Plugin {
  return {
    name: 'luna-service',
    apply: 'serve',
    configureServer(server) {
      if (!instance || !directory || !/^[0-9a-f]{32}$/.test(instance)) return
      const stop = join(directory, instance + '.stop')
      const timer = setInterval(() => {
        if (!existsSync(stop)) return
        clearInterval(timer)
        void server.close()
      }, 200)
      timer.unref()
      server.httpServer?.once('close', () => clearInterval(timer))
      server.middlewares.use((req, res, next) => {
        if (req.url === '/@vite/client') res.setHeader('X-Luna-Instance', instance)
        next()
      })
    },
  }
}

export default defineConfig({
  plugins: [react(), managedService()],
  server: {
    host: '127.0.0.1',
    port: 5173,
    proxy: {
      '/api': { target: process.env.LUNA_BACKEND_URL || 'http://127.0.0.1:8000', changeOrigin: true },
    },
  },
  build: {
    outDir: 'dist',
    sourcemap: false,
  },
})
