import react from '@vitejs/plugin-react'
import { defineConfig, type Plugin } from 'vite'

function preloadInterLatinFont(): Plugin {
  return {
    name: 'preload-inter-latin-font',
    transformIndexHtml: {
      order: 'post',
      handler(html, ctx) {
        if (!ctx.bundle) {
          return html
        }
        const fontAsset = Object.keys(ctx.bundle).find(
          (name) => name.includes('inter-latin-wght-normal') && name.endsWith('.woff2'),
        )
        if (!fontAsset) {
          return html
        }
        return {
          html,
          tags: [
            {
              tag: 'link',
              attrs: {
                rel: 'preload',
                as: 'font',
                type: 'font/woff2',
                href: `/${fontAsset}`,
                crossorigin: 'anonymous',
              },
              injectTo: 'head',
            },
          ],
        }
      },
    },
  }
}

const API_PROXY = {
  '/api': {
    target: 'http://127.0.0.1:8000',
    changeOrigin: true,
  },
  '/health': {
    target: 'http://127.0.0.1:8000',
    changeOrigin: true,
  },
  '/ready': {
    target: 'http://127.0.0.1:8000',
    changeOrigin: true,
  },
}

export default defineConfig({
  plugins: [react(), preloadInterLatinFont()],
  server: {
    proxy: API_PROXY,
  },
  preview: {
    proxy: API_PROXY,
  },
})
