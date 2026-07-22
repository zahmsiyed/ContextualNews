import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  // The API CORS allowlist expects the frontend to stay on port 5173.
  server: { strictPort: true },
})
