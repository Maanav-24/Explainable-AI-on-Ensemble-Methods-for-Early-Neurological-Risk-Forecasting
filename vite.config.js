import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  server: {
    port: 3000,
    open: true,
    proxy: {
      '/predict': 'http://localhost:8000',
      '/explain': 'http://localhost:8000',
      '/model-info': 'http://localhost:8000',
      '/model-performance': 'http://localhost:8000',
      '/counterfactual': 'http://localhost:8000',
      '/fairness': 'http://localhost:8000',
      '/population-stats': 'http://localhost:8000',
      '/history': 'http://localhost:8000',
      '/report': 'http://localhost:8000',
    },
  },
});
