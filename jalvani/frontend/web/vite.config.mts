import {defineConfig} from 'vite'
import tailwind from '@tailwindcss/vite'
export default defineConfig({plugins:[tailwind()],build:{outDir:'../../deployment/web',emptyOutDir:false},server:{proxy:{'/predict':'http://127.0.0.1:7860'}}})
