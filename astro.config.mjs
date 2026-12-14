// @ts-check
import { defineConfig } from 'astro/config';
import tailwindcss from '@tailwindcss/vite';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

const site = process.env.SITE_URL || 'https://devzvn.github.io';
const base = process.env.BASE_PATH || '/';

export default defineConfig({
  site,
  base,
  vite: {
    plugins: [tailwindcss()],
  },
  markdown: {
    remarkPlugins: [remarkMath],
    rehypePlugins: [[rehypeKatex, { throwOnError: true }]],
    shikiConfig: {
      theme: 'github-dark-default',
      wrap: true,
    },
  },
});
