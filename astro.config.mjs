import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

export default defineConfig({
  site: 'https://kanzaler123.github.io',
  integrations: [mdx()],
  markdown: {
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeKatex],
    shikiConfig: {
      theme: 'tokyo-night',
      wrap: false,
    },
  },
  image: {
    layout: 'constrained',
  },
  vite: {
    build: {
      assetsInlineLimit: 0,
    },
  },
});
