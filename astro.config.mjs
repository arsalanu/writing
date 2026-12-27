import { defineConfig } from 'astro/config';
import expressiveCode from 'astro-expressive-code';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import remarkSmartypants from 'remark-smartypants';

export default defineConfig({
  site: 'https://arsalanu.github.io',
  base: '/writing/',
  integrations: [
    expressiveCode({
      themes: ['github-light', 'github-dark'],
      // Follow the article page's own theme switch, not the OS setting.
      useDarkModeMediaQuery: false,
      themeCssSelector: (theme) => `[data-theme='${theme.type}']`,
      styleOverrides: {
        borderRadius: '4px',
        borderWidth: '0',
        borderColor: 'transparent',
        codeBackground: 'var(--code-bg)',
        frames: {
          editorBackground: 'var(--code-bg)',
          terminalBackground: 'var(--code-bg)',
          shadowColor: 'transparent',
        },
        codeFontFamily: "ui-monospace, 'SF Mono', Menlo, Consolas, monospace",
        codeFontSize: '0.73rem',
        codeLineHeight: '1.6',
        uiFontFamily: "'Helvetica Neue', Helvetica, Arial, sans-serif",
      },
    }),
  ],
  markdown: {
    remarkPlugins: [remarkMath, remarkSmartypants],
    rehypePlugins: [rehypeKatex],
    smartypants: false,
  },
});
