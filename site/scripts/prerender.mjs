#!/usr/bin/env node
/**
 * Build-time static prerenderer for SEO & GEO (claude-seo best practices).
 * Renders every chapter of App.jsx into static HTML under site/dist/
 * (dist/index.html + dist/<chapter>/index.html) with unique per-chapter
 * <title>, <meta description>, canonical, Open Graph, Twitter, and Schema.org JSON-LD.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

const ORIGIN = "https://stylometry.russkiykod.com";
const OG_IMAGE = `${ORIGIN}/og-cover.png`;
const REPO_URL = "https://github.com/dmitrymake/stylometric";
const PUBLISHED_DATE = "2026-07-07";
const MODIFIED_DATE = "2026-12-15";

const siteRoot = fileURLToPath(new URL("..", import.meta.url));
const distDir = path.join(siteRoot, "dist");
const templatePath = path.join(distDir, "index.html");
const template = fs.readFileSync(templatePath, "utf8");

function escapeAttr(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll('"', "&quot;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function buildJsonLd(meta, url, isHome) {
  const author = {
    "@type": "Person",
    name: "Дмитрий Пуртов",
    url: "https://github.com/dmitrymake",
  };
  const publisher = {
    "@type": "Organization",
    name: "Русский код",
    url: ORIGIN,
    logo: {
      "@type": "ImageObject",
      url: `${ORIGIN}/brand/logo-mark-color.svg`,
    },
  };
  const article = {
    "@type": "ScholarlyArticle",
    "@id": `${url}#article`,
    headline: meta.headline,
    description: meta.description,
    inLanguage: "ru-RU",
    url,
    mainEntityOfPage: { "@type": "WebPage", "@id": url },
    image: OG_IMAGE,
    author,
    publisher,
    datePublished: PUBLISHED_DATE,
    dateModified: MODIFIED_DATE,
    isAccessibleForFree: true,
    about: meta.keywords,
  };
  const graph = [article];
  if (isHome) {
    graph.push(
      {
        "@type": "WebSite",
        "@id": `${ORIGIN}/#website`,
        name: "Стилометрия русской прозы · Stylo",
        url: `${ORIGIN}/`,
        inLanguage: "ru-RU",
        description: meta.description,
        publisher,
      },
      {
        "@type": "SoftwareSourceCode",
        "@id": `${ORIGIN}/#stylo`,
        name: "Stylo",
        codeRepository: REPO_URL,
        programmingLanguage: "Python",
        license: "https://opensource.org/licenses/MIT",
        author,
        description:
          "Исследовательский инструмент для воспроизводимого сравнения авторской манеры русской прозы (служебные слова, Cosine-Delta, синтаксис, work-balanced LOBO и конформный open-set).",
      },
      {
        "@type": "Dataset",
        "@id": `${ORIGIN}/#datasets`,
        name: "Публичные агрегаты стилометрических проверок Stylo (JSON)",
        description:
          "Агрегированные машинные результаты и контрольные суммы без исходных литературных текстов.",
        url: `${ORIGIN}/evidence/controls.json`,
        license: "https://opensource.org/licenses/MIT",
        creator: author,
      }
    );
  } else {
    graph.push({
      "@type": "BreadcrumbList",
      itemListElement: [
        { "@type": "ListItem", position: 1, name: "Стилометрия русской прозы", item: `${ORIGIN}/` },
        { "@type": "ListItem", position: 2, name: meta.shortTitle, item: url },
      ],
    });
  }
  const safeJson = JSON.stringify({ "@context": "https://schema.org", "@graph": graph }).replaceAll(
    "<",
    "\\u003c"
  );
  return `<script type="application/ld+json">${safeJson}</script>`;
}

function injectPage(baseHtml, { meta, url, isHome, ssrHtml }) {
  let html = baseHtml;
  html = html.replace(/<title>[\s\S]*?<\/title>/, `<title>${escapeAttr(meta.title)}</title>`);
  html = html.replace(
    /<meta name="description" content="[^"]*"\s*\/>/,
    `<meta name="description" content="${escapeAttr(meta.description)}" />`
  );
  html = html.replace(
    /<link rel="canonical" href="[^"]*"\s*\/>/,
    `<link rel="canonical" href="${escapeAttr(url)}" />`
  );
  html = html.replace(
    /<link rel="alternate" hreflang="ru" href="[^"]*"\s*\/>/,
    `<link rel="alternate" hreflang="ru" href="${escapeAttr(url)}" />`
  );
  html = html.replace(
    /<link rel="alternate" hreflang="x-default" href="[^"]*"\s*\/>/,
    `<link rel="alternate" hreflang="x-default" href="${escapeAttr(url)}" />`
  );
  html = html.replace(
    /<meta property="og:title" content="[^"]*"\s*\/>/,
    `<meta property="og:title" content="${escapeAttr(meta.headline)}" />`
  );
  html = html.replace(
    /<meta property="og:description" content="[^"]*"\s*\/>/,
    `<meta property="og:description" content="${escapeAttr(meta.description)}" />`
  );
  html = html.replace(
    /<meta property="og:url" content="[^"]*"\s*\/>/,
    `<meta property="og:url" content="${escapeAttr(url)}" />`
  );
  html = html.replace(
    /<meta name="twitter:title" content="[^"]*"\s*\/>/,
    `<meta name="twitter:title" content="${escapeAttr(meta.headline)}" />`
  );
  html = html.replace(
    /<meta name="twitter:description" content="[^"]*"\s*\/>/,
    `<meta name="twitter:description" content="${escapeAttr(meta.description)}" />`
  );
  html = html.replace("<!-- SEO_JSONLD -->", buildJsonLd(meta, url, isHome));
  html = html.replace("<!-- SSR_HTML -->", ssrHtml);
  return html;
}

const server = await createServer({
  root: siteRoot,
  appType: "custom",
  logLevel: "error",
  server: { middlewareMode: true, hmr: false, ws: false },
  ssr: { noExternal: ["@dmitrymake/rk-ui"] },
});

try {
  const { default: App, CHAPTER_IDS, CHAPTER_META, loadChapterForRender } =
    await server.ssrLoadModule("/src/App.jsx");
  for (const chapter of CHAPTER_IDS) {
    const chapterComponent = await loadChapterForRender(chapter);
    const ssrHtml = renderToStaticMarkup(
      React.createElement(App, { initialChapter: chapter, chapterComponent })
    );
    const meta = CHAPTER_META[chapter];
    if (!meta) throw new Error(`prerender: missing CHAPTER_META for ${chapter}`);
    const isHome = chapter === "framework";
    const url = isHome ? `${ORIGIN}/` : `${ORIGIN}/${chapter}/`;
    const rendered = injectPage(template, { meta, url, isHome, ssrHtml });
    const outPath = isHome ? templatePath : path.join(distDir, chapter, "index.html");
    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    fs.writeFileSync(outPath, rendered, "utf8");
  }
  console.log(`site prerender: OK (${CHAPTER_IDS.length} static HTML routes generated)`);
} finally {
  await server.close();
}
