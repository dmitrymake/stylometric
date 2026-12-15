import { useState, useEffect, useRef } from "react";
import { LogoMark, EditorialArticle } from "@dmitrymake/rk-ui";
import Hero from "./sections/Hero.jsx";
import Problem from "./sections/Problem.jsx";
import Method from "./sections/Method.jsx";
import Results from "./sections/Results.jsx";
import Repro from "./sections/Repro.jsx";
import Limits from "./sections/Limits.jsx";
import Conclusion from "./sections/Conclusion.jsx";
import ChapterState from "./components/ChapterState.jsx";

const SITE_ORIGIN = "https://stylometry.russkiykod.com";

const CHAPTERS = [
  ["framework", "Как это работает"],
  ["sholokhov", "«Тихий Дон»"],
  ["ilfpetrov", "«12 стульев»"],
  ["nikolai", "Дневник Николая II"],
  ["hohol", "«Тарас Бульба»"],
  ["ageev", "«Роман с кокаином»"],
  ["verse", "Ритм стиха Я4"],
];
export const CHAPTER_IDS = Object.freeze(CHAPTERS.map(([id]) => id));

export const CHAPTER_META = Object.freeze({
  framework: {
    shortTitle: "Как это работает",
    title: "Стилометрия русской прозы и стиха — как сравнивают авторскую манеру | Stylo",
    headline: "Как измеряют авторскую манеру русской прозы и стиха",
    description:
      "Стилометрия русской прозы и ритмики стиха: сравниваем служебные слова, синтаксис, пунктуацию и ритм Я4 в шести исследованиях («Тихий Дон», «12 стульев», Дневник Николая II, «Тарас Бульба», «Роман с кокаином», русский Я4 XIX века) и показываем границы метода.",
    keywords: ["стилометрия", "русская проза", "ритм Я4", "атрибуция текста", "Stylo", "Cosine Delta", "служебные слова"],
  },
  sholokhov: {
    shortTitle: "«Тихий Дон»",
    title: "«Тихий Дон»: стилометрический разбор авторства Шолохова и Крюкова | Stylo",
    headline: "«Тихий Дон»: проверка гипотезы о «литературных неграх» и авторстве Крюкова",
    description:
      "Шесть независимых линий стилометрической проверки «Тихого Дона» и корпуса М. А. Шолохова: контроль донской темы, покнижный LOBO, границы open-set и информационный потолок спора с Ф. Д. Крюковым.",
    keywords: ["Тихий Дон", "Шолохов", "Крюков", "авторство Тихого Дона", "стилометрия"],
  },
  ilfpetrov: {
    shortTitle: "«12 стульев»",
    title: "«Двенадцать стульев»: Булгаков, довоенные сольные тексты Ильфа и Петрова и редакция 1928 года | Stylo",
    headline: "«Двенадцать стульев»: сравнение с Булгаковым и разделение сольных рук Ильфа и Петрова",
    description:
      "Проверка версии об участии М. А. Булгакова в дилогии, одножанровое разделение довоенных фельетонов Ильфа (1923–1929) и Петрова (1925–1932), 3-сторонний тест чисто сольных текстов и разбор вырезанных глав редакции 1928 года.",
    keywords: ["12 стульев", "Ильф и Петров", "Булгаков", "Золотой телёнок", "соавторство", "стилометрия"],
  },
  nikolai: {
    shortTitle: "Дневник Николая II",
    title: "Дневник Николая II: проверка подлинности и династический регистр | Stylo",
    headline: "Дневник Николая II: аномалия между дневником и письмами и три проверки подлинности",
    description:
      "Почему стилометрия видит разрыв между дневником и письмами Николая II, как это объясняют сверка автографа 1896 года, проверка камер-фурьерских журналов и дневник Александра III.",
    keywords: ["Дневник Николая II", "подлинность дневников", "Александр III", "стилометрия", "кросс-регистр"],
  },
  hohol: {
    shortTitle: "«Тарас Бульба»",
    title: "«Тарас Бульба» (1842): стилометрическая проверка крупных добавлений Гоголя | Stylo",
    headline: "«Тарас Бульба» 1842 года: чьей рукой написаны добавления к редакции 1835 года",
    description:
      "Сравнение редакций 1835 и 1842 годов «Тараса Бульбы» на служебных словах и Cosine-Delta против современников Гоголя (Анненков, Сомов, Нарежный, Гребёнка) с честным work-balanced аудитом.",
    keywords: ["Тарас Бульба", "Гоголь", "редакция 1842", "Анненков", "Сомов", "стилометрия"],
  },
  ageev: {
    shortTitle: "«Роман с кокаином»",
    title: "«Роман с кокаином» (1934): М. Агеев (Марк Леви) против В. Набокова | Stylo",
    headline: "«Роман с кокаином» (1934): Марк Леви или Владимир Набоков?",
    description:
      "Проверка сорокалетней гипотезы об авторстве Набокова: очищенная 8-авторская эмигрантская панель, прямая верификация с рассказом Марка Леви «Паршивый народ» (1934) по 18 равнодлинным блокам и контроль чистых букв без пунктуации.",
    keywords: ["Роман с кокаином", "М. Агеев", "Марк Леви", "Набоков", "Паршивый народ", "стилометрия"],
  },
  verse: {
    shortTitle: "Ритм стиха Я4",
    title: "Ритм русского Я4 XIX века (Гаспаров–Тарановский): +0.84 бита поверх Stylo | Stylo",
    headline: "Ритм русского четырёхстопного ямба XIX века: сколько авторского сигнала поверх Stylo?",
    description:
      "Проверка теории Гаспарова–Тарановского на 20 поэтах XIX века (199 единиц, 44 952 строки Я4): чистый ритм без рифмы добавляет +0.84 бита поверх Stylo (19/20 поэтов, макро-полнота 0.443 → 0.603), с полным разбором конвенции движка и границ H0′.",
    keywords: ["четырёхстопный ямб", "Гаспаров", "Тарановский", "ритм стиха", "стиховедение", "стилометрия"],
  },
});

const CHAPTER_LOADERS = {
  sholokhov: () => import("./sections/Sholokhov.jsx"),
  ilfpetrov: () => import("./sections/IlfPetrov.jsx"),
  nikolai: () => import("./sections/Nikolai.jsx"),
  hohol: () => import("./sections/Taras.jsx"),
  ageev: () => import("./sections/Ageev.jsx"),
  verse: () => import("./sections/VerseRhythm.jsx"),
};

export function chapterHref(id) {
  return id === "framework" ? "/" : `/${id}/`;
}

export async function loadChapterForRender(chapter) {
  if (!CHAPTER_IDS.includes(chapter)) throw new Error(`unknown chapter: ${chapter}`);
  if (chapter === "framework") return null;
  return (await CHAPTER_LOADERS[chapter]()).default;
}

function readRoute(initialChapter) {
  if (initialChapter !== undefined) {
    if (!CHAPTER_IDS.includes(initialChapter)) throw new Error(`unknown initial chapter: ${initialChapter}`);
    return { chapter: initialChapter, anchor: "" };
  }
  if (typeof window === "undefined") return { chapter: "framework", anchor: "" };
  const rawHash = window.location.hash.slice(1);
  if (rawHash && rawHash !== "main") {
    const [hChapter, hAnchor = ""] = rawHash.split("/");
    if (CHAPTER_IDS.includes(hChapter)) {
      return { chapter: hChapter, anchor: hAnchor };
    }
  }
  const seg = window.location.pathname.replace(/^\/+|\/+$/g, "").split("/")[0];
  const chapter = CHAPTER_IDS.includes(seg) ? seg : "framework";
  const anchor = rawHash && rawHash !== "main" && !rawHash.includes("/") ? rawHash : "";
  return { chapter, anchor };
}

export default function App({ initialChapter, chapterComponent } = {}) {
  const [route, setRoute] = useState(() => readRoute(initialChapter));
  const { chapter, anchor } = route;
  const [loadedChapters, setLoadedChapters] = useState(() =>
    chapterComponent ? { [initialChapter]: chapterComponent } : {}
  );
  const [loadError, setLoadError] = useState(false);
  const Chapter = loadedChapters[chapter];
  const activeChapterRef = useRef(null);
  const chapterRequests = useRef(Object.create(null));
  const chapterIndex = CHAPTER_IDS.indexOf(chapter);
  const nextChapter = chapterIndex + 1 < CHAPTERS.length ? CHAPTERS[chapterIndex + 1] : null;

  const requestChapter = (id) => {
    if (id === "framework") return Promise.resolve(null);
    const pending = chapterRequests.current[id];
    if (pending) return pending;
    const request = loadChapterForRender(id)
      .then((component) => {
        setLoadedChapters((current) => (current[id] ? current : { ...current, [id]: component }));
        return component;
      })
      .catch((error) => {
        if (chapterRequests.current[id] === request) delete chapterRequests.current[id];
        throw error;
      });
    chapterRequests.current[id] = request;
    return request;
  };
  const preloadChapter = (id) => {
    requestChapter(id).catch(() => {});
  };

  const navigateChapter = (event, id) => {
    if (
      event.metaKey ||
      event.ctrlKey ||
      event.shiftKey ||
      event.altKey ||
      event.button !== 0
    ) {
      return;
    }
    event.preventDefault();
    const targetUrl = chapterHref(id);
    if (typeof window !== "undefined" && window.history && window.history.pushState) {
      window.history.pushState({ chapter: id }, "", targetUrl);
    }
    setRoute({ chapter: id, anchor: "" });
  };

  useEffect(() => {
    const handleLocation = () => {
      if (window.location.hash === "#main") return;
      setRoute(readRoute());
    };
    window.addEventListener("hashchange", handleLocation);
    window.addEventListener("popstate", handleLocation);
    return () => {
      window.removeEventListener("hashchange", handleLocation);
      window.removeEventListener("popstate", handleLocation);
    };
  }, []);

  useEffect(() => {
    const meta = CHAPTER_META[chapter] || CHAPTER_META.framework;
    document.title = meta.title;
    const desc = document.querySelector('meta[name="description"]');
    if (desc) desc.setAttribute("content", meta.description);
    const canon = document.querySelector('link[rel="canonical"]');
    if (canon) canon.setAttribute("href", `${SITE_ORIGIN}${chapterHref(chapter)}`);
  }, [chapter]);

  useEffect(() => {
    setLoadError(false);
    if (chapter === "framework" || loadedChapters[chapter]) return;
    let active = true;
    requestChapter(chapter).catch(() => {
      if (active) setLoadError(true);
    });
    return () => {
      active = false;
    };
  }, [chapter, loadedChapters]);

  useEffect(() => {
    const preload = () => {
      for (const id of CHAPTER_IDS) preloadChapter(id);
    };
    if (typeof window.requestIdleCallback === "function") {
      const handle = window.requestIdleCallback(preload, { timeout: 3000 });
      return () => window.cancelIdleCallback(handle);
    }
    const timer = window.setTimeout(preload, 1200);
    return () => window.clearTimeout(timer);
  }, []);

  useEffect(() => {
    if (anchor && chapter !== "framework" && !Chapter) return;
    const centerActiveChapter = () => {
      const activeLink = activeChapterRef.current;
      if (activeLink) {
        const parent = activeLink.parentElement;
        const linkRect = activeLink.getBoundingClientRect();
        const parentRect = parent.getBoundingClientRect();
        parent.scrollLeft +=
          linkRect.left - parentRect.left - (parent.clientWidth - activeLink.clientWidth) / 2;
      }
    };
    const frame = window.requestAnimationFrame(() => {
      centerActiveChapter();
      if (anchor) {
        const target = document.getElementById(anchor);
        for (let parent = target?.parentElement; parent; parent = parent.parentElement) {
          if (parent.tagName === "DETAILS") parent.open = true;
        }
        target?.scrollIntoView({ block: "start", behavior: "instant" });
      } else window.scrollTo({ top: 0, behavior: "instant" });
    });
    window.addEventListener("resize", centerActiveChapter);
    return () => {
      window.cancelAnimationFrame(frame);
      window.removeEventListener("resize", centerActiveChapter);
    };
  }, [chapter, anchor, Chapter]);

  return (
    <div className="shell">
      <a
        className="skip-link"
        href={`#${chapter}/main`}
        onClick={(event) => {
          event.preventDefault();
          const main = document.getElementById("main");
          main?.focus({ preventScroll: true });
          main?.scrollIntoView({ block: "start", behavior: "instant" });
        }}
      >
        К содержанию
      </a>
      <header className="masthead">
        <div className="masthead-brand wrap">
          <a className="rk-brand" href={chapterHref("framework")} onClick={(e) => navigateChapter(e, "framework")}>
            <LogoMark className="rk-brand-mark" size={48} aria-hidden />
            <span className="rk-brand-text">
              <span className="rk-brand-word">Стилометрия</span>
              <span className="rk-brand-tagline-line">Русская проза · исследование авторской манеры</span>
            </span>
          </a>
          <span className="masthead-edition">
            Stylo <span aria-hidden> / </span> Русский код
          </span>
        </div>
        <nav className="chapter-navigation" aria-label="Главы исследования">
          <div className="chapters wrap">
            {CHAPTERS.map(([id, label], index) => (
              <a
                ref={chapter === id ? activeChapterRef : undefined}
                key={id}
                href={chapterHref(id)}
                onClick={(e) => navigateChapter(e, id)}
                onMouseEnter={() => preloadChapter(id)}
                onFocus={() => preloadChapter(id)}
                className={`chapter-btn${chapter === id ? " active" : ""}`}
                aria-current={chapter === id ? "page" : undefined}
              >
                <span className="chapter-number" aria-hidden>
                  {String(index + 1).padStart(2, "0")}
                </span>
                {label}
              </a>
            ))}
          </div>
        </nav>
      </header>
      <main id="main" tabIndex={-1}>
        <EditorialArticle
          className={`site-article ${chapter === "framework" ? "framework-article" : "case-article"}`}
          key={chapter}
        >
          {chapter === "framework" ? (
            <>
              <Hero />
              <Problem />
              <Method />
              <Results />
              <Conclusion />
              <Repro />
              <details className="article-appendix wrap">
                <summary>Границы метода и дополнительные проверки</summary>
                <Limits />
              </details>
            </>
          ) : Chapter ? (
            <Chapter />
          ) : (
            <ChapterState title={CHAPTERS[chapterIndex][1]} failed={loadError} />
          )}
          {nextChapter ? (
            <nav className="chapter-next wrap" aria-label="Продолжить чтение">
              <span>Следующая глава</span>
              <a href={chapterHref(nextChapter[0])} onClick={(e) => navigateChapter(e, nextChapter[0])}>
                {nextChapter[1]} <span aria-hidden>→</span>
              </a>
            </nav>
          ) : (
            <nav className="chapter-next wrap" aria-label="Вернуться к началу">
              <span>В начало</span>
              <a href={chapterHref("framework")} onClick={(e) => navigateChapter(e, "framework")}>
                {CHAPTERS[0][1]} <span aria-hidden>↑</span>
              </a>
            </nav>
          )}
        </EditorialArticle>
      </main>
      <footer className="foot">
        <div className="wrap">
          <span>Дмитрий Пуртов × Русский код</span>
          <a href="https://github.com/dmitrymake/stylometric" target="_blank" rel="noopener noreferrer">
            Исходный код ↗
          </a>
          <a href="/llms.txt">llms.txt</a>
          <span>2026</span>
        </div>
      </footer>
    </div>
  );
}
