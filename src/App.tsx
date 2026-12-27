import { Component, Suspense, useEffect, useState, type ReactNode } from "react";
import { go, useRoute } from "./router";
import { ui, useI18n } from "./i18n";
import { findLesson, sessions } from "./lessons";
import { Bidi } from "./components/ui";
import { Review } from "./components/Review";
import { About } from "./About";
import { LINKEDIN, PROFILE, REPO } from "./links";

const read = (): Record<string, boolean> => {
  try { return JSON.parse(localStorage.getItem("done") || "{}"); } catch { return {}; }
};

const reviewMode = () => {
  try { return localStorage.getItem("review-mode") === "1"; } catch { return false; }
};

function Logo() {
  return (
    <svg width="26" height="26" viewBox="0 0 26 26" aria-hidden>
      <polygon points="13,2 24,8 13,14 2,8" fill="var(--accent)" />
      <polygon points="2,8 13,14 13,25 2,19" fill="var(--accent)" style={{ filter: "brightness(.8)" }} />
      <polygon points="24,8 13,14 13,25 24,19" fill="var(--accent)" style={{ filter: "brightness(.62)" }} />
    </svg>
  );
}

// a lesson file can fail to load: no network, or the site was updated while this tab was open
class LoadGuard extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  render() {
    if (!this.state.failed) return this.props.children;
    return <p role="alert">This lesson did not load. <button className="btn" onClick={() => location.reload()}>Reload the page</button></p>;
  }
}

export function App() {
  const route = useRoute();
  const { t } = useI18n();
  const [dark, setDark] = useState(() => {
    try { const s = localStorage.getItem("theme"); if (s) return s === "dark"; } catch { /* ignore */ }
    return matchMedia("(prefers-color-scheme: dark)").matches;
  });
  const [done, setDone] = useState(read);
  const [menu, setMenu] = useState(false);
  useEffect(() => {
    setMenu(false);
    scrollTo({ top: 0, behavior: "instant" }); // every page starts at its top, however it was reached
  }, [route.join("/")]);
  // Draw every visual at its natural size so text has one size across the site.
  useEffect(() => {
    const fit = () => document.querySelectorAll<SVGSVGElement>("article svg[viewBox]:not(.katex svg)").forEach((s) => {
      const vb = s.viewBox.baseVal;
      if (vb && vb.width > 0 && s.dataset.fit !== String(vb.width)) {
        s.style.width = vb.width + "px";
        // on phones a wide figure stops shrinking here and scrolls instead, so its labels stay readable
        if (vb.width >= 400) s.style.setProperty("--svg-min", Math.round(vb.width * 0.8) + "px");
        else s.style.removeProperty("--svg-min");
        s.dataset.fit = String(vb.width);
      }
    });
    fit();
    const mo = new MutationObserver(fit);
    mo.observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ["viewBox"] });
    return () => mo.disconnect();
  }, []);
  useEffect(() => {
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    try { localStorage.setItem("theme", dark ? "dark" : "light"); } catch { /* ignore */ }
  }, [dark]);

  const found = route.length === 2 ? findLesson(route[0], route[1]) : null;
  const page = route[0] === "about" ? "About" : found ? t(found.lesson.title) : "";
  useEffect(() => {
    document.title = page ? `${page} · ${t(ui.appName)}` : t(ui.appName);
  }, [page]);
  useEffect(() => {
    if (!found) return;
    const key = `${found.session.id}/${found.lesson.slug}`;
    setDone((d) => {
      const n = { ...d, [key]: true };
      try { localStorage.setItem("done", JSON.stringify(n)); } catch { /* ignore */ }
      return n;
    });
  }, [found?.session.id, found?.lesson.slug]);

  const next = found && (found.session.lessons[found.index + 1] ?? null);
  const prev = found && (found.session.lessons[found.index - 1] ?? null);

  return (
    <div className="layout">
      {menu && <div className="scrim" onClick={() => setMenu(false)} />}
      <aside className={"side" + (menu ? " open" : "")}>
        <a className="brand" href="#/">
          <Logo /> {t(ui.appName)}
        </a>
        <a href="#/about" className={"lesson-link" + (route[0] === "about" ? " on" : "")} style={{ marginBottom: 14 }}>About and contact</a>
        {sessions.map((s) => (
          <div key={s.id} className={"sess" + (s.lessons.length ? "" : " locked")}>
            <div className="sess-title">
              <span>{t(ui.session)} {s.num}: <Bidi text={t(s.title)} /></span>
              {!s.lessons.length && <span>{t(ui.soon)}</span>}
            </div>
            {s.lessons.map((ls) => (
              <a key={ls.slug} href={`#/${s.id}/${ls.slug}`} className={"lesson-link" + (found?.lesson === ls ? " on" : "")}>
                <span className="n">{ls.slug}</span> <span><Bidi text={t(ls.title)} /></span>
                {done[`${s.id}/${ls.slug}`] && <span className="tick">✓</span>}
              </a>
            ))}
          </div>
        ))}
      </aside>

      <main className="main">
        <div className="topbar">
          <button className="pill menu-btn" aria-label="menu" onClick={() => setMenu(true)}>☰</button>
          {found && (new URLSearchParams(location.search).has("review") || reviewMode()) && <Review lesson={`${found.session.id}/${found.lesson.slug}`} />}
          <button className="pill" onClick={() => setDark(!dark)}>{dark ? t(ui.light) : t(ui.dark)}</button>
          <a className={"pill about-btn" + (route[0] === "about" ? " rv-active" : "")} href="#/about">About</a>
          <a className="pill icon-btn" href={PROFILE} target="_blank" rel="noreferrer" aria-label="GitHub" title="GitHub">
            <svg width="18" height="18" viewBox="0 0 16 16" fill="currentColor" aria-hidden><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z" /></svg>
          </a>
          <a className="pill icon-btn" href={LINKEDIN} target="_blank" rel="noreferrer" aria-label="LinkedIn" title="LinkedIn">
            <svg width="18" height="18" viewBox="0 0 16 16" fill="currentColor" aria-hidden><path d="M0 1.15C0 .51.53 0 1.18 0h13.64C15.47 0 16 .51 16 1.15v13.7c0 .64-.53 1.15-1.18 1.15H1.18C.53 16 0 15.49 0 14.85V1.15zM4.94 13.4V6.17H2.54v7.23h2.4zM3.74 5.18c.84 0 1.36-.55 1.36-1.25-.02-.71-.52-1.25-1.34-1.25-.82 0-1.36.54-1.36 1.25 0 .7.52 1.25 1.33 1.25h.01zM8.66 13.4V9.36c0-.22.02-.43.08-.59.17-.43.57-.88 1.23-.88.87 0 1.22.66 1.22 1.64v3.87h2.4V9.25c0-2.22-1.18-3.25-2.76-3.25-1.27 0-1.85.7-2.17 1.19v.02h-.02l.02-.02V6.17h-2.4c.03.68 0 7.23 0 7.23h2.4z" /></svg>
          </a>
        </div>

        {route[0] === "about" ? (
          <About />
        ) : found ? (
          <article key={`${found.session.id}/${found.lesson.slug}`}>
            <div className="muted small">{t(ui.session)} {found.session.num} · {t(found.session.title)} · {found.index + 1}/{found.session.lessons.length}</div>
            <h1><Bidi text={t(found.lesson.title)} /></h1>
            <p className="lead"><Bidi text={t(found.lesson.summary)} /></p>
            <LoadGuard>
              <Suspense fallback={<p className="muted" role="status">Loading…</p>}>
                <found.lesson.Body />
              </Suspense>
            </LoadGuard>
            <div className="lesson-nav">
              {prev ? <a className="btn" href={`#/${found.session.id}/${prev.slug}`} onClick={() => scrollTo({ top: 0 })}>{t(ui.prevLesson)}: {t(prev.title)}</a> : <span />}
              {next ? <a className="btn primary" href={`#/${found.session.id}/${next.slug}`} onClick={() => scrollTo({ top: 0 })}>{t(ui.nextLesson)}: {t(next.title)}</a> : <span />}
            </div>
          </article>
        ) : (
          <Home />
        )}
        <div className="foot">{t(ui.disclaimer)} <a href="#/about">About</a> · <a href={LINKEDIN} target="_blank" rel="noreferrer">LinkedIn</a> · <a href={REPO} target="_blank" rel="noreferrer">GitHub</a></div>
      </main>
    </div>
  );
}

function Home() {
  const { t } = useI18n();
  return (
    <div>
      <h1>{t(ui.appName)}</h1>
      <p className="lead">{t(ui.tagline)}</p>
      <button className="btn primary" onClick={() => go("transformers/1")}>{t(ui.start)}</button>
      <div className="hero-grid">
        {sessions.map((s) => (
          <a key={s.id} className={"hero-card" + (s.lessons.length ? "" : " locked")} href={s.lessons.length ? `#/${s.id}/1` : undefined}>
            <div className="k">{t(ui.session)} {s.num} · {s.date}</div>
            <h3 style={{ margin: "4px 0" }}><Bidi text={t(s.title)} /></h3>
            <div className="muted small">{t(s.topics)}</div>
            <div className="small" style={{ marginTop: 6 }}>{s.lessons.length ? `${s.lessons.length} lessons` : t(ui.soon)}</div>
          </a>
        ))}
      </div>
    </div>
  );
}
