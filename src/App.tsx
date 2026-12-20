import { useEffect, useState } from "react";
import { go, useRoute } from "./router";
import { ui, useI18n } from "./i18n";
import { findLesson, sessions } from "./lessons";
import { Bidi } from "./components/ui";
import { Review } from "./components/Review";

const read = (): Record<string, boolean> => {
  try { return JSON.parse(localStorage.getItem("done") || "{}"); } catch { return {}; }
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

export function App() {
  const route = useRoute();
  const { t } = useI18n();
  const [dark, setDark] = useState(() => {
    try { const s = localStorage.getItem("theme"); if (s) return s === "dark"; } catch { /* ignore */ }
    return matchMedia("(prefers-color-scheme: dark)").matches;
  });
  const [done, setDone] = useState(read);
  const [menu, setMenu] = useState(false);
  useEffect(() => setMenu(false), [route.join("/")]);
  useEffect(() => {
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    try { localStorage.setItem("theme", dark ? "dark" : "light"); } catch { /* ignore */ }
  }, [dark]);

  const found = route.length === 2 ? findLesson(route[0], route[1]) : null;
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
        <div className="brand" onClick={() => go("")}>
          <Logo /> {t(ui.appName)}
        </div>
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
          {found && (new URLSearchParams(location.search).has("review") || localStorage.getItem("review-mode") === "1") && <Review lesson={`${found.session.id}/${found.lesson.slug}`} />}
          <button className="pill" onClick={() => setDark(!dark)}>{dark ? t(ui.light) : t(ui.dark)}</button>
        </div>

        {found ? (
          <article key={`${found.session.id}/${found.lesson.slug}`}>
            <div className="muted small">{t(ui.session)} {found.session.num} · {t(found.session.title)} · {found.index + 1}/{found.session.lessons.length}</div>
            <h1><Bidi text={t(found.lesson.title)} /></h1>
            <p className="lead"><Bidi text={t(found.lesson.summary)} /></p>
            <found.lesson.Body />
            <div className="lesson-nav">
              {prev ? <a className="btn" href={`#/${found.session.id}/${prev.slug}`} onClick={() => scrollTo({ top: 0 })}>{t(ui.prevLesson)}: {t(prev.title)}</a> : <span />}
              {next ? <a className="btn primary" href={`#/${found.session.id}/${next.slug}`} onClick={() => scrollTo({ top: 0 })}>{t(ui.nextLesson)}: {t(next.title)}</a> : <span />}
            </div>
          </article>
        ) : (
          <Home />
        )}
        <div className="foot">{t(ui.disclaimer)}</div>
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
          <div key={s.id} className={"hero-card" + (s.lessons.length ? "" : " locked")} onClick={() => s.lessons.length && go(`${s.id}/1`)}>
            <div className="k">{t(ui.session)} {s.num} · {s.date}</div>
            <h3 style={{ margin: "4px 0" }}><Bidi text={t(s.title)} /></h3>
            <div className="muted small">{t(s.topics)}</div>
            <div className="small" style={{ marginTop: 6 }}>{s.lessons.length ? `${s.lessons.length} lessons` : t(ui.soon)}</div>
          </div>
        ))}
      </div>
    </div>
  );
}
