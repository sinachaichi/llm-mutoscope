import { useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { useI18n } from "../i18n";

/** Reviewer mode: tag or comment on any paragraph, heading, list item or table. Stored in localStorage, exportable as Markdown. */
type Note = { id: string; lesson: string; lang: string; snippet: string; tags: string[]; text: string; ts: number };

const TAGS: { id: string; en: string }[] = [
  { id: "confusing", en: "Confusing" },
  { id: "prereq", en: "Uses an unexplained concept" },
  { id: "wrong", en: "Looks wrong" },
  { id: "tone", en: "Tone" },
  { id: "simpler", en: "Make it simpler" },
  { id: "visual", en: "Needs a visual" },
  { id: "good", en: "Good" },
];
const SEL = "article p, article li, article h2, article h3, article table, article .walk-text, article .q-text";
const STOP = "button, input, select, textarea, a, label, svg, .rv-ui";
const KEY = "review-notes";

const norm = (s: string) => s.replace(/\s+/g, " ").trim();
const hash = (s: string) => { let h = 5381; for (let i = 0; i < s.length; i++) h = ((h << 5) + h + s.charCodeAt(i)) | 0; return (h >>> 0).toString(36); };
const blockId = (el: Element) => hash(norm(el.textContent || "").slice(0, 90));
const load = (): Note[] => { try { return JSON.parse(localStorage.getItem(KEY) || "[]"); } catch { return []; } };

export function Review({ lesson }: { lesson: string }) {
  const { lang } = useI18n();
  const [on, setOn] = useState(false);
  const [notes, setNotes] = useState<Note[]>(load);
  const [target, setTarget] = useState<{ el: Element; id: string } | null>(null);
  const [draft, setDraft] = useState<{ tags: string[]; text: string }>({ tags: [], text: "" });
  const [copied, setCopied] = useState(false);
  const hover = useRef<Element | null>(null);

  useEffect(() => { try { localStorage.setItem(KEY, JSON.stringify(notes)); } catch { /* ignore */ } }, [notes]);
  useEffect(() => { document.body.classList.toggle("rv-on", on); return () => document.body.classList.remove("rv-on"); }, [on]);
  useEffect(() => { setTarget(null); }, [lesson]);

  // mark annotated blocks (re-applied when the content changes)
  useEffect(() => {
    const mine = new Map(notes.filter((n) => n.lesson === lesson).map((n) => [n.id, n]));
    const apply = () => {
      document.querySelectorAll(SEL).forEach((el) => {
        const n = mine.get(blockId(el));
        if (n) { el.setAttribute("data-rv", n.tags.includes("good") && n.tags.length === 1 ? "good" : "bad"); el.setAttribute("title", "Note: " + (n.text || n.tags.join(", "))); }
        else if (el.hasAttribute("data-rv")) { el.removeAttribute("data-rv"); el.removeAttribute("title"); }
      });
    };
    apply();
    const art = document.querySelector("article");
    if (!art) return;
    const mo = new MutationObserver(() => apply());
    mo.observe(art, { childList: true, subtree: true });
    return () => mo.disconnect();
  }, [notes, lesson]);

  useEffect(() => {
    if (!on) { setTarget(null); return; }
    const pick = (t: EventTarget | null) => {
      const node = t as Element | null;
      if (!node || !node.closest || node.closest(STOP)) return null;
      return node.closest(SEL);
    };
    const over = (e: MouseEvent) => {
      const el = pick(e.target);
      if (hover.current && hover.current !== el) hover.current.classList.remove("rv-hover");
      hover.current = el;
      el?.classList.add("rv-hover");
    };
    const click = (e: MouseEvent) => {
      if ((e.target as Element).closest?.(".rv-ui")) return;
      const el = pick(e.target);
      if (!el) return;
      e.preventDefault();
      const id = blockId(el);
      const ex = notes.find((n) => n.lesson === lesson && n.id === id);
      setDraft({ tags: ex?.tags ?? [], text: ex?.text ?? "" });
      setTarget({ el, id });
    };
    document.addEventListener("mouseover", over);
    document.addEventListener("click", click, true);
    return () => { document.removeEventListener("mouseover", over); document.removeEventListener("click", click, true); hover.current?.classList.remove("rv-hover"); };
  }, [on, notes, lesson]);

  const save = () => {
    if (!target) return;
    const { id, el } = target;
    setNotes((ns) => {
      const rest = ns.filter((n) => !(n.lesson === lesson && n.id === id));
      if (!draft.tags.length && !draft.text.trim()) return rest;
      return [...rest, { id, lesson, lang, snippet: norm(el.textContent || "").slice(0, 160), tags: draft.tags, text: draft.text.trim(), ts: Date.now() }];
    });
    setTarget(null);
  };
  const remove = () => { if (target) setNotes((ns) => ns.filter((n) => !(n.lesson === lesson && n.id === target.id))); setTarget(null); };

  const markdown = useMemo(() => {
    const by = new Map<string, Note[]>();
    notes.forEach((n) => by.set(n.lesson, [...(by.get(n.lesson) ?? []), n]));
    return [...by.entries()].map(([k, ns]) =>
      `## ${k}\n` + ns.map((n) => `- [${n.tags.map((t) => TAGS.find((x) => x.id === t)?.en ?? t).join(", ") || "note"}] "${n.snippet}"${n.text ? `\n  > ${n.text.replace(/\n/g, "\n  > ")}` : ""}`).join("\n")).join("\n\n");
  }, [notes]);
  const copy = async () => { try { await navigator.clipboard.writeText(markdown); setCopied(true); setTimeout(() => setCopied(false), 1500); } catch { window.prompt("Copy:", markdown); } };
  const download = () => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([markdown], { type: "text/markdown" }));
    a.download = "review-notes.md"; a.click();
  };

  const L = (en: string) => en;
  const rect = target?.el.getBoundingClientRect();
  const popStyle: React.CSSProperties | undefined = rect
    ? { top: Math.min(Math.max(rect.bottom + 8, 8), window.innerHeight - 330), left: Math.min(Math.max(rect.left, 8), window.innerWidth - Math.min(380, window.innerWidth - 16) - 8) }
    : undefined;

  return (
    <>
      <button className={"pill rv-ui" + (on ? " rv-active" : "")} onClick={() => setOn(!on)}>✎ {on ? "Review: on" : "Review"}</button>
      {createPortal(
        <>
          {on && (
            <div className="rv-bar rv-ui">
              <span>{L(`${notes.length} notes`)} · {L("click any paragraph")}</span>
              <button className="pill" onClick={copy} disabled={!notes.length}>{copied ? L("Copied") : L("Copy all")}</button>
              <button className="pill" onClick={download} disabled={!notes.length}>{L("Download .md")}</button>
              <button className="pill" onClick={() => { if (notes.length && window.confirm(L("Delete all notes?"))) setNotes([]); }} disabled={!notes.length}>{L("Clear")}</button>
            </div>
          )}
          {on && target && (
            <div className="rv-pop rv-ui" style={popStyle}>
              <div className="rv-snip">{norm(target.el.textContent || "").slice(0, 90)}…</div>
              <div className="rv-tags">
                {TAGS.map((t) => (
                  <button key={t.id} className={"rv-tag" + (draft.tags.includes(t.id) ? " on" : "")}
                    onClick={() => setDraft((d) => ({ ...d, tags: d.tags.includes(t.id) ? d.tags.filter((x) => x !== t.id) : [...d.tags, t.id] }))}>{t.en}</button>
                ))}
              </div>
              <textarea autoFocus value={draft.text} onChange={(e) => setDraft((d) => ({ ...d, text: e.target.value }))} placeholder={L("What did you not understand, or what should change?")} />
              <div className="rv-actions">
                <button className="btn primary" onClick={save}>{L("Save")}</button>
                <button className="btn" onClick={() => setTarget(null)}>{L("Cancel")}</button>
                <button className="btn" onClick={remove}>{L("Delete")}</button>
              </div>
            </div>
          )}
        </>,
        document.body,
      )}
    </>
  );
}
