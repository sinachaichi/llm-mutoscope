import { useMemo, useState } from "react";
import { Card, Rich, Walkthrough, l, type WalkStep, Bidi } from "../components/ui";
import { useI18n } from "../i18n";
import { encodeWord, learn, type Corpus, type Merge } from "../lib/bpe";
import { BatchPadding, ByteView, CostExplorer, LetterBlind, WhyCut } from "./visuals";

const CORP = "the lower the newer the newest the widest low lower";

const DEMO = "low ".repeat(5) + "lower ".repeat(2) + "newest ".repeat(6) + "widest ".repeat(3);
const demo = learn(DEMO, 7);

function BpeViz({ k }: { k: number }) {
  const state: Corpus = demo.states[k];
  const justMade = k > 0 ? demo.merges[k - 1].pair.join("") : null;
  const vocab = new Set<string>();
  for (const w of demo.states[0].keys()) w.split(" ").forEach((s) => vocab.add(s));
  demo.merges.slice(0, k).forEach((m) => vocab.add(m.pair.join("")));
  return (
    <div style={{ padding: 8 }}>
      <table className="mat" style={{ width: "100%" }}>
        <tbody>
          {[...state].map(([w, f]) => (
            <tr key={w}>
              <th style={{ width: 50 }}>×{f}</th>
              <td style={{ textAlign: "start" }}>
                <div className="chips">
                  {w.split(" ").map((tk, i) => (
                    <span key={i} className={"chip tok" + (tk === justMade ? " new" : "")}>{tk}</span>
                  ))}
                </div>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="small muted" style={{ marginTop: 10 }} dir="ltr">vocab size = {vocab.size}</div>
      <div className="chips" style={{ marginTop: 4 }}>
        {[...vocab].map((v) => <span key={v} className={"chip" + (v === justMade ? " new" : "")}>{v}</span>)}
      </div>
    </div>
  );
}

const steps: WalkStep[] = [
  {
    text: l(
      "Start from characters. Each word is split into characters plus an end-of-word marker `_`, so merges can never cross word boundaries. The vocabulary is just these characters. The ×N column is how often each word appears in the corpus."),
  },
  ...demo.merges.map((m: Merge, i: number): WalkStep => ({
    text: l(
      `Count every adjacent pair across the corpus, weighted by word frequency. The most frequent is \`${m.pair[0]}\` + \`${m.pair[1]}\` with ${m.count} occurrences${i === 0 ? " (ties are broken by first occurrence)" : ""}. Merge it into the new token \`${m.pair.join("")}\`. The vocabulary grows by exactly one entry.`),
  })),
];


function Timeline() {
  const eras: [string, string][] = [
    ["2010s", "Task-specific NLP models (sentiment, translation, named entities), mostly recurrent networks"],
    ["2017", "The Transformer: \"Attention Is All You Need\" (Vaswani et al.)"],
    ["2022", "ChatGPT: the \"conversational\" era"],
    ["Now", "The \"agentic\" era: coding agents that plan, call tools and act"],
  ];
  return (
    <Card title={l("Where this fits")}>
      <div className="row" style={{ alignItems: "stretch", gap: 10 }}>
        {eras.map((e, i) => (
          <div key={i} className="grow" style={{ border: "1px solid var(--line)", borderRadius: 10, padding: "8px 12px", background: "var(--bg)", minWidth: 160 }}>
            <div style={{ color: "var(--accent)", fontWeight: 700 }}><Bidi text={e[0]} /></div>
            <div className="small"><Bidi text={e[1]} /></div>
          </div>
        ))}
      </div>
    </Card>
  );
}

/* ---------- the story: what are we building, and where does tokenization sit? ---------- */
function Pipeline() {
  const { t } = useI18n();
  const stages: { title: string; ex: string; lesson: string; hot?: boolean }[] = [
    { title: "text", ex: "A cute teddy bear", lesson: "" },
    { title: "tokenizer", ex: "A|cute|teddy bear", lesson: "lesson 1", hot: true },
    { title: "ids", ex: "[3, 4, 5]", lesson: "lesson 1", hot: true },
    { title: "embeddings", ex: "3 vectors", lesson: "lessons 2-3" },
    { title: "Transformer", ex: "the model", lesson: "lessons 4-5" },
    { title: "next token", ex: "P(is) = 0.4 ...", lesson: "lesson 6" },
  ];
  const w = 98, gap = 12;
  return (
    <Card>
      <p>
        <Rich text={t(l(
          "A large language model, such as the chatbots we now use every day, does something that looks simple from outside: it takes text in and gives text back. Translation is the same kind of task. Give it \"A cute teddy bear is reading.\" and it should write the French translation; in a chat, it continues the conversation one word at a time. Inside, though, these models are neural networks, and a network can only add and multiply numbers. Between the text we see and the numbers a network can work with, there is a gap."))} />
      </p>
      <p>
        <Rich text={t(l(
          "Everything in this session is about closing that gap, one step at a time. First the text becomes numbers. Then each number becomes a vector that carries the meaning of that piece of text. After that we look at how these vectors can look at one another, so that the model can tell which word relates to which, and finally we assemble everything into a model called the Transformer, the architecture behind today's LLMs. The figure below shows the whole road; we are standing at its very start."))} />
      </p>
      <svg viewBox={`0 0 ${stages.length * (w + gap) + 8} 100`} width="100%" style={{ maxWidth: 660, direction: "ltr" }}>
        <defs><marker id="pa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="var(--muted)" /></marker></defs>
        {stages.map((s, i) => {
          const x = 4 + i * (w + gap);
          return (
            <g key={i}>
              {i > 0 && <line x1={x - gap + 1} y1={34} x2={x - 1} y2={34} stroke="var(--muted)" markerEnd="url(#pa)" />}
              <rect x={x} y={10} width={w} height={48} rx={9} fill={s.hot ? "color-mix(in srgb, var(--accent) 30%, var(--panel))" : "var(--panel)"} stroke={s.hot ? "var(--accent)" : "var(--ink)"} strokeWidth={s.hot ? 2.5 : 1} />
              <text x={x + w / 2} y={30} textAnchor="middle" fontSize="11" fontWeight={700} fill="var(--ink)">{s.title}</text>
              <text x={x + w / 2} y={47} textAnchor="middle" fontSize="7.8" fill="var(--muted)">{s.ex}</text>
              <text x={x + w / 2} y={78} textAnchor="middle" fontSize="9.5" fill={s.hot ? "var(--accent)" : "var(--muted)"}>{s.lesson}</text>
            </g>
          );
        })}
      </svg>
    </Card>
  );
}

function WhyCare() {
  const { t } = useI18n();
  const paras: [string, string][] = [
    [
      "Now that we have seen how a text turns into tokens, it is worth asking what this seemingly small decision affects. Quite a lot. Money first: when a language model is used through an API, both the price and the maximum input length are counted in **tokens**, not words or letters, so the same text cut by two different tokenizers can cost a different amount.",
      "",
    ],
    [
      "Then speed and memory. The model compares every token with every other token (lesson 4 explains how), so a longer sequence is much more expensive, and every token in the vocabulary needs its own vector. Drag the slider to see both effects on real counts.",
      "",
    ],
  ];
  return (
    <Card title={l("What this choice affects")}>
      {paras.map((p, i) => (
        <p key={i} style={i === paras.length - 1 ? { marginBottom: 0 } : undefined}><Rich text={t(l(p[0]))} /></p>
      ))}
    </Card>
  );
}


/* ---------- word vs character vs subword on the same input ---------- */
const corpWords = new Set(CORP.split(/\s+/));
const corpMerges = learn(CORP, 30).merges;

function Granularity() {
  const { t } = useI18n();
  const [text, setText] = useState("the newest lower widest lowest");
  const words = text.trim().split(/\s+/).filter(Boolean);
  const wordTok = words.map((w) => (corpWords.has(w.toLowerCase()) ? w : "[UNK]"));
  const charTok = [...text.trim()].map((c) => (c === " " ? "␣" : c));
  const bpeTok = words.flatMap((w) => encodeWord(w.toLowerCase(), corpMerges));
  const row = (title: string, toks: string[], bad?: (x: string) => boolean) => (
    <div style={{ marginBottom: 12 }}>
      <div className="small muted" dir="ltr">{title}: {toks.length} tokens</div>
      <div className="chips">{toks.map((x, i) => <span key={i} className={"chip" + (bad?.(x) ? " new" : "")} style={bad?.(x) ? { borderColor: "var(--bad)", background: "color-mix(in srgb, var(--bad) 16%, transparent)" } : undefined}>{x}</span>)}</div>
    </div>
  );
  return (
    <Card
      title={l("Try it: three ways to cut the same text")}
      note={l(`All three use the tiny training corpus "${CORP}". Word-level only knows words from that corpus. BPE was trained on it with 30 merges.`)}
    >
      <input type="text" value={text} onChange={(e) => setText(e.target.value)} dir="ltr" />
      <div style={{ marginTop: 12 }}>
        {row("word-level", wordTok, (x) => x === "[UNK]")}
        {row("character-level", charTok)}
        {row("subword (BPE)", bpeTok)}
      </div>
      <p className="small muted"><Rich text={t(l("Words missing from the corpus become [UNK] at word level: the information is lost. Character level never fails but is long. BPE never fails (it falls back to smaller pieces) and stays much shorter than characters."))} /></p>
    </Card>
  );
}

/* ---------- special tokens ---------- */
function Special() {
  const { t } = useI18n();
  return (
    <Card title={l("Special tokens and padding")}>
      <p style={{ marginBottom: 0 }}>
        <Rich text={t(l(
          "Besides subwords the vocabulary holds **special tokens**: `[UNK]` (unknown), `[BOS]` / `[EOS]` (begin / end of sequence, so the model knows where a sequence starts and when to stop generating) and `[PAD]` (padding). Conventions differ between models, but the idea is the same. Padding exists because a model processes many sequences at once as one rectangular table, so shorter ones are filled up to the same length; the filler carries no information and later lessons show how the model is told to ignore it."))} />
      </p>
    </Card>
  );
}

function Playground() {
  const { t } = useI18n();
  const [text, setText] = useState(CORP);
  const [n, setN] = useState(12);
  const [word, setWord] = useState("lowest");
  const { merges } = useMemo(() => learn(text, n), [text, n]);
  const toks = useMemo(() => (word.trim() ? encodeWord(word.trim().split(/\s+/)[0], merges) : []), [word, merges]);
  return (
    <Card title={l("Try it: train your own BPE")}>
      <label className="small muted"><Bidi text={t(l("Training corpus"))} /></label>
      <textarea rows={3} value={text} onChange={(e) => setText(e.target.value)} />
      <div className="row" style={{ marginTop: 10 }}>
        <div className="grow">
          <label className="small muted" dir="ltr">merges: {n} (actual: {merges.length})</label>
          <input type="range" min={0} max={40} value={n} onChange={(e) => setN(+e.target.value)} />
        </div>
        <div className="grow">
          <label className="small muted"><Bidi text={t(l("Word to tokenize (may be unseen)"))} /></label>
          <input type="text" value={word} onChange={(e) => setWord(e.target.value)} dir="ltr" />
        </div>
      </div>
      <p style={{ marginBottom: 4 }}><Bidi text={t(l("Tokens:"))} /></p>
      <div className="chips">{toks.map((x, i) => <span key={i} className="chip new">{x}</span>)}</div>
      <p className="small muted" dir="ltr">{toks.length} tokens for {word.trim().length + 1} symbols</p>
      <p style={{ marginBottom: 4 }}><Bidi text={t(l("Learned merges, in order:"))} /></p>
      <div className="chips">
        {merges.map((m, i) => <span key={i} className="chip">{i + 1}. {m.pair[0]}+{m.pair[1]} ({m.count})</span>)}
      </div>
      <p className="small muted">
        <Bidi text={t(l(
          "Try 0 merges (pure characters), then raise it. Notice how an unseen word still gets tokenized: it falls back to smaller pieces."))} />
      </p>
    </Card>
  );
}

export function Tokenization() {
  const { t } = useI18n();
  return (
    <>
      <Timeline />
      <Pipeline />
      <Card>
        <p>
          <Rich text={t(l(
            "The first job is to turn text into numbers. We cannot give a whole sentence a number, because almost no sentence ever repeats and the model could learn nothing from it. So we cut the text into smaller **tokens** that do repeat. The program that cuts and numbers them is the **tokenizer**; the list of all pieces it knows is its **vocabulary**."))} />
        </p>
        <p>
          <Rich text={t(l(
            "So where do we cut? The three natural choices are whole **words**, single **characters**, or **subwords** in between (\"reading\" becomes \"read\" + \"ing\"). Each one trades vocabulary size against sequence length; the table and the demos below let you see the trade."))} />
        </p>
        <p>
          <Rich text={t(l(
            "**Byte-pair encoding (BPE)** is the classic way to learn subwords from data: start from characters and repeatedly turn the most frequent adjacent pair into a new piece (this step is called a **merge**). Sennrich et al. (2016) adapted it for automatic machine translation systems."))} />
        </p>
      </Card>
      <WhyCut />
      <Card title={l("The three choices side by side")}>
        <table className="mat" style={{ width: "100%" }}>
          <thead>
            <tr><th />{[l("Word"), l("Character"), l("Subword")].map((x, i) => <th key={i}>{t(x)}</th>)}</tr>
          </thead>
          <tbody>
            <tr>
              <th><Bidi text={t(l("Pros"))} /></th>
              <td style={{ textAlign: "start" }}><Bidi text={t(l("Simple, interpretable"))} /></td>
              <td style={{ textAlign: "start" }}><Bidi text={t(l("Robust to casing and misspellings; tiny vocabulary"))} /></td>
              <td style={{ textAlign: "start" }}><Bidi text={t(l("Uses word roots; learned from data"))} /></td>
            </tr>
            <tr>
              <th><Bidi text={t(l("Cons"))} /></th>
              <td style={{ textAlign: "start" }}><Bidi text={t(l("Huge vocabulary; ignores roots; out-of-vocabulary words"))} /></td>
              <td style={{ textAlign: "start" }}><Bidi text={t(l("Much longer sequences, so much slower; embeddings hard to interpret"))} /></td>
              <td style={{ textAlign: "start" }}><Bidi text={t(l("Extra work; efficiency depends on the training corpus"))} /></td>
            </tr>
          </tbody>
        </table>
      </Card>
      <Granularity />
      <Walkthrough steps={steps} render={(i) => <BpeViz k={i} />} />
      <Card title={l("What real LLMs do")}>
        <p>
          <Rich text={t(l(
            "Production tokenizers usually run BPE on **bytes** instead of characters (as in GPT-2), so every possible string can be encoded and no unknown token is needed. Vocabularies range from tens of thousands (GPT-2 has about 50,000) to a few hundred thousand tokens in recent models, with around 200,000 being common. A tokenizer meant for several languages has to be trained on text from all of them, and because one vocabulary is shared by every language, text in a single language can end up with longer sequences than it would under a tokenizer built only for that language. Variants such as WordPiece and Unigram exist, but the idea is the same: a learned subword vocabulary. Token boundaries also explain odd model behavior, for example why counting letters in a word is hard."))} />
        </p>
      </Card>
      <ByteView />
      <WhyCare />
      <CostExplorer />
      <LetterBlind />
      <Playground />
      <Special />
      <BatchPadding />
    </>
  );
}
