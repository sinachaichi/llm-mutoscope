import { useEffect, useState } from "react";
import { Card, Rich } from "./components/ui";
import { LINKEDIN, PROFILE, REPO } from "./links";

const FRAMES = 60;
const WORDS = ["A", "cute", "teddy bear", "is"];
const X = [46, 136, 226, 316];
const NEXT: [string, number][] = [["reading", 0.62], ["sleeping", 0.25], ["blue", 0.13]]; // illustrative
const CAPTION = ["a sentence arrives", "it is cut into tokens", "the last token looks back", "every next word gets a probability", "one word is picked"];

/** 0 before `from`, 1 after `to`, linear in between. */
const ease = (f: number, from: number, to: number) => Math.max(0, Math.min(1, (f - from) / (to - from)));

function Reel({ f }: { f: number }) {
  const cut = ease(f, 6, 16), look = ease(f, 16, 30), bars = ease(f, 30, 46), pick = ease(f, 46, 59);
  return (
    <svg viewBox="0 0 460 270" width="100%" role="img" aria-label="A language model predicting the next word, frame by frame" style={{ direction: "ltr" }}>
      {WORDS.map((w, i) => (
        <g key={w} transform={`translate(${X[i] + (i - 1.5) * (cut - 1) * 14},110)`}>
          <rect x={-42} y={-17} width={84} height={34} rx={8} fill="var(--accent)" fillOpacity={0.18 * cut} stroke="var(--accent)" strokeWidth={1.5} opacity={cut} />
          <text y={5} textAnchor="middle" fontSize="14" fill="var(--ink)">{w}</text>
        </g>
      ))}
      {[0, 1, 2].map((i) => (
        <path key={i} d={`M${X[3]},92 Q${(X[i] + X[3]) / 2},${-10 + i * 25} ${X[i]},92`} pathLength={1} strokeDasharray="1" strokeDashoffset={1 - look}
          fill="none" stroke="var(--accent2)" strokeWidth={[1.5, 3, 6][i]} opacity={look ? 0.8 : 0} strokeLinecap="round" />
      ))}
      {NEXT.map(([w, p], i) => (
        <g key={w} transform={`translate(0,${160 + i * 34})`} opacity={bars * (i ? 1 - 0.75 * pick : 1)}>
          <text x={100} y={14} textAnchor="end" fontSize="16" fill="var(--ink)">{w}</text>
          <rect x={110} width={240 * p * bars} height={20} rx={4} fill={i ? "var(--accent)" : "var(--accent3)"} />
          <text x={118 + 240 * p * bars} y={14} fontSize="14" fill="var(--muted)">{Math.round(p * bars * 100)}%</text>
        </g>
      ))}
      <g opacity={pick} transform={`translate(${386 + pick * 26},${170 - pick * 60})`}>
        <rect x={-42} y={-17} width={84} height={34} rx={8} fill="var(--panel)" />
        <rect x={-42} y={-17} width={84} height={34} rx={8} fill="var(--accent3)" fillOpacity={0.25} stroke="var(--accent3)" strokeWidth={1.5} />
        <text y={5} textAnchor="middle" fontSize="15" fill="var(--ink)">reading</text>
      </g>
    </svg>
  );
}

function Mutoscope() {
  const [f, setF] = useState(0);
  const [play, setPlay] = useState(() => !matchMedia("(prefers-reduced-motion: reduce)").matches);
  useEffect(() => {
    if (!play) return;
    const id = setInterval(() => setF((x) => (x + 1) % (FRAMES + 20)), 90); // the extra ticks hold the last picture
    return () => clearInterval(id);
  }, [play]);
  const frame = Math.min(f, FRAMES - 1);
  const step = frame < 6 ? 0 : frame < 16 ? 1 : frame < 30 ? 2 : frame < 46 ? 3 : 4;
  const turn = (frame / FRAMES) * Math.PI * 4;
  return (
    <Card>
      <Reel f={frame} />
      <div className="reel-caption">{CAPTION[step]}</div>
      <div className="crank">
        <button className="crank-wheel" aria-label={play ? "pause" : "play"} title={play ? "pause" : "play"} onClick={() => setPlay(!play)}>
          <span style={{ transform: `rotate(${turn}rad)` }}><i /></span>
          <b>{play ? "❚❚" : "▶"}</b>
        </button>
        <label className="grow">
          <span className="small muted">turn the crank · frame {frame + 1} of {FRAMES}</span>
          <input type="range" min={0} max={FRAMES - 1} value={frame} onChange={(e) => { setPlay(false); setF(+e.target.value); }} />
        </label>
      </div>
      <p className="small muted" style={{ marginBottom: 0 }}>Probabilities and line widths are illustrative.</p>
    </Card>
  );
}

function PictureFirst() {
  const [pic, setPic] = useState(true);
  return (
    <div className="tile">
      <h3>Picture first</h3>
      <div className="tile-demo">
        {pic ? (
          <div className="mini-bars">{[0.2, 0.9, 0.45, 0.65].map((h, i) => <span key={i} style={{ height: `${h * 100}%` }} />)}</div>
        ) : (
          <p className="small muted">The second value is the largest, followed by the fourth, then the third, while the first is the smallest.</p>
        )}
      </div>
      <button className="pill" onClick={() => setPic(!pic)}>{pic ? "say it in words" : "show it instead"}</button>
    </div>
  );
}

function RealNumbers() {
  const [t, setT] = useState(1);
  const e = [2, 1, 0.2].map((z) => Math.exp(z / t));
  const sum = e.reduce((a, b) => a + b, 0);
  return (
    <div className="tile">
      <h3>Real numbers</h3>
      <div className="tile-demo">
        <div className="mini-bars">{e.map((v, i) => <span key={i} style={{ height: `${(v / sum) * 100}%` }}><em>{(v / sum).toFixed(2)}</em></span>)}</div>
      </div>
      <label className="small muted">temperature {t.toFixed(1)}<input type="range" min={0.2} max={3} step={0.1} value={t} onChange={(ev) => setT(+ev.target.value)} /></label>
    </div>
  );
}

const STAIRS = ["token", "vector", "attention", "model"];
function OneStep() {
  const [n, setN] = useState(1);
  return (
    <div className="tile">
      <h3>One step at a time</h3>
      <div className="tile-demo stairs">
        {STAIRS.map((s, i) => <span key={s} className={i < n ? "on" : ""} style={{ height: 30 + i * 22 }}>{i < n ? s : "?"}</span>)}
      </div>
      <button className="pill" onClick={() => setN((n % STAIRS.length) + 1)}>{n < STAIRS.length ? "next step" : "start over"}</button>
    </div>
  );
}

function Correct() {
  const [fixed, setFixed] = useState(false);
  return (
    <div className="tile">
      <h3>Correct before clever</h3>
      <div className="tile-demo sum">
        <Rich text={fixed ? "$0.7+0.2+0.1=1$" : "$0.7+0.2+0.2=1$"} />
        <span className="small" style={{ color: fixed ? "var(--accent3)" : "var(--accent2)" }}>{fixed ? "✓ probabilities add to one" : "✗ something is off"}</span>
      </div>
      <button className="pill" onClick={() => setFixed(!fixed)}>{fixed ? "break it" : "fix it"}</button>
    </div>
  );
}

export function About() {
  return (
    <article className="about">
      <h1>Don't just read it. Watch it move.</h1>
      <p className="lead">A <b>mutoscope</b> is an old arcade machine: you turn a crank and a stack of still pictures comes alive. This site does that with language models.</p>
      <Mutoscope />

      <h2>Why it exists</h2>
      <p>I learn best by picturing things. I watched Stanford's <a href="https://cme295.stanford.edu/" target="_blank" rel="noreferrer">CME 295</a>, liked it, and wanted to see what more there was to understand. So I made my own learning visual, one lesson at a time. Maybe it helps you too.</p>

      <h2>Four rules, try each one</h2>
      <div className="tiles">
        <PictureFirst />
        <RealNumbers />
        <OneStep />
        <Correct />
      </div>

      <Card>
        <h3 style={{ textAlign: "center" }}>Lost somewhere, or spotted a mistake?</h3>
        <div className="row" style={{ justifyContent: "center" }}>
          <a className="btn primary" href={REPO + "/issues"} target="_blank" rel="noreferrer">Open an issue</a>
          <a className="btn" href={LINKEDIN} target="_blank" rel="noreferrer">LinkedIn</a>
          <a className="btn" href={PROFILE} target="_blank" rel="noreferrer">GitHub</a>
        </div>
        <p className="small muted" style={{ textAlign: "center", marginBottom: 0 }}>An unofficial study project: written from scratch, following the public CME 295 syllabus, built with the help of Claude Code.</p>
      </Card>
    </article>
  );
}
