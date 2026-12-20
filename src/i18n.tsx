import { createContext, useContext, type ReactNode } from "react";

export type Lang = "en";
export type L = { en: string };

interface Ctx {
  lang: Lang;
  t: (l: L) => string;
}
const C = createContext<Ctx>({ lang: "en", t: (l) => l.en });

export const read = <T extends string>(k: string, d: T): T => {
  try {
    return (localStorage.getItem(k) as T) || d;
  } catch {
    return d;
  }
};

export function I18nProvider({ children }: { children: ReactNode }) {
  return <C.Provider value={{ lang: "en", t: (l) => l.en }}>{children}</C.Provider>;
}
export const useI18n = () => useContext(C);

export const ui = {
  appName: { en: "LLM Mutoscope" },
  tagline: { en: "Interactive, step by step lessons on Transformers and LLMs, following Stanford CME 295." },
  session: { en: "Session" },
  soon: { en: "soon" },
  next: { en: "Next" },
  prev: { en: "Back" },
  step: { en: "Step" },
  tryIt: { en: "Try it" },
  start: { en: "Start learning" },
  nextLesson: { en: "Next lesson" },
  prevLesson: { en: "Previous lesson" },
  done: { en: "Done" },
  disclaimer: { en: "Unofficial study project. Explanations are written from scratch; the structure follows the public CME 295 syllabus. Toy numbers are marked as illustrative." },
  illustrative: { en: "illustrative numbers" },
  light: { en: "Light" },
  dark: { en: "Dark" },
} satisfies Record<string, L>;
