import { useEffect, useState } from "react";

/** Tiny hash router: "#/transformers/3" -> ["transformers", "3"] */
export function useRoute(): string[] {
  const parse = () => location.hash.replace(/^#\/?/, "").split("/").filter(Boolean);
  const [r, setR] = useState(parse);
  useEffect(() => {
    const f = () => setR(parse());
    addEventListener("hashchange", f);
    return () => removeEventListener("hashchange", f);
  }, []);
  return r;
}
export const go = (path: string) => {
  location.hash = "#/" + path;
  scrollTo({ top: 0 });
};
