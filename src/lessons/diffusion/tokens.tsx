import { Chip } from "../rl/parts";

/** A row of tokens; "_" is shown as a mask. */
export const Tokens = ({ t, label, hot }: { t: string[]; label?: string; hot?: number[] }) => (
  <div style={{ margin: "8px 0" }}>
    {label && <div className="small muted">{label}</div>}
    <div dir="ltr" style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
      {t.map((x, i) => <Chip key={i} tone={hot?.includes(i) ? "c" : x === "_" ? "b" : undefined}>{x === "_" ? "[MASK]" : x}</Chip>)}
    </div>
  </div>
);
