import { useState } from "react";
import { Card, TexRow } from "../../components/ui";
import { elo } from "../../lib/eval";
import { P, Pill, Small } from "../llms/kit";
import { Bar, Table } from "../rl/parts";

function Elo() {
  const [s, setS] = useState({ a: 1000, b: 600, say: "Model A starts far ahead." });
  const play = (score: number) => {
    const r = elo(s.a, s.b, score);
    const what = score === 1 ? "A wins" : score === 0 ? "B wins" : "A tie";
    setS({ a: r.a, b: r.b, say: `${what}. A was expected to score ${r.expected.toFixed(2)} and scored ${score}, so its rating moves by ${r.change >= 0 ? "+" : ""}${r.change.toFixed(1)}.` });
  };
  return (
    <Card title={{ en: "Try it: play matches between two models" }}>
      <Bar label="model A" w={70} frac={s.a / 1400} text={s.a.toFixed(0)} />
      <Bar label="model B" w={70} frac={s.b / 1400} text={s.b.toFixed(0)} tone="var(--accent2)" />
      <div className="row" style={{ margin: "10px 0" }}>
        <Pill on={false} onClick={() => play(1)}>A wins</Pill>
        <Pill on={false} onClick={() => play(0.5)}>tie</Pill>
        <Pill on={false} onClick={() => play(0)}>B wins</Pill>
        <Pill on={false} onClick={() => setS({ a: 1000, b: 600, say: "Model A starts far ahead." })}>reset</Pill>
      </div>
      <P t={s.say} />
      <Small t="An expected win changes little. A surprise changes a lot. Here the step size is $K=32$." />
    </Card>
  );
}

export function Practice08() {
  return (
    <>
      <Card title={{ en: "Asking people what feels better" }}>
        <P t="Tests miss the “real-life feel”, so people are asked about actual outputs. There are three ways to ask:" />
        <Table head={["question", "score", "weakness"]} rows={[
          ["rate from 1 to 5", "average rating", "noisy, an absolute scale is hard"],
          ["good or bad?", "share of good", "easier, still an absolute judgement"],
          ["which of two is better?", "share of wins", "easy, but depends on who the opponent was"],
        ]} />
        <Small t="Beating a model that answers “I don't know what that is” says very little." />
      </Card>
      <Card title={{ en: "Elo: count the strength of the opponent" }}>
        <TexRow>{[
          "E_A=\\frac{1}{1+10^{(R_B-R_A)/400}}",
          "R_A\\leftarrow R_A+K\\,(S_A-E_A)",
        ]}</TexRow>
        <Small t="$R$: rating. $E_A$: the score A is expected to get. $S_A$: the score it got: $1$ win, $\tfrac12$ tie, $0$ loss. Public leaderboards rank models from many such votes." />
      </Card>
      <Elo />
      <Card title={{ en: "The limits of votes" }}>
        <P t="Votes are expensive, slow and subjective, and two models with equal ratings may fail in very different ways." last />
      </Card>
      <Card title={{ en: "Your own evaluation: the data" }}>
        <P t="The goal is to answer: what is my system good and bad at, did it get worse this week, does it do what users want, and what should change?" />
        <Table head={["set", "what is in it", "size"]} rows={[
          ["P0", "what must work", "about 10"],
          ["P1", "the normal supported cases", "about 100"],
          ["P2", "nice to have", "about 1,000"],
        ]} />
        <Small t="Cases come from experts who write them and from real user logs, which show what people really ask. Generated cases are usually weaker." />
      </Card>
      <Card title={{ en: "Metrics, graders, action" }}>
        <P t="Measure single **parts** (did the router pick the right tool?) and whole **trajectories** (did the user get what they wanted?)." />
        <Table head={["grader", "use it for"]} rows={[
          ["program (heuristic)", "anything with an exact rule"],
          ["judge model", "anything that needs a written rubric"],
          ["judge agent", "cases where the grader must investigate"],
        ]} />
        <P t="Then act: change the model or its effort level, improve prompts, skills and tools, or repair the grader and the data. Often several at once." last />
      </Card>
      <Card title={{ en: "Looking ahead" }}>
        <Small t="Some benchmarks, such as those of the ARC Prize, try to measure whether a system can solve problems **unlike any it has seen**." />
      </Card>
    </>
  );
}
