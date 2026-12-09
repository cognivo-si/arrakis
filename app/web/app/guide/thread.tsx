import { generalFields, htmlLanguage, member } from "../../lib/api";
import { dictionaries, valueLabel, type Dictionary } from "../../lib/locale";
import type { AnswerView, Echo, ThreadEntry } from "./use-guide";

function echoText(echo: Echo, dictionary: Dictionary): string {
  const { copy, fields, journeys } = dictionary;
  switch (echo.type) {
    case "journey":
      return journeys[echo.journey];
    case "answer":
      if (echo.value === "unknown") return copy.unknown;
      if (echo.field === "journey" || member(echo.field, generalFields)) return String(echo.value);
      return valueLabel(dictionary, echo.field, echo.value);
    case "confirm":
      return `${copy.confirm}: ${fields[echo.field]} · ${valueLabel(dictionary, echo.field, echo.value)}`;
    case "correct":
      return `${fields[echo.field]}: ${valueLabel(dictionary, echo.field, echo.value)}`;
  }
}

// An earlier reply shrinks to its question or outcome; only the latest reply keeps its controls.
function PastReply({ view }: { view: AnswerView }) {
  const { response } = view;
  const dictionary = dictionaries[view.locale];
  const title = response.state === "clarify" ? dictionary.questions[response.question.field] : dictionary.states[response.state];
  const body = response.state === "clarify" ? response.question.prompt : response.next_action?.text;
  return (
    <div className="bubble">
      <p className="bubble-title">{title}</p>
      {body && <p lang={htmlLanguage[view.locale]}>{body}</p>}
    </div>
  );
}

export function Thread({ entries, live, dictionary }: {
  entries: ThreadEntry[];
  /** The reply rendered in full below the thread. */
  live: AnswerView | null;
  dictionary: Dictionary;
}) {
  // A question that is still open comes back with every turn; the thread shows it where it was first asked.
  let asked: string | null = null;
  const past = entries.filter((entry) => {
    if (entry.kind !== "reply") return true;
    const { response } = entry.view;
    const key = response.state === "clarify" ? `${response.question.field}:${response.question.scope_id ?? ""}` : null;
    const repeat = key !== null && key === asked;
    asked = key;
    return entry.view !== live && !repeat;
  });
  if (!past.length) return null;
  return (
    <ol className="thread">
      {past.map((entry) => entry.kind === "reply" ? (
        <li key={entry.id} className="turn" data-from="guide">
          <span className="visually-hidden">Huquqim AI: </span>
          <PastReply view={entry.view} />
        </li>
      ) : (
        <li key={entry.id} className="turn" data-from="person">
          <span className="visually-hidden">{dictionary.copy.you}: </span>
          <p className="bubble">{entry.kind === "message" ? entry.text : echoText(entry.echo, dictionary)}</p>
        </li>
      ))}
    </ol>
  );
}
