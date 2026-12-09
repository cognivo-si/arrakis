import { useId, useState, type FormEvent, type Ref } from "react";
import { enumFields, generalFields, journeyOptions, member, months, numericFields, validFieldValue, type Action, type Fact, type FactField, type KnownValue, type Question } from "../../lib/api";
import { valueLabel, type Dictionary } from "../../lib/locale";
import { CheckIcon } from "../landing/icons";

type Send = (action: Action) => void;

interface Controls {
  dictionary: Dictionary;
  blocked: boolean;
}

const isNumeric = (field: FactField): field is keyof typeof numericFields => Object.hasOwn(numericFields, field);
const isEnum = (field: Question["field"]): field is keyof typeof enumFields => Object.hasOwn(enumFields, field);

function FieldEditor({ field, initial, dictionary, blocked, onSave, onCancel }: Controls & {
  field: FactField;
  initial?: KnownValue;
  onSave: (value: KnownValue) => void;
  onCancel?: () => void;
}) {
  const { copy } = dictionary;
  const [raw, setRaw] = useState(initial === undefined ? "" : String(initial));
  const id = useId();
  const numeric = isNumeric(field);
  const select = isEnum(field) ? enumFields[field] : field === "payment_month" ? months : null;
  const value = numeric && raw !== "" ? Number(raw) : raw;
  const valid = validFieldValue(field, value);
  function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (valid && !blocked) onSave(value);
  }
  return (
    <form className="field-editor" method="post" onSubmit={submit}>
      <label htmlFor={id}>{dictionary.fields[field]}</label>
      {select ? (
        <select id={id} value={raw} onChange={(e) => setRaw(e.target.value)} required>
          <option value="" disabled>—</option>
          {select.map((option) => <option key={option} value={option}>{valueLabel(dictionary, field, option)}</option>)}
        </select>
      ) : numeric ? (
        <input id={id} type="number" inputMode="numeric" min={numericFields[field].min}
          max={numericFields[field].max} step={1} required value={raw} onChange={(e) => setRaw(e.target.value)} />
      ) : null}
      <div className="button-row">
        <button type="submit" className="button compact" disabled={blocked || !valid}>{copy.save}</button>
        {onCancel && <button type="button" className="button quiet compact" onClick={onCancel}>{copy.cancel}</button>}
      </div>
    </form>
  );
}

function ProposalControls({ fact, dictionary, blocked, send, question }: Controls & {
  fact: Fact;
  send: Send;
  question?: boolean;
}) {
  const [editing, setEditing] = useState(false);
  const { copy } = dictionary;
  const label = dictionary.fields[fact.field];
  const value = valueLabel(dictionary, fact.field, fact.value);
  return (
    <>
      <div className="button-row proposal-actions">
        <button type="button" className="button compact" disabled={blocked || fact.value === "unknown"}
          aria-label={question ? copy.confirm : `${copy.confirm} · ${label} · ${value}`}
          onClick={() => send({ type: "confirm_fact", fact_ref: fact.fact_ref })}>{copy.confirm}</button>
        <button type="button" className="button quiet compact" disabled={blocked}
          aria-expanded={editing} aria-label={question ? copy.change : `${copy.change} · ${label} · ${value}`}
          onClick={() => setEditing((previous) => !previous)}>{copy.change}</button>
      </div>
      {editing && <FieldEditor field={fact.field} initial={fact.value === "unknown" ? undefined : fact.value}
        dictionary={dictionary} blocked={blocked} onCancel={() => setEditing(false)}
        onSave={(value) => send({ type: "correct_fact", fact_ref: fact.fact_ref, value })} />}
    </>
  );
}

export function FactList({ facts, dictionary, blocked, send, summary }: Controls & { facts: Fact[]; send: Send; summary?: string }) {
  if (!facts.length) return null;
  return (
    <section className="facts-section">
      <h2>{dictionary.copy.reviewFacts}</h2>
      {summary && <p className="case-progress">{summary}</p>}
      <ul className="fact-list">
        {facts.map((fact) => (
          <li className="fact-chip" key={fact.fact_ref} data-status={fact.status}>
            <div>
              <span className="fact-label">{dictionary.fields[fact.field]}</span>
              <strong>{valueLabel(dictionary, fact.field, fact.value)}</strong>
              <span className="fact-status" data-status={fact.status}>
                {(fact.status === "confirmed" || fact.status === "corrected") && <CheckIcon width="16" height="16" />}{dictionary.statuses[fact.status]}
              </span>
            </div>
            {fact.status === "proposed" && <ProposalControls fact={fact} dictionary={dictionary} blocked={blocked} send={send} />}
          </li>
        ))}
      </ul>
    </section>
  );
}

export function QuestionPanel({ question, facts, dictionary, blocked, send, focusRef, standalone = false }: Controls & {
  question: Question;
  facts: Fact[];
  send: Send;
  focusRef: Ref<HTMLHeadingElement>;
  standalone?: boolean;
}) {
  const { field, question_id, proposed_value, scope_id } = question;
  const id = useId();
  if (member(field, generalFields)) {
    return <GeneralQuestion question={question} dictionary={dictionary} blocked={blocked} send={send} focusRef={focusRef}
      standalone={standalone} />;
  }
  const proposed = proposed_value === null ? undefined : facts.find((fact) =>
    fact.field === field && fact.scope_id === scope_id && fact.status === "proposed" && fact.value === proposed_value);
  const answer = (value: KnownValue | "unknown") => send({ type: "answer_pending", question_id, value });
  const options = isEnum(field) ? enumFields[field] : field === "payment_month" ? months : null;
  const Heading = standalone ? "h2" : "h3";
  return (
    <section aria-labelledby={id} className={standalone ? "start-card" : "question"}>
      <Heading id={id} tabIndex={-1} ref={focusRef}>{dictionary.questions[field]}</Heading>
      {field !== "journey" && proposed_value !== null && (
        <div className="question-proposal">
          <span className="fact-status" data-status="proposed">{dictionary.statuses.proposed}</span>
          <strong>{valueLabel(dictionary, field, proposed_value)}</strong>
          {proposed && <ProposalControls key={proposed.fact_ref} question fact={proposed}
            dictionary={dictionary} blocked={blocked} send={send} />}
        </div>
      )}
      {field === "journey" ? (
        <div className="button-row">
          {(question.options ?? []).filter((item) => member(item, journeyOptions)).map((journey) => (
            <button key={journey} type="button" className="button secondary" disabled={blocked}
              onClick={() => send({ type: "choose_journey", journey })}>{dictionary.journeys[journey]}</button>
          ))}
        </div>
      ) : options ? (
        <div className={field === "payment_month" ? "month-grid" : "button-row"}>
          {options.map((value) => <button key={value} type="button" className="button secondary" disabled={blocked}
            onClick={() => answer(value)}>{valueLabel(dictionary, field, value)}</button>)}
        </div>
      ) : !proposed && (
        <FieldEditor field={field} dictionary={dictionary} blocked={blocked} onSave={answer} />
      )}
      <button type="button" className="button quiet unknown-button" disabled={blocked} onClick={() => answer("unknown")}>
        {dictionary.copy.unknown}
      </button>
    </section>
  );
}

// General questions are answered in the composer, in the person's own words.
function GeneralQuestion({ question, dictionary, blocked, send, focusRef, standalone }: Controls & {
  question: Question;
  send: Send;
  focusRef: Ref<HTMLHeadingElement>;
  standalone: boolean;
}) {
  const id = useId();
  const Heading = standalone ? "h2" : "h3";
  return (
    <section aria-labelledby={id} className={standalone ? "start-card" : "question"} data-field={question.field}>
      <Heading id={id} tabIndex={-1} ref={focusRef}>{dictionary.questions[question.field]}</Heading>
      {question.prompt !== null && <p className="question-prompt">{question.prompt}</p>}
      <p className="question-hint">{dictionary.copy.answerInComposer}</p>
      {question.allow_unknown && (
        <button type="button" className="button quiet unknown-button" disabled={blocked}
          onClick={() => send({ type: "answer_pending", question_id: question.question_id, value: "unknown" })}>
          {dictionary.copy.unknown}
        </button>
      )}
    </section>
  );
}
