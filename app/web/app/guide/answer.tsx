import type { Ref } from "react";
import { htmlLanguage, type Action, type Channel } from "../../lib/api";
import { generalAnswersEnabled } from "../../lib/flags";
import { valueLabel, type Dictionary } from "../../lib/locale";
import { ExternalIcon, PersonIcon } from "../landing/icons";
import { QuestionPanel } from "./facts";
import type { AnswerView } from "./use-guide";

function referralLink(channel: Channel) {
  if (channel.kind === "phone" && /^\+[1-9]\d{6,14}$/.test(channel.destination)) {
    return <a href={`tel:${channel.destination}`}>{channel.label}</a>;
  }
  if (channel.kind === "website" && channel.destination.startsWith("https://")) {
    return <a href={channel.destination} target="_blank" rel="noopener noreferrer">{channel.label}</a>;
  }
  return <span>{channel.label}</span>;
}

function AnswerContent({ view, dictionary }: { view: AnswerView; dictionary: Dictionary }) {
  const { response } = view;
  const { copy } = dictionary;
  const lang = htmlLanguage[view.locale];
  const assumptions = response.facts.filter((fact) => fact.status === "confirmed" || fact.status === "corrected");
  return (
    <>
      {response.reason_code && <p className="decision-reason">{dictionary.reasons[response.reason_code]}</p>}
      {response.answer_level === "general" && response.claims.length > 0 && (
        <p className="general-notice">{copy.generalNotice}</p>
      )}
      {response.next_action && (
        <section className="next-step">
          <h3>{copy.nextStep}</h3>
          <p lang={lang}>{response.next_action.text}</p>
        </section>
      )}
      {response.claims.map((claim) => (
        <section className="claim" key={claim.claim_id}>
          <div className="explanation">
            <h3>{copy.explanation}</h3>
            <p lang={lang}>{claim.text}</p>
          </div>
          {claim.citations.map((citation) => (
            <details className="citation" key={citation.span_id}>
              <summary>
                <span className="source-label">{copy.source}</span>
                <span lang={htmlLanguage[citation.source_language]}>{citation.act_title} · {citation.article_locator}</span>
              </summary>
              <blockquote lang={htmlLanguage[citation.source_language]} cite={citation.source_url}>{citation.quote}</blockquote>
              <a className="source-link" href={citation.source_url} target="_blank" rel="noopener noreferrer">
                {copy.officialSource}<ExternalIcon width="18" height="18" />
              </a>
            </details>
          ))}
        </section>
      ))}
      {response.state === "professional_help" && response.channels.length > 0 && (
        <section className="referrals">
          <h3>{copy.referrals}</h3>
          <ul>
            {response.channels.map((channel) => <li key={channel.channel_id} lang={lang}>{referralLink(channel)}</li>)}
          </ul>
        </section>
      )}
      {assumptions.length > 0 && response.state !== "clarify" && (
        <section className="assumptions">
          <h3>{copy.assumptions}</h3>
          <dl>
            {assumptions.map((fact) => (
              <div key={fact.fact_ref}>
                <dt>{dictionary.fields[fact.field]}</dt>
                <dd>{valueLabel(dictionary, fact.field, fact.value)}</dd>
              </div>
            ))}
          </dl>
        </section>
      )}
    </>
  );
}

export function AnswerCard({ view, dictionary, blocked, send, focusRef }: {
  view: AnswerView;
  dictionary: Dictionary;
  blocked: boolean;
  send: (action: Action) => void;
  focusRef: Ref<HTMLHeadingElement>;
}) {
  const { response } = view;
  return (
    <article className="answer-card" data-state={response.state} data-level={response.answer_level}>
      {response.draft && <p className="draft-banner">{dictionary.copy.draft}</p>}
      <div className="answer-body">
        <div className="answer-head">
          {response.state === "professional_help" && <span className="state-mark" data-state="escalate"><PersonIcon /></span>}
          <div>
            {generalAnswersEnabled() && <p className="answer-level">{dictionary.levels[response.answer_level]}</p>}
            <h2 tabIndex={-1} ref={response.state === "clarify" ? undefined : focusRef}>{dictionary.states[response.state]}</h2>
          </div>
        </div>
        {response.state === "clarify" && <QuestionPanel key={response.question.question_id} question={response.question}
          facts={response.facts} dictionary={dictionary} blocked={blocked} send={send} focusRef={focusRef} />}
        <AnswerContent view={view} dictionary={dictionary} />
      </div>
    </article>
  );
}

export function SupersededCard({ view, dictionary }: { view: AnswerView; dictionary: Dictionary }) {
  return (
    <details className="superseded-card" key={view.response.decision_id}>
      <summary>{dictionary.copy.superseded} · {dictionary.states[view.response.state]}</summary>
      <div className="answer-body">
        {view.response.draft && <p className="draft-banner">{dictionary.copy.draft}</p>}
        <AnswerContent view={view} dictionary={dictionary} />
      </div>
    </details>
  );
}
