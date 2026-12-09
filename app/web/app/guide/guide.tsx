"use client";

import Link from "next/link";
import { useCallback, useEffect, useLayoutEffect, useRef, useState, type FormEvent, type KeyboardEvent, type ReactNode } from "react";
import { htmlLanguage, locales, member, type Action, type GuideResponse, type Locale } from "../../lib/api";
import { generalAnswersEnabled } from "../../lib/flags";
import { switchNames } from "../../lib/landing-copy";
import { dictionaries, languageNames, type Dictionary } from "../../lib/locale";
import type { SignInMethod, User } from "../../lib/session";
import { ChevronIcon, ExternalIcon, PlusIcon } from "../landing/icons";
import { AnswerCard, SupersededCard } from "./answer";
import { FactList } from "./facts";
import { AccountMenu, SettingsDialog, type Account } from "./settings";
import { SignInPanel } from "./sign-in";
import { Thread } from "./thread";
import { useGuide, type Echo, type ThreadEntry } from "./use-guide";

interface GuideProps {
  /** The signed-in person, shown at the foot of the sidebar with a menu for settings and sign-out. */
  account?: Account | null;
  onSignOut?: () => void;
  /** Set when sign-in is required and the person is signed out; "blocked" means Google succeeded but no session reached the API. */
  signIn?: "ready" | "failed" | "blocked";
  /** The ways in this deployment offers, shown on the sign-in page. */
  methods?: SignInMethod[];
  onSignedIn?: (user: User) => void;
}

// Only the interface language is remembered; it is a preference, not anything the person wrote.
const localeKey = "huquqim.interface-locale";

function Brand() {
  return (
    <Link className="brand" href="/" aria-label="Huquqim AI by Cognivo Inc.">
      <span className="brand-mark" aria-hidden="true" />
      <span className="brand-name">Huquqim <span>AI</span></span>
      <span className="brand-by"> by Cognivo Inc.</span>
    </Link>
  );
}

function LocaleSwitch({ locale, label, onChange }: { locale: Locale; label: string; onChange: (locale: Locale) => void }) {
  return (
    <div className="locale-switch" role="group" aria-label={label}>
      {locales.map((item) => (
        <button key={item} type="button" lang={htmlLanguage[item]} aria-pressed={item === locale}
          aria-label={languageNames[item]} onClick={() => onChange(item)}>{switchNames[item]}</button>
      ))}
    </div>
  );
}

function citedArticles(response: GuideResponse | null) {
  return (response?.claims ?? []).flatMap((claim) => claim.citations)
    .filter((item, index, all) => all.findIndex((other) => other.span_id === item.span_id) === index);
}

// Every article the current answer cites, once each, so the evidence stays in view beside the conversation.
function Sources({ response, dictionary }: { response: GuideResponse | null; dictionary: Dictionary }) {
  const citations = citedArticles(response);
  if (!citations.length) return null;
  return (
    <section className="inspector-section" aria-labelledby="sources-title">
      <h2 id="sources-title">{dictionary.copy.sources}</h2>
      <ul className="source-list">
        {citations.map((citation) => (
          <li key={citation.span_id}>
            <a href={citation.source_url} target="_blank" rel="noopener noreferrer" lang={htmlLanguage[citation.source_language]}>
              <span>{citation.act_title}</span>
              <strong>{citation.article_locator}<ExternalIcon width="16" height="16" /></strong>
            </a>
          </li>
        ))}
      </ul>
    </section>
  );
}

// Wording for the in-memory list of earlier cases in this tab.
const pastCopy: Record<Locale, { title: string; back: string; readOnly: string }> = {
  uz_latn: { title: "Oldingi holatlar", back: "Joriy holatga qaytish", readOnly: "Oldingi holat (faqat oʻqish uchun)" },
  uz_cyrl: { title: "Олдинги ҳолатлар", back: "Жорий ҳолатга қайтиш", readOnly: "Олдинги ҳолат (фақат ўқиш учун)" },
  ru: { title: "Предыдущие обращения", back: "Вернуться к текущему", readOnly: "Предыдущее обращение (только просмотр)" },
};

function firstMessage(thread: ThreadEntry[]) {
  for (const entry of thread) if (entry.kind === "message") return entry.text;
  return null;
}

export default function Guide({ account = null, onSignOut, signIn, methods = [], onSignedIn }: GuideProps = {}) {
  const [locale, setLocale] = useState<Locale>("uz_latn");
  const dictionary = dictionaries[locale];
  const { copy } = dictionary;
  const { text, setText, cards, thread, failure, busy, send, retry, remainingSeconds, pending, past } = useGuide(locale);
  const [viewing, setViewing] = useState<number | null>(null);
  const shown = past.find((item) => item.id === viewing) ?? null;
  const pastFocus = useRef<HTMLHeadingElement>(null);
  const pastText = pastCopy[locale];
  const [factsOpen, setFactsOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const profileRef = useRef<HTMLButtonElement>(null);
  const focusRef = useRef<HTMLHeadingElement>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const decisionID = cards.current?.response.decision_id ?? cards.newCasePrompt?.decisionID;
  const sessionReset = failure?.kind === "sessionReset";
  // With general answers on, any question can be typed; otherwise only wages and purchases are covered.
  const general = generalAnswersEnabled();

  useEffect(() => {
    const saved = window.localStorage.getItem(localeKey);
    if (member(saved, locales)) setLocale(saved);
    else if (navigator.language.toLowerCase().startsWith("ru")) setLocale("ru");
  }, []);
  useEffect(() => { document.documentElement.lang = htmlLanguage[locale]; }, [locale]);
  const chooseLocale = (next: Locale) => {
    setLocale(next);
    window.localStorage.setItem(localeKey, next);
  };
  const closeSettings = useCallback(() => {
    setSettingsOpen(false);
    profileRef.current?.focus();
  }, []);
  // Move focus in the same commit that replaces the heading, so it never falls back to the page body.
  useLayoutEffect(() => {
    if (decisionID !== undefined || sessionReset) focusRef.current?.focus();
  }, [decisionID, sessionReset]);
  // While a reply is on its way, keep the newest turn in view.
  useEffect(() => {
    const scroller = scrollRef.current;
    if (busy && scroller) scroller.scrollTo?.({ top: scroller.scrollHeight, behavior: "smooth" });
  }, [busy]);

  const trimmed = text.trim();
  const tooLong = Array.from(trimmed).length > 4000;
  const blocked = remainingSeconds > 0;
  const response = cards.current?.response ?? null;
  const facts = response?.facts ?? [];
  const confirmed = facts.filter((fact) => fact.status === "confirmed" || fact.status === "corrected").length;
  const caseTitle = firstMessage(thread);
  // General answers have no facts to confirm, so the side panel holds only the cited articles.
  const showFacts = !general || facts.length > 0;
  const panelTitle = showFacts ? copy.reviewFacts : copy.sources;
  const panelCount = showFacts ? facts.length : citedArticles(response).length;
  const answerWith = (action: Action) => send([action], null, echoFor(action));

  // Each button press also appears in the thread as the person's own turn.
  function echoFor(action: Action): Echo | undefined {
    if (action.type === "choose_journey") return { type: "journey", journey: action.journey };
    if (action.type === "answer_pending") {
      return response?.state === "clarify" ? { type: "answer", field: response.question.field, value: action.value } : undefined;
    }
    if (action.type === "confirm_fact" || action.type === "correct_fact") {
      const fact = facts.find((item) => item.fact_ref === action.fact_ref);
      if (!fact) return undefined;
      return action.type === "confirm_fact"
        ? { type: "confirm", field: fact.field, value: fact.value }
        : { type: "correct", field: fact.field, value: action.value };
    }
    return undefined;
  }

  function sendMessage(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (trimmed && !blocked && !tooLong && !busy) send([], trimmed);
  }

  // With a hardware keyboard Enter sends and Shift+Enter starts a new line. Touch keyboards keep Return for new
  // lines and send with the button; keyboards still composing a character are left alone.
  function sendOnEnter(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key !== "Enter" || event.shiftKey || event.nativeEvent.isComposing) return;
    if (window.matchMedia?.("(pointer: coarse)").matches) return;
    event.preventDefault();
    event.currentTarget.form?.requestSubmit();
  }

  if (signIn) {
    return (
      <div className="gd auth-page">
        <header className="auth-header">
          <Brand />
          <LocaleSwitch locale={locale} label={copy.language} onChange={chooseLocale} />
        </header>
        <main className="auth-main">
          <SignInPanel locale={locale} dictionary={dictionary} methods={methods}
            notice={signIn === "ready" ? null : signIn} onSignedIn={(user) => onSignedIn?.(user)} />
        </main>
      </div>
    );
  }

  const status = response && (
    <span className="status-pill" data-state={response.state}>{dictionary.states[response.state]}</span>
  );

  // Before the first message, and after a new case, the person starts by describing the problem in words.
  let live: ReactNode = null;
  if (cards.current) {
    // Each reply speaks the language it was asked in.
    live = <AnswerCard view={cards.current} dictionary={dictionaries[cards.current.locale]} blocked={blocked} send={answerWith} focusRef={focusRef} />;
  } else if ((!failure || sessionReset) && !pending) {
    // The tips make way as soon as the first message is on its way.
    live = (
      <section className="empty-state" aria-labelledby="empty-title">
        <span className="empty-mark" aria-hidden="true" />
        <h2 id="empty-title" tabIndex={-1} ref={sessionReset || cards.newCasePrompt ? focusRef : undefined}>{copy.emptyTitle}</h2>
        {!general && <p>{copy.intro}</p>}
        <ul className="empty-tips">{copy.emptyTips.map((tip) => <li key={tip}>{tip}</li>)}</ul>
      </section>
    );
  }

  return (
    <div className="gd">
      <div className="app" inert={settingsOpen}>
        <header className="rail">
          <Brand />
          <button type="button" className="new-case" disabled={blocked || !cards.current}
            aria-label={copy.newCase} onClick={() => { setViewing(null); answerWith({ type: "start_new_case" }); }}>
            <PlusIcon width="20" height="20" /><span className="new-case-label">{copy.newCase}</span>
          </button>
          <nav className="rail-case" aria-label={copy.currentCase}>
            <p className="rail-label">{copy.currentCase}</p>
            {caseTitle ? (
              <div className="rail-case-item" aria-current={shown ? undefined : "page"}
                onClick={() => setViewing(null)} style={{ cursor: shown ? "pointer" : undefined }}>
                <p>{caseTitle}</p>
                {status}
              </div>
            ) : <p className="rail-empty">{copy.noCase}</p>}
          </nav>
          {past.length > 0 && (
            <nav className="rail-case" aria-label={pastText.title}>
              <p className="rail-label">{pastText.title}</p>
              {past.map((item) => (
                <button key={item.id} type="button" className="rail-case-item"
                  aria-current={item.id === viewing ? "page" : undefined}
                  style={{ border: 0, textAlign: "left", cursor: "pointer", width: "100%", font: "inherit",
                    background: item.id === viewing ? undefined : "transparent" }}
                  onClick={() => setViewing(item.id)}>
                  <p>{firstMessage(item.thread) ?? copy.heading}</p>
                  {item.last && <span className="status-pill" data-state={item.last.response.state}>
                    {dictionary.states[item.last.response.state]}</span>}
                </button>
              ))}
            </nav>
          )}
          <div className="rail-foot">
            <AccountMenu account={account} dictionary={dictionary} buttonRef={profileRef}
              onSettings={() => setSettingsOpen(true)} onSignOut={onSignOut} />
          </div>
        </header>

        <main className="console">
          <div className="case-bar">
            <h1>{shown ? firstMessage(shown.thread) ?? copy.heading : caseTitle ?? pending ?? copy.heading}</h1>
            {shown ? <span className="status-pill">{pastText.readOnly}</span> : status}
          </div>
          {shown ? (
            <div className="console-scroll">
              <div className="console-thread">
                <Thread entries={shown.thread} live={shown.last} dictionary={dictionary} />
                {shown.last && <AnswerCard view={shown.last} dictionary={dictionaries[shown.last.locale]} blocked
                  send={() => undefined} focusRef={pastFocus} />}
              </div>
            </div>
          ) : (
          <div className="console-scroll" ref={scrollRef}>
            <div className="console-thread" aria-live="polite" aria-busy={busy} aria-atomic="false">
              <Thread entries={thread} live={cards.current} dictionary={dictionary} />
              {cards.superseded && <SupersededCard key={cards.superseded.response.decision_id} view={cards.superseded}
                dictionary={dictionaries[cards.superseded.locale]} />}
              {live}
              {failure && (
                <div className="notice" role="alert">
                  <p>{copy[failure.kind]}</p>
                  {failure.kind === "rateLimited" && blocked && (
                    <p>{copy.retryIn.replace("{seconds}", String(remainingSeconds))}</p>
                  )}
                  {(failure.kind === "unavailable" || failure.kind === "rateLimited") && (
                    <button type="button" className="button secondary" disabled={blocked} onClick={retry}>{copy.retry}</button>
                  )}
                  {/* A full reload goes back through the sign-in gate. */}
                  {failure.kind === "signInRequired" && <a className="button" href="/guide">{copy.signIn}</a>}
                </div>
              )}
              {/* The message on its way sits after the latest reply, where it was written. */}
              {pending && (
                <ol className="thread">
                  <li className="turn" data-from="person">
                    <span className="visually-hidden">{copy.you}: </span>
                    <p className="bubble">{pending}</p>
                  </li>
                </ol>
              )}
              {busy && <p className="typing" role="status">{copy.sending}</p>}
            </div>
          </div>
          )}
          {shown ? (
            <div className="composer">
              <button type="button" className="button primary" onClick={() => setViewing(null)}>{pastText.back}</button>
            </div>
          ) : (
          <form className="composer" method="post" onSubmit={sendMessage}>
            <div className="composer-box">
              <label className="visually-hidden" htmlFor="case-message">{copy.message}</label>
              <textarea id="case-message" value={text} placeholder={general ? copy.placeholderGeneral : copy.placeholder} rows={2} autoComplete="off"
                onChange={(e) => setText(e.target.value)} onKeyDown={sendOnEnter}
                aria-invalid={tooLong} aria-describedby={tooLong ? "case-error" : "case-hint"} />
              {tooLong && <p className="input-error" id="case-error">{copy.invalid}</p>}
              <div className="composer-actions">
                <p className="composer-hint" id="case-hint">{copy.enterHint}</p>
                <button className="button primary" type="submit" disabled={!trimmed || blocked || tooLong || busy}>{copy.send}</button>
              </div>
            </div>
          </form>
          )}
        </main>

        <aside className="case-panel" aria-label={panelTitle} data-open={factsOpen} data-empty={panelCount === 0}>
          <button type="button" className="case-toggle" aria-expanded={factsOpen} onClick={() => setFactsOpen((open) => !open)}>
            <span>{panelTitle}</span>
            <span className="case-count">{panelCount}</span>
            <ChevronIcon width="20" height="20" />
          </button>
          <div className="case-body">
            {!showFacts ? null : facts.length ? (
              <FactList facts={facts} dictionary={dictionary} blocked={blocked} send={answerWith}
                summary={copy.confirmedCount.replace("{confirmed}", String(confirmed)).replace("{total}", String(facts.length))} />
            ) : (
              <div className="case-empty">
                <h2>{copy.reviewFacts}</h2>
                <p>{copy.factsEmpty}</p>
              </div>
            )}
            <Sources response={response} dictionary={dictionary} />
            {!showFacts && panelCount === 0 && (
              <div className="case-empty">
                <h2>{copy.sources}</h2>
                <p>{copy.sourcesEmpty}</p>
              </div>
            )}
          </div>
        </aside>
      </div>
      {settingsOpen && <SettingsDialog account={account} dictionary={dictionary} locale={locale} onLocale={chooseLocale}
        onSignOut={onSignOut} onClose={closeSettings} />}
    </div>
  );
}
