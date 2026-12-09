"use client";

import { useEffect, useRef, useState } from "react";
import { detectLocale } from "../../lib/detect";
import { sendGuide, type Action, type FactField, type FactValue, type GuideRequest, type GuideResponse, type JourneyOption, type Locale, type Question, type QuestionField, type TurnResult } from "../../lib/api";

export interface AnswerView {
  response: GuideResponse;
  locale: Locale;
}

interface Cards {
  current: AnswerView | null;
  mostRecentGuide: AnswerView | null;
  superseded: AnswerView | null;
  newCasePrompt: { question: Question; decisionID: string } | null;
}

/** What the person did with a button, echoed into the thread as their own turn. */
export type Echo =
  | { type: "journey"; journey: JourneyOption }
  | { type: "answer"; field: QuestionField; value: FactValue }
  | { type: "confirm" | "correct"; field: FactField; value: FactValue };

export type ThreadEntry =
  | { id: number; kind: "message"; text: string }
  | { id: number; kind: "echo"; echo: Echo }
  | { id: number; kind: "reply"; view: AnswerView };

/** A case closed with "new case", kept only in this tab's memory so the person can look back at it. */
export interface PastCase {
  id: number;
  thread: ThreadEntry[];
  last: AnswerView | null;
}

const emptyCards: Cards = { current: null, mostRecentGuide: null, superseded: null, newCasePrompt: null };
type Failure = Exclude<TurnResult, { kind: "accepted" }>;

function acceptAnswer(cards: Cards, view: AnswerView): Cards {
  const { response } = view;
  // The Go decision may supersede the guide preceding a correction question.
  const superseded = [cards.current, cards.mostRecentGuide, cards.superseded].find(
    (old) => old !== null && old.response.decision_id === response.superseded_decision_id,
  );
  return {
    current: view,
    mostRecentGuide: response.state === "guide" ? view : cards.mostRecentGuide,
    superseded: superseded ?? null,
    newCasePrompt: null,
  };
}

export function useGuide(locale: Locale) {
  const [text, setText] = useState("");
  const [cards, setCards] = useState(emptyCards);
  // The conversation for this case, kept only in memory and cleared with the case.
  const [thread, setThread] = useState<ThreadEntry[]>([]);
  const nextEntry = useRef(0);
  const [failure, setFailure] = useState<Failure | null>(null);
  const [busy, setBusy] = useState(false);
  // The message on its way, shown in the thread at once; it moves into the thread when Go accepts it.
  const [pending, setPending] = useState<string | null>(null);
  const [past, setPast] = useState<PastCase[]>([]);
  const latest = useRef<{ thread: ThreadEntry[]; last: AnswerView | null }>({ thread: [], last: null });
  const [clock, setClock] = useState(0);
  const sequence = useRef(0);
  const request = useRef<AbortController | null>(null);
  const lastAttempt = useRef<GuideRequest | null>(null);
  const token = useRef<string | null>(null);
  const mustRestart = useRef(false);
  const retryAt = useRef(0);
  const lastEcho = useRef<Echo | undefined>(undefined);
  // The language of the person's latest message; button presses keep it.
  const answerLocale = useRef<Locale | null>(null);

  useEffect(() => () => {
    sequence.current++;
    request.current?.abort();
  }, []);

  useEffect(() => { latest.current = { thread, last: cards.current }; }, [thread, cards]);

  function archive() {
    const { thread: closed, last } = latest.current;
    if (closed.length) setPast((previous) => [{ id: nextEntry.current++, thread: closed, last }, ...previous]);
  }

  const deadline = failure?.kind === "rateLimited" ? failure.retryAt : 0;
  useEffect(() => {
    if (!deadline) return;
    let timer: ReturnType<typeof setTimeout>;
    function tick() {
      const now = Date.now();
      setClock(now);
      if (now < deadline) timer = setTimeout(tick, Math.min(deadline - now, 1000));
    }
    timer = setTimeout(tick, Math.min(Math.max(deadline - Date.now(), 0), 1000));
    return () => clearTimeout(timer);
  }, [deadline]);

  async function run(input: GuideRequest, echo?: Echo) {
    if (Date.now() < retryAt.current) return;
    const turn = ++sequence.current;
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    lastAttempt.current = input;
    setBusy(true);
    setFailure(null);
    if (input.message !== null) {
      const sent = input.message;
      setPending(sent);
      setText((current) => current.trim() === sent ? "" : current);
    }
    const result = await sendGuide(input, controller.signal);
    if (turn !== sequence.current || controller.signal.aborted) return;
    request.current = null;
    setBusy(false);
    setPending(null);
    if (result.kind === "accepted") {
      const answer = result.answer;
      token.current = answer.state_token;
      mustRestart.current = false;
      lastAttempt.current = null;
      if (input.message === null && input.actions.length === 1 && input.actions[0]?.type === "start_new_case") {
        const newCasePrompt = answer.state === "clarify" && answer.question.field === "journey"
          ? { question: answer.question, decisionID: answer.decision_id }
          : null;
        archive();
        setCards({ ...emptyCards, newCasePrompt });
        setThread([]);
      } else {
        const view = { response: answer, locale: input.answer_locale };
        setCards((previous) => acceptAnswer(previous, view));
        // A restart after a session reset begins a fresh thread.
        const restarted = input.actions[0]?.type === "start_new_case";
        if (restarted) archive();
        setThread((previous) => {
          const entries: ThreadEntry[] = restarted ? [] : [...previous];
          if (input.message !== null) entries.push({ id: nextEntry.current++, kind: "message", text: input.message });
          if (echo) entries.push({ id: nextEntry.current++, kind: "echo", echo });
          entries.push({ id: nextEntry.current++, kind: "reply", view });
          return entries;
        });
      }
      return;
    }
    // Not accepted: give the text back so the person can retry without retyping it.
    if (input.message !== null) {
      const unsent = input.message;
      setText((current) => current === "" ? unsent : current);
    }
    if (result.kind === "sessionReset") {
      token.current = null;
      mustRestart.current = true;
      lastAttempt.current = null;
      setCards(emptyCards);
      setThread([]);
    }
    if (result.kind === "rateLimited") {
      retryAt.current = result.retryAt;
      setClock(Date.now());
    }
    setFailure(result);
  }

  function send(actions: Action[] = [], message: string | null = null, echo?: Echo) {
    // One turn at a time: a second send would cancel the reply that is still being written.
    if (request.current) return;
    lastEcho.current = echo;
    const answer = message === null ? answerLocale.current ?? locale : detectLocale(message, answerLocale.current ?? locale);
    answerLocale.current = answer;
    void run({
      message,
      answer_locale: answer,
      actions: mustRestart.current && actions[0]?.type !== "start_new_case" ? [{ type: "start_new_case" }, ...actions] : actions,
      state_token: token.current,
    }, echo);
  }

  function retry() {
    if (lastAttempt.current) void run(lastAttempt.current, lastEcho.current);
  }

  return {
    text, setText, cards, thread, failure, busy, send, retry, pending, past,
    remainingSeconds: deadline ? Math.max(0, Math.ceil((deadline - clock) / 1000)) : 0,
  };
}
