export const locales = ["uz_latn", "uz_cyrl", "ru"] as const;
export const journeys = ["wages", "purchase"] as const;
export const journeyOptions = [...journeys, "other"] as const;
export const answerLevels = ["guided", "general"] as const;
export const generalFields = ["general_question", "general_follow_up"] as const;
export const states = ["professional_help", "clarify", "guide", "limited"] as const;
export const factStatuses = ["proposed", "confirmed", "unknown", "corrected"] as const;
export const allValues = ["none", "partial", "full", "yes", "no", "business", "private", "unknown"] as const;
export const reasonCodes = [
  "citation_failed", "draft_disabled", "evidence_missing", "general_abstain", "general_risk", "locale_unsupported", "no_matching_rule",
  "predicates_false", "repeated_unknown", "risk_dismissal", "temporal_unverified", "withdrawn",
] as const;
export const errorCodes = [
  "invalid_request", "unsupported_media_type", "body_too_large", "origin_rejected",
  "state_reset_required", "sign_in_required", "rate_limited", "unavailable",
] as const;

export const enumFields = {
  payment_status: ["none", "partial", "full"],
  dismissal_reported: ["yes", "no"],
  defect_reported: ["yes", "no"],
  seller_type: ["business", "private"],
} as const;

export const numericFields = {
  payment_month: { min: 1, max: 12 },
  payment_year: { min: 1000, max: 9999 },
  days_after_purchase: { min: 0, max: Number.MAX_SAFE_INTEGER },
} as const;

export const months = Array.from({ length: 12 }, (_, i) => i + 1);
export const htmlLanguage = { uz_latn: "uz-Latn", uz_cyrl: "uz-Cyrl", ru: "ru", en: "en" } as const;

export type Locale = (typeof locales)[number];
export type Journey = (typeof journeys)[number];
export type JourneyOption = (typeof journeyOptions)[number];
export type AnswerLevel = (typeof answerLevels)[number];
export type GeneralField = (typeof generalFields)[number];
export type GuideState = (typeof states)[number];
export type ReasonCode = (typeof reasonCodes)[number];
export type ErrorCode = (typeof errorCodes)[number];
export type FactStatus = (typeof factStatuses)[number];
export type FactField = keyof typeof enumFields | keyof typeof numericFields;
export type QuestionField = FactField | GeneralField | "journey";
export type EnumValue = (typeof allValues)[number];
export type KnownValue = number | Exclude<EnumValue, "unknown">;
export type FactValue = KnownValue | "unknown";

export type Action =
  | { type: "start_new_case" }
  | { type: "choose_journey"; journey: JourneyOption }
  | { type: "confirm_fact"; fact_ref: string }
  | { type: "correct_fact"; fact_ref: string; value: KnownValue }
  | { type: "answer_pending"; question_id: string; value: FactValue };

export interface GuideRequest {
  message: string | null;
  answer_locale: Locale;
  actions: Action[];
  state_token: string | null;
}

export interface Fact {
  fact_ref: string;
  scope_id: string;
  field: FactField;
  value: FactValue;
  status: FactStatus;
  source: "analyze" | "keyword" | "user";
}

export interface Question {
  question_id: string;
  field: QuestionField;
  scope_id: string | null;
  allow_unknown: boolean;
  proposed_value: KnownValue | null;
  options: (KnownValue | JourneyOption)[] | null;
  /** The model's follow-up text; set only for general_follow_up. */
  prompt: string | null;
}

export interface Citation {
  span_id: string;
  quote: string;
  source_language: keyof typeof htmlLanguage;
  act_title: string;
  article_locator: string;
  source_url: string;
}

export interface Claim {
  claim_id: string;
  text: string;
  review_status: "draft" | "approved" | "general";
  citations: Citation[];
}

export interface Channel {
  channel_id: string;
  kind: "phone" | "website";
  destination: string;
  label: string;
}

interface Decision {
  request_id: string;
  bundle_id: string;
  answer_level: AnswerLevel;
  decision_id: string;
  superseded_decision_id: string | null;
  draft: boolean;
  reason_code: ReasonCode | null;
  facts: Fact[];
  claims: Claim[];
  next_action: { id: string; text: string } | null;
  channels: Channel[];
  state_token: string;
  expires_at: string;
}

export type GuideResponse = Decision & (
  | { state: "clarify"; question: Question }
  | { state: Exclude<GuideState, "clarify">; question: null }
);

export interface ErrorResponse {
  request_id: string;
  error: { code: ErrorCode };
}

function object(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function record(value: unknown, keys: readonly string[]): value is Record<string, unknown> {
  return object(value) && Object.keys(value).length === keys.length && keys.every((key) => Object.hasOwn(value, key));
}

function text(value: unknown): value is string {
  return typeof value === "string" && value.length > 0;
}

function uuid(value: unknown): value is string {
  return text(value) && /^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(value);
}

export function member<T extends string>(value: unknown, list: readonly T[]): value is T {
  return typeof value === "string" && list.some((item) => item === value);
}

function hasKey<T extends object>(item: T, key: unknown): key is Extract<keyof T, string> {
  return typeof key === "string" && Object.hasOwn(item, key);
}

export function validFieldValue(field: FactField, value: unknown): value is KnownValue {
  if (hasKey(numericFields, field)) {
    const { min, max } = numericFields[field];
    return typeof value === "number" && Number.isSafeInteger(value) && value >= min && value <= max;
  }
  return member(value, enumFields[field]);
}

function fact(value: unknown): value is Fact {
  if (!record(value, ["fact_ref", "scope_id", "field", "value", "status", "source"]) || !uuid(value.fact_ref) || !uuid(value.scope_id) ||
    !member(value.status, factStatuses) || !member(value.source, ["analyze", "keyword", "user"]) ||
    (!hasKey(enumFields, value.field) && !hasKey(numericFields, value.field))) return false;
  return value.value === "unknown" || validFieldValue(value.field, value.value);
}

function question(value: unknown): value is Question {
  if (!record(value, ["question_id", "field", "scope_id", "allow_unknown", "proposed_value", "options", "prompt"]) ||
    !uuid(value.question_id) || typeof value.allow_unknown !== "boolean") return false;
  if (member(value.field, generalFields)) {
    // A general question is answered in the person's own words: no scope, proposal or options.
    const followUp = value.field === "general_follow_up";
    return value.scope_id === null && value.proposed_value === null && value.options === null &&
      value.allow_unknown === followUp &&
      (followUp ? text(value.prompt) && Array.from(value.prompt).length <= 300 : value.prompt === null);
  }
  if (value.allow_unknown !== true || value.prompt !== null) return false;
  if (value.field === "journey") {
    return value.scope_id === null && value.proposed_value === null &&
      Array.isArray(value.options) && value.options.length > 0 && value.options.every((item) => member(item, journeyOptions));
  }
  const field = value.field;
  if ((!hasKey(enumFields, field) && !hasKey(numericFields, field)) || !uuid(value.scope_id)) return false;
  return (value.proposed_value === null || validFieldValue(field, value.proposed_value)) &&
    (value.options === null || (Array.isArray(value.options) && value.options.length > 0 &&
      value.options.every((item) => validFieldValue(field, item))));
}

function citation(value: unknown): value is Citation {
  return record(value, ["span_id", "quote", "source_language", "act_title", "article_locator", "source_url"]) &&
    text(value.span_id) && text(value.quote) && Array.from(value.quote).length >= 10 &&
    hasKey(htmlLanguage, value.source_language) && text(value.act_title) && text(value.article_locator) &&
    text(value.source_url) && value.source_url.startsWith("https://");
}

function claim(value: unknown): value is Claim {
  return record(value, ["claim_id", "text", "review_status", "citations"]) &&
    text(value.claim_id) && text(value.text) && member(value.review_status, ["approved", "draft", "general"]) &&
    Array.isArray(value.citations) && value.citations.length > 0 && value.citations.every(citation);
}

function channel(value: unknown): value is Channel {
  return record(value, ["channel_id", "kind", "destination", "label"]) &&
    text(value.channel_id) && member(value.kind, ["phone", "website"]) &&
    text(value.destination) && text(value.label);
}

export function isGuideResponse(value: unknown): value is GuideResponse {
  return record(value, ["request_id", "bundle_id", "state", "answer_level", "draft", "reason_code", "question", "facts", "claims",
    "next_action", "channels", "decision_id", "superseded_decision_id", "state_token", "expires_at"]) &&
    uuid(value.request_id) && uuid(value.decision_id) && member(value.answer_level, answerLevels) &&
    text(value.bundle_id) && /^[0-9a-f]{64}$/.test(value.bundle_id) && member(value.state, states) &&
    (value.state === "clarify" ? question(value.question) : value.question === null) &&
    (value.superseded_decision_id === null || uuid(value.superseded_decision_id)) &&
    (value.reason_code === null || member(value.reason_code, reasonCodes)) && typeof value.draft === "boolean" &&
    Array.isArray(value.facts) && value.facts.every(fact) && Array.isArray(value.claims) && value.claims.every(claim) &&
    // Model-written claims belong to the general level only, and the general level has no draft rules.
    value.claims.every((item) => (item.review_status === "general") === (value.answer_level === "general")) &&
    (value.answer_level === "guided" || (value.draft === false && value.facts.length === 0)) &&
    Array.isArray(value.channels) && value.channels.every(channel) &&
    (value.next_action === null || (record(value.next_action, ["id", "text"]) && text(value.next_action.id) && text(value.next_action.text))) &&
    text(value.state_token) && value.state_token.length <= 8192 &&
    text(value.expires_at) && Number.isFinite(Date.parse(value.expires_at));
}

export function isErrorResponse(value: unknown): value is ErrorResponse {
  return record(value, ["request_id", "error"]) && uuid(value.request_id) &&
    record(value.error, ["code"]) && member(value.error.code, errorCodes);
}

export type TurnResult =
  | { kind: "accepted"; answer: GuideResponse }
  | { kind: "rateLimited"; retryAt: number }
  | { kind: "unavailable" | "sessionReset" | "signInRequired" | "invalid" };

export const apiBase = process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8080";

export async function sendGuide(input: GuideRequest, signal: AbortSignal): Promise<TurnResult> {
  let response: Response;
  try {
    response = await fetch(new URL("/v1/guide", apiBase).href, {
      method: "POST",
      credentials: "include",
      headers: { "Content-Type": "application/json" },
      cache: "no-store",
      body: JSON.stringify(input),
      signal,
    });
  } catch {
    return { kind: "unavailable" };
  }
  if (response.status === 503) return { kind: "unavailable" };
  if (response.status === 429) return { kind: "rateLimited", retryAt: retryTime(response.headers.get("Retry-After")) };
  const value: unknown = await response.json().catch(() => undefined);
  if (response.status === 409 && isErrorResponse(value) && value.error.code === "state_reset_required") {
    return { kind: "sessionReset" };
  }
  if (response.status === 401 && isErrorResponse(value) && value.error.code === "sign_in_required") {
    return { kind: "signInRequired" };
  }
  if (response.ok && isGuideResponse(value)) return { kind: "accepted", answer: value };
  return { kind: "invalid" };
}

export function retryTime(header: string | null): number {
  const now = Date.now();
  if (header === null) return now + 1000;
  const time = /^\d+$/.test(header.trim()) ? now + Number(header) * 1000 : Date.parse(header);
  return Number.isFinite(time) && time <= Number.MAX_SAFE_INTEGER ? Math.max(now, time) : now + 1000;
}
