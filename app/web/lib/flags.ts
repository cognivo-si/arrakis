// GENERAL_ANSWERS and GUIDED_ANSWERS gate the answer levels in the API and their copy here;
// next.config.mjs maps them at build time.
export function generalAnswersEnabled(): boolean {
  return process.env.NEXT_PUBLIC_GENERAL_ANSWERS === "true";
}

/** Which answers the API gives: the guided journeys only, both levels, or general answers to everything. */
export type AnswerMode = "guided" | "both" | "general";

export function answerMode(): AnswerMode {
  if (!generalAnswersEnabled()) return "guided";
  return process.env.NEXT_PUBLIC_GUIDED_ANSWERS === "false" ? "general" : "both";
}
