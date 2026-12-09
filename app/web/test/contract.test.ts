import { describe, expect, it } from "vitest";
import request from "../../api/internal/httpapi/schemas/guide_request.schema.json";
import response from "../../api/internal/httpapi/schemas/guide_response.schema.json";
import { answerLevels, enumFields, errorCodes, generalFields, isErrorResponse, isGuideResponse, locales, member, numericFields, validFieldValue } from "../lib/api";
import { dictionaries } from "../lib/locale";
import { fixtureFiles, guideTurn } from "./fixtures";

function members(schema: unknown): string[] {
  if (Array.isArray(schema)) return schema.flatMap(members);
  if (typeof schema !== "object" || schema === null) return [];
  return Object.entries(schema).flatMap(([key, value]) => key === "enum" && Array.isArray(value)
    ? value.filter((item): item is string => typeof item === "string")
    : members(value));
}

function keyTree(value: object): unknown {
  return Object.fromEntries(Object.entries(value).map(([key, child]) =>
    [key, typeof child === "object" && child !== null ? keyTree(child) : typeof child]));
}

describe("Go guide contract", () => {
  it.each(Object.entries(fixtureFiles))("checks every response in %s", (_, values) => {
    expect(Array.isArray(values)).toBe(true);
    if (!Array.isArray(values)) throw new Error("Expected a turn array");
    expect(values.length).toBeGreaterThan(0);
    for (const value of values) expect(isGuideResponse(value) || isErrorResponse(value)).toBe(true);
  });

  it("rejects unknown keys, invalid states and the wrong fact value type", () => {
    const valid = guideTurn("wages_uz_latn");
    expect(isGuideResponse({ ...valid, unannounced: true })).toBe(false);
    expect(isGuideResponse({ ...valid, question: null })).toBe(false);
    expect(isGuideResponse({ ...valid, state: "approved" })).toBe(false);
    expect(isGuideResponse({ ...valid, facts: [{ ...valid.facts[0], value: "business" }] })).toBe(false);
  });

  it("keeps model-written claims and follow-ups on the general level", () => {
    const general = guideTurn("general_guide");
    const followUp = guideTurn("general_follow_up");
    const guided = guideTurn("wages_uz_latn", 4);
    expect(guided.claims.length).toBeGreaterThan(0);
    expect(isGuideResponse({ ...general, answer_level: "guided" })).toBe(false);
    expect(isGuideResponse({ ...guided, answer_level: "general" })).toBe(false);
    expect(isGuideResponse({ ...general, draft: true })).toBe(false);
    if (followUp.state !== "clarify") throw new Error("Expected a follow-up question");
    expect(isGuideResponse({ ...followUp, question: { ...followUp.question, prompt: null } })).toBe(false);
    expect(isGuideResponse({ ...followUp, question: { ...followUp.question, allow_unknown: false } })).toBe(false);
    expect(isGuideResponse({ ...followUp, question: { ...followUp.question, prompt: "x".repeat(301) } })).toBe(false);
    const chooser = guideTurn("general_chooser", 1);
    if (chooser.state !== "clarify") throw new Error("Expected the general question");
    expect(chooser.question.allow_unknown).toBe(false);
    expect(isGuideResponse({ ...chooser, question: { ...chooser.question, allow_unknown: true } })).toBe(false);
  });

  it("covers fields, values, reasons and locale keys from the Go schemas", () => {
    const { fact, question } = response.definitions;
    const fields = members(question.properties.field).sort();
    const values = members(fact.properties.value).sort();
    const reasons = members(response.oneOf[0]?.properties.reason_code).sort();
    const states = members(response.oneOf[0]?.properties.state).sort();
    const journeyOptions = members(question.properties.options).filter((item) => !values.includes(item)).sort();
    const statusOptions = members(fact.properties.status).sort();
    expect(members(request.properties.answer_locale).sort()).toEqual([...locales].sort());
    expect(members(response.oneOf[1]?.properties.error).sort()).toEqual([...errorCodes].sort());
    expect([...Object.keys(enumFields), ...Object.keys(numericFields)].sort())
      .toEqual(fields.filter((field) => field !== "journey" && !member(field, generalFields)));
    expect(fields).toEqual(expect.arrayContaining([...generalFields]));
    expect(members(response.oneOf[0]?.properties.answer_level).sort()).toEqual([...answerLevels].sort());
    for (const locale of locales) {
      const dictionary = dictionaries[locale];
      expect(keyTree(dictionary)).toEqual(keyTree(dictionaries.uz_latn));
      expect(Object.keys(dictionary.fields).sort()).toEqual(fields);
      expect(Object.keys(dictionary.questions).sort()).toEqual(fields);
      expect(Object.keys(dictionary.values).sort()).toEqual(values);
      expect(Object.keys(dictionary.reasons).sort()).toEqual(reasons);
      expect(Object.keys(dictionary.states).sort()).toEqual(states);
      expect(Object.keys(dictionary.journeys).sort()).toEqual(journeyOptions);
      expect(Object.keys(dictionary.statuses).sort()).toEqual(statusOptions);
      expect(Object.keys(dictionary.levels).sort()).toEqual([...answerLevels].sort());
      expect(new Set(dictionary.months).size).toBe(12);
    }
  });

  it("enforces Go's field bounds and the JSON safe integer ceiling", () => {
    expect(validFieldValue("payment_month", 12)).toBe(true);
    expect(validFieldValue("payment_month", 13)).toBe(false);
    expect(validFieldValue("payment_year", 999)).toBe(false);
    expect(validFieldValue("payment_year", 9999)).toBe(true);
    expect(validFieldValue("days_after_purchase", 0)).toBe(true);
    expect(validFieldValue("days_after_purchase", Number.MAX_SAFE_INTEGER)).toBe(true);
    expect(validFieldValue("days_after_purchase", Number.MAX_SAFE_INTEGER + 1)).toBe(false);
  });
});
