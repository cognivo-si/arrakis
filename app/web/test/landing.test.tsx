import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { fireEvent, render, screen } from "@testing-library/react";
import { createElement } from "react";
import { describe, expect, it, vi } from "vitest";
import Landing from "../app/landing/landing";
import { locales, type Locale } from "../lib/api";
import { answerMode } from "../lib/flags";
import { generalLandingCopy, generalOnlyLandingCopy, landingCopy, sources } from "../lib/landing-copy";

function strings(value: unknown): string[] {
  if (typeof value === "string") return [value];
  if (typeof value === "object" && value !== null) return Object.values(value).flatMap(strings);
  return [];
}

// "The rules decide the answer", and the words that name the guided level, in each locale.
const rulesDecide: Record<Locale, RegExp> = {
  uz_latn: /qoidalar (?:hal qiladi|belgilaydi)/i,
  uz_cyrl: /қоидалар (?:ҳал қилади|белгилайди)/i,
  ru: /(?:определяют|решают) (?:эти )?правила|правила (?:определяют|решают)/i,
};
const guidedLevel: Record<Locale, RegExp> = {
  uz_latn: /aniq hisob-kitob|ish haqi/i,
  uz_cyrl: /аниқ ҳисоб-китоб|иш ҳақи/i,
  ru: /точн\S* расч|зарплат/i,
};
const withdrawnClaims = [
  "Model faqat taklif qiladi", "Модел фақат таклиф қилади", "Модель только предлагает",
  "javob faqat siz tasdiqlagan faktlar", "жавоб фақат сиз тасдиқлаган фактлар", "ответ строится только на подтверждённых",
  "Javobni til modeli emas, shu qoidalar belgilaydi.", "Жавобни тил модели эмас, шу қоидалар белгилайди.",
];

function shape(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(shape);
  if (typeof value === "object" && value !== null) {
    return Object.fromEntries(Object.entries(value).map(([key, child]) => [key, shape(child)]));
  }
  return typeof value;
}

describe("landing page", () => {
  it("has the same copy structure in every locale", () => {
    for (const locale of locales) expect(shape(landingCopy[locale])).toEqual(shape(landingCopy.uz_latn));
  });

  it("has the same general-answers copy structure in every locale", () => {
    for (const locale of locales) {
      expect(shape(generalLandingCopy[locale])).toEqual(shape(generalLandingCopy.uz_latn));
      for (const text of strings(generalLandingCopy[locale])) expect(text.trim()).not.toBe("");
    }
  });

  it("names the level of every rules-decide claim and never says rules decide general answers", () => {
    for (const locale of locales) {
      const copy = generalLandingCopy[locale];
      const all = strings(copy);
      const ruleClaims = all.filter((text) => rulesDecide[locale].test(text));
      expect(ruleClaims.length, locale).toBeGreaterThan(0);
      for (const text of ruleClaims) expect(text, locale).toMatch(guidedLevel[locale]);
      const general = strings([copy.levels.general, copy.generalSample, copy.approach.points[2]]);
      for (const text of general) expect(text, locale).not.toMatch(rulesDecide[locale]);
      for (const claim of withdrawnClaims) expect(all.join("\n"), locale).not.toContain(claim);
      // The quote check and the lawyer disclaimer stay on both copies.
      expect(copy.approach.points[1].body).toContain(landingCopy[locale].approach.points[1].body.split(" ").slice(-4).join(" "));
      expect(copy.footer.disclaimer).toBe(landingCopy[locale].footer.disclaimer);
      expect(copy.levels.guided.name).not.toBe(copy.levels.general.name);
    }
  });

  it("quotes Civil Code Art. 615 verbatim from the LexUZ corpus row", () => {
    const row = JSON.parse(readFileSync(resolve("test/sources/civil-code-615.jsonl"), "utf8")) as
      { provision_version_id: string; source_url: string; source_text: string; source_text_sha256: string };
    expect(row.provision_version_id).toBe("lexuz:-180552:uz_latn:0:615");
    expect(createHash("sha256").update(row.source_text).digest("hex")).toBe(row.source_text_sha256);
    expect(row.source_url).toBe(sources.housing.url);
    expect(row.source_text.startsWith(sources.housing.quote)).toBe(false);
    expect(row.source_text).toContain(sources.housing.quote);
  });

  it("quotes the demo release's LexUZ texts verbatim", () => {
    const provisions = readFileSync(resolve("../db/releases/demo-draft-r1/provisions.jsonl"), "utf8")
      .trim().split("\n").map((line) => JSON.parse(line) as { source_url: string; source_text: string });
    for (const source of [sources.wages, sources.purchase]) {
      const provision = provisions.find((item) => item.source_url === source.url && item.source_text.startsWith(source.quote));
      expect(provision, source.url).toBeDefined();
    }
  });

  it("sends both sign-in actions to the guide and switches the page language", () => {
    render(createElement(Landing));
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent(landingCopy.uz_latn.hero.title);
    for (const link of screen.getAllByRole("link", { name: landingCopy.uz_latn.hero.cta })) {
      expect(link).toHaveAttribute("href", "/guide");
    }
    expect(screen.getByRole("link", { name: landingCopy.uz_latn.nav.signIn })).toHaveAttribute("href", "/guide");
    for (const link of screen.getAllByRole("link", { name: landingCopy.uz_latn.sample.open })) {
      expect(link).toHaveAttribute("rel", "noopener noreferrer");
    }

    fireEvent.click(screen.getByRole("button", { name: "Ру" }));
    expect(document.documentElement.lang).toBe("ru");
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent(landingCopy.ru.hero.title);
    expect(screen.getByRole("button", { name: "Ру" })).toHaveAttribute("aria-pressed", "true");
    for (const quote of document.querySelectorAll("blockquote")) expect(quote).toHaveAttribute("lang", "uz-Latn");
  });

  it("shows both answer levels and the general sample when general answers are on", () => {
    render(createElement(Landing, { mode: "both" }));
    const copy = generalLandingCopy.uz_latn;
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent(copy.hero.title);
    expect(screen.getByRole("heading", { level: 2, name: copy.levels.title })).toBeVisible();
    for (const level of [copy.levels.guided, copy.levels.general]) {
      expect(screen.getByRole("heading", { level: 3, name: level.name })).toBeVisible();
    }
    expect(screen.getAllByRole("heading", { level: 4 }).map((item) => item.textContent))
      .toEqual([copy.journeys.wages.title, copy.journeys.purchase.title]);
    expect(screen.getByText(copy.generalSample.question)).toBeVisible();
    const housing = [...document.querySelectorAll("blockquote")].find((quote) => quote.getAttribute("cite") === sources.housing.url);
    expect(housing).toHaveTextContent(`… ${sources.housing.quote} …`);
    expect(housing).toHaveAttribute("lang", "uz-Latn");
    expect(screen.queryByText(landingCopy.uz_latn.journeys.title)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Ру" }));
    expect(screen.getByRole("heading", { level: 3, name: generalLandingCopy.ru.levels.general.name })).toBeVisible();
  });

  it("keeps the current copy when general answers are off", () => {
    render(createElement(Landing));
    expect(screen.getByRole("heading", { level: 2, name: landingCopy.uz_latn.journeys.title })).toBeVisible();
    expect(screen.queryByText(generalLandingCopy.uz_latn.levels.general.name)).not.toBeInTheDocument();
  });

  it("has the same general-only copy structure in every locale, with no empty strings", () => {
    for (const locale of locales) {
      expect(shape(generalOnlyLandingCopy[locale])).toEqual(shape(generalOnlyLandingCopy.uz_latn));
      for (const text of strings(generalOnlyLandingCopy[locale])) expect(text.trim()).not.toBe("");
    }
  });

  it("promises no calculations, fact checks or rule-decided answers when every answer is general", () => {
    // Words for confirming facts and for the wages and purchase journeys, in each locale.
    const guidedOnly: Record<Locale, RegExp> = {
      uz_latn: /tasdiqla(?:ysiz|gan)|aniq hisob-kitob|ish haqi|xarid/i,
      uz_cyrl: /тасдиқла(?:йсиз|ган)|аниқ ҳисоб-китоб|иш ҳақи|харид/i,
      ru: /подтвержд[её]нн|подтверждаете|точн\S* расч|зарплат|покупк/i,
    };
    for (const locale of locales) {
      const all = strings(generalOnlyLandingCopy[locale]);
      for (const text of all) {
        expect(text, locale).not.toMatch(guidedOnly[locale]);
        expect(text, locale).not.toMatch(rulesDecide[locale]);
      }
      expect(generalOnlyLandingCopy[locale].approach.points[1]).toEqual(landingCopy[locale].approach.points[1]);
      expect(generalOnlyLandingCopy[locale].footer.disclaimer).toBe(landingCopy[locale].footer.disclaimer);
    }
  });

  it("names no sign-in provider, because sign-in may be Google, email or both", () => {
    for (const copy of [landingCopy, generalLandingCopy, generalOnlyLandingCopy]) {
      for (const locale of locales) expect(strings(copy[locale]).join("\n")).not.toMatch(/google/i);
    }
  });

  it("shows the cited general answer and the covered acts when every answer is general", () => {
    render(createElement(Landing, { mode: "general" }));
    const copy = generalOnlyLandingCopy.uz_latn;
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent(copy.hero.title);
    expect(screen.getByText(copy.sample.question)).toBeVisible();
    expect(screen.getByText(copy.sample.claim)).toBeVisible();
    const quotes = [...document.querySelectorAll("blockquote")];
    expect(quotes.map((quote) => quote.getAttribute("cite"))).toEqual([sources.housing.url]);
    expect(screen.getByRole("heading", { level: 2, name: copy.coverage.title })).toBeVisible();
    for (const act of copy.coverage.acts) expect(screen.getByText(act)).toBeVisible();
    expect(screen.getByRole("link", { name: copy.nav.coverage })).toHaveAttribute("href", "#coverage");
    expect(document.querySelector("#journeys")).toBeNull();
    expect(screen.queryByText(landingCopy.uz_latn.journeys.wages.title)).not.toBeInTheDocument();
    for (const link of screen.getAllByRole("link", { name: copy.hero.cta })) expect(link).toHaveAttribute("href", "/guide");
    fireEvent.click(screen.getByRole("button", { name: "Ру" }));
    expect(screen.getByRole("heading", { level: 2, name: generalOnlyLandingCopy.ru.coverage.title })).toBeVisible();
  });

  it.each([
    [{}, "guided"],
    [{ NEXT_PUBLIC_GENERAL_ANSWERS: "true" }, "both"],
    [{ NEXT_PUBLIC_GENERAL_ANSWERS: "true", NEXT_PUBLIC_GUIDED_ANSWERS: "false" }, "general"],
    [{ NEXT_PUBLIC_GUIDED_ANSWERS: "false" }, "guided"],
  ] as const)("reads the build flags %o as %s", (env, mode) => {
    vi.stubEnv("NEXT_PUBLIC_GENERAL_ANSWERS", "false");
    vi.stubEnv("NEXT_PUBLIC_GUIDED_ANSWERS", "true");
    for (const [key, value] of Object.entries(env)) vi.stubEnv(key, value);
    expect(answerMode()).toBe(mode);
  });
});
