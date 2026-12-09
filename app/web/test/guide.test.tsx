import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { guideTurn, guideTurns } from "./fixtures";
import { mockResponses, openGuide, requestBody, typeAndSend, uz } from "./guide-helpers";

describe("questions and answers", () => {
  it("shows the full brand and gives each visible control an accessible name", async () => {
    mockResponses(guideTurn("wages_uz_latn"));
    openGuide();
    expect(screen.getByRole("banner")).toHaveTextContent("Huquqim AI by Cognivo Inc.");
    // The answer language follows what the person writes, so the workspace has no language switch.
    expect(screen.queryByRole("group", { name: uz.copy.language })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: uz.copy.settings })).toHaveAttribute("aria-haspopup", "dialog");
    typeAndSend("Oktabr oyligimning yarmini oldim.");
    await screen.findByRole("heading", { name: uz.questions.payment_month });
    for (const button of screen.getAllByRole("button")) expect(button).toHaveAccessibleName();
  });

  it("renders one chooser and sends both the journey choice and unknown action", async () => {
    const mock = mockResponses(...guideTurns("chooser"), guideTurn("purchase_uz_latn"));
    openGuide();
    typeAndSend("Bir savolim bor.");
    const question = await screen.findByRole("region", { name: uz.questions.journey });
    expect(screen.getAllByRole("region")).toHaveLength(1);
    expect(within(question).getAllByRole("button")).toHaveLength(3);
    await act(async () => fireEvent.click(within(question).getByRole("button", { name: uz.copy.unknown })));
    expect(requestBody(mock).actions).toEqual([{
      type: "answer_pending", question_id: guideTurn("chooser").question?.question_id, value: "unknown",
    }]);
    await screen.findByRole("heading", { name: uz.questions.journey });
    fireEvent.click(screen.getByRole("button", { name: uz.journeys.purchase }));
    expect(requestBody(mock).actions).toEqual([{ type: "choose_journey", journey: "purchase" }]);
    expect(requestBody(mock).state_token).toBe(guideTurn("chooser", 1).state_token);
    expect(await screen.findByRole("heading", { name: uz.questions.defect_reported })).toHaveFocus();
  });

  it("shows limited guidance after two unknown journey answers", async () => {
    const mock = mockResponses(...guideTurns("journey_unknown"));
    openGuide();
    typeAndSend("Bir savolim bor.");
    await screen.findByRole("heading", { name: uz.questions.journey });
    await act(async () => fireEvent.click(screen.getByRole("button", { name: uz.copy.unknown })));
    fireEvent.click(screen.getByRole("button", { name: uz.copy.unknown }));
    expect(requestBody(mock)).toMatchObject({ state_token: guideTurn("journey_unknown", 1).state_token,
      actions: [{ type: "answer_pending", value: "unknown" }] });
    expect(await screen.findByRole("heading", { name: uz.states.limited })).toHaveFocus();
    expect(screen.getByText(uz.reasons.repeated_unknown)).toBeVisible();
    expect(screen.queryByRole("heading", { name: uz.questions.journey })).not.toBeInTheDocument();
  });

  it("shows 12 month options, confirms the scoped proposal, and changes a chip with correct_fact", async () => {
    const first = guideTurn("wages_uz_latn");
    const mock = mockResponses(first, guideTurn("wages_uz_latn", 1), guideTurn("wages_uz_latn", 2));
    openGuide();
    typeAndSend("Oktabr oyligimning yarmini oldim.");
    const question = await screen.findByRole("region", { name: uz.questions.payment_month });
    for (const month of uz.months) expect(within(question).getByRole("button", { name: month })).toBeEnabled();
    const monthFact = first.facts.find((fact) => fact.field === "payment_month");
    expect(within(question).getByText(uz.months[9], { selector: "strong" })).toBeInTheDocument();
    fireEvent.click(within(question).getByRole("button", { name: uz.copy.change }));
    expect(within(question).getByRole("combobox", { name: uz.fields.payment_month })).toHaveValue("10");
    fireEvent.click(within(question).getByRole("button", { name: uz.copy.cancel }));
    fireEvent.click(within(question).getByRole("button", { name: uz.copy.confirm }));
    expect(requestBody(mock).actions).toEqual([{ type: "confirm_fact", fact_ref: monthFact?.fact_ref }]);

    await screen.findByRole("heading", { name: uz.questions.payment_year });
    const factPanel = screen.getByRole("heading", { name: uz.copy.reviewFacts }).parentElement;
    if (!factPanel) throw new Error("Expected facts section");
    const statusFact = first.facts.find((fact) => fact.field === "payment_status");
    const chip = within(factPanel).getByText(uz.fields.payment_status).closest("li");
    if (!chip) throw new Error("Expected a payment status chip");
    expect(chip).toHaveTextContent(uz.statuses.proposed);
    fireEvent.click(within(chip).getByRole("button", { name: new RegExp(uz.copy.change) }));
    fireEvent.change(within(chip).getByRole("combobox"), { target: { value: "none" } });
    fireEvent.click(within(chip).getByRole("button", { name: uz.copy.save }));
    expect(requestBody(mock).actions).toEqual([{ type: "correct_fact", fact_ref: statusFact?.fact_ref, value: "none" }]);
    await screen.findAllByText(uz.statuses.confirmed);
  });

  it("answers the month question with a numeric month", async () => {
    const pending = guideTurn("wages_uz_latn");
    const mock = mockResponses(pending, guideTurn("wages_uz_latn", 1));
    openGuide();
    typeAndSend("Oktabr oyligimning yarmini oldim.");
    const question = await screen.findByRole("region", { name: uz.questions.payment_month });
    fireEvent.click(within(question).getByRole("button", { name: uz.months[0] }));
    expect(requestBody(mock).actions).toEqual([{ type: "answer_pending", question_id: pending.question?.question_id, value: 1 }]);
    await screen.findByRole("heading", { name: uz.questions.payment_year });
  });

  it.each([
    { fixture: "wages_uz_latn", index: 2, field: "payment_year", min: "1000", max: "9999", value: "2026" },
    { fixture: "purchase_days", index: 0, field: "days_after_purchase", min: "0", max: "9007199254740991", value: "2" },
  ] as const)("renders the Go numeric bounds for $field", async ({ fixture, index, field, min, max, value }) => {
    const pending = guideTurn(fixture, index);
    const mock = mockResponses(pending, guideTurn(fixture, index + 1));
    openGuide();
    typeAndSend("Savol uchun yozuv.");
    const question = await screen.findByRole("region", { name: uz.questions[field] });
    const input = within(question).getByRole("spinbutton", { name: uz.fields[field] });
    expect(input).toHaveAttribute("min", min);
    expect(input).toHaveAttribute("max", max);
    fireEvent.change(input, { target: { value: String(Number(min) - 1) } });
    expect(within(question).getByRole("button", { name: uz.copy.save })).toBeDisabled();
    fireEvent.change(input, { target: { value } });
    fireEvent.click(within(question).getByRole("button", { name: uz.copy.save }));
    expect(requestBody(mock).actions).toEqual([{
      type: "answer_pending", question_id: pending.question?.question_id, value: Number(value),
    }]);
    await screen.findByRole("heading", { name: uz.questions[fixture === "wages_uz_latn" ? "payment_year" : "seller_type"] });
  });

  it("shows both dismissal answers and the referral-only escalation without a draft banner", async () => {
    const mock = mockResponses(...guideTurns("professional_help_referral"));
    openGuide();
    typeAndSend("Meni ishdan bo‘shatishdi.");
    const question = await screen.findByRole("region", { name: uz.questions.dismissal_reported });
    expect(within(question).getByRole("button", { name: uz.values.no })).toBeEnabled();
    expect(within(question).getByRole("button", { name: uz.copy.unknown })).toBeEnabled();
    fireEvent.click(within(question).getByRole("button", { name: uz.values.yes }));
    expect(requestBody(mock).actions[0]).toMatchObject({ type: "answer_pending", value: "yes" });
    expect(await screen.findByRole("heading", { name: uz.states.professional_help })).toHaveFocus();
    expect(screen.queryByText(uz.copy.draft)).not.toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: uz.copy.explanation })).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Namuna maslahat markazi" })).toHaveAttribute("href", "https://example.invalid/referral");
  });

  it("distinguishes an unknown fact with text", async () => {
    mockResponses(guideTurn("unknown", 1));
    openGuide();
    typeAndSend("Bilmayman.");
    await screen.findByRole("heading", { name: uz.questions.payment_year });
    const factList = screen.getByRole("heading", { name: uz.copy.reviewFacts }).parentElement;
    if (!factList) throw new Error("Missing case facts");
    expect(within(factList).getByText(uz.statuses.unknown, { selector: ".fact-status" })).toBeInTheDocument();
    expect(within(factList).getAllByText(uz.statuses.confirmed)).toHaveLength(2);
  });

  it("labels an explanation separately and opens the exact source quote with its language", async () => {
    const fixture = guideTurn("purchase_ru", 4);
    const citation = fixture.claims[0]?.citations[0];
    if (!citation) throw new Error("Missing fixture citation");
    mockResponses(fixture);
    openGuide();
    const user = userEvent.setup();
    await user.type(screen.getByRole("textbox"), "Нужна помощь.");
    await user.click(screen.getByRole("button", { name: uz.copy.send }));
    expect(await screen.findByRole("heading", { name: "Пояснение" })).toBeVisible();
    expect(screen.getByText("ЧЕРНОВИК – не юридическая консультация")).toBeVisible();
    const answer = screen.getByRole("article");
    const details = Array.from(answer.querySelectorAll("details")).find((item) =>
      item.querySelector("blockquote")?.textContent === citation.quote);
    if (!details) throw new Error("Missing source disclosure");
    expect(details.open).toBe(false);
    const summary = details.querySelector("summary");
    if (!summary) throw new Error("Missing source title");
    expect(summary).toHaveTextContent(citation.act_title);
    expect(summary).toHaveTextContent(citation.article_locator);
    await user.click(summary);
    expect(details.open).toBe(true);
    const quote = details.querySelector("blockquote");
    expect(quote?.textContent).toBe(citation.quote);
    expect(quote).toHaveAttribute("lang", "uz-Latn");
    const official = within(details).getByRole("link");
    expect(official).toHaveAttribute("href", citation.source_url);
    expect(official).toHaveAttribute("target", "_blank");
    expect(official).toHaveAttribute("rel", "noopener noreferrer");
  });
});

it("runs a full wages flow without storing or logging private input and keeps a superseded guide collapsed", async () => {
  const access = vi.spyOn(Storage.prototype, "setItem");
  const cookies = vi.spyOn(Document.prototype, "cookie", "set");
  const push = vi.spyOn(history, "pushState");
  const replace = vi.spyOn(history, "replaceState");
  const logs = (["assert", "count", "debug", "dir", "error", "group", "info", "log", "table", "time", "trace", "warn"] as const)
    .map((method) => vi.spyOn(console, method).mockImplementation(() => undefined));
  const mock = mockResponses(...guideTurns("wages_uz_latn"));
  openGuide();
  typeAndSend("Oktabr oyligimning yarmini oldim.");
  const monthQuestion = await screen.findByRole("region", { name: uz.questions.payment_month });
  fireEvent.click(within(monthQuestion).getByRole("button", { name: uz.copy.confirm }));
  await screen.findByRole("heading", { name: uz.questions.payment_year });
  fireEvent.click(screen.getByRole("button", { name: `${uz.copy.confirm} · ${uz.fields.payment_status} · ${uz.values.partial}` }));
  await waitFor(() => expect(screen.getAllByText(uz.statuses.confirmed)).toHaveLength(2));
  typeAndSend("2026.");
  const confirmation = await screen.findByRole("button", { name: uz.copy.confirm });
  fireEvent.click(confirmation);
  expect(await screen.findByRole("heading", { name: uz.states.guide })).toHaveFocus();
  expect(screen.getByText(uz.copy.draft)).toBeVisible();
  expect(screen.getByRole("heading", { name: uz.copy.assumptions })).toBeVisible();

  typeAndSend("Qolganini ham hozir to‘lashdi.");
  const correction = await screen.findByRole("region", { name: uz.questions.payment_status });
  fireEvent.click(within(correction).getByRole("button", { name: uz.copy.confirm }));
  expect(await screen.findByRole("heading", { name: uz.states.limited })).toHaveFocus();
  expect(screen.getByText(uz.statuses.corrected)).toBeVisible();
  const archived = screen.getByText(new RegExp(uz.copy.superseded)).closest("details");
  expect(archived).not.toHaveAttribute("open");
  expect(archived?.nextElementSibling).toBe(screen.getByRole("article"));

  expect(mock).toHaveBeenCalledTimes(7);
  for (const [url, request] of mock.mock.calls) {
    const target = new URL(String(url));
    expect(target.origin).toBe("http://localhost:8080");
    expect(target.pathname).toBe("/v1/guide");
    expect(target.search).toBe("");
    expect(request).toMatchObject({ method: "POST", credentials: "include", headers: { "Content-Type": "application/json" } });
  }
  expect(requestBody(mock, 0).message).toBe("Oktabr oyligimning yarmini oldim.");
  expect(requestBody(mock, 1).state_token).toBe(guideTurn("wages_uz_latn").state_token);
  for (const channel of [access, cookies, push, replace, ...logs]) expect(channel).not.toHaveBeenCalled();
});
