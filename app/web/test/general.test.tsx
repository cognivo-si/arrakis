import { act, fireEvent, screen, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { guideTurn, guideTurns } from "./fixtures";
import { mockResponses, openGuide, requestBody, typeAndSend, uz } from "./guide-helpers";

const question = "Uy egasi meni oldindan aytmasdan chiqarib yubormoqchi.";

describe("general answers", () => {
  beforeEach(() => { vi.stubEnv("NEXT_PUBLIC_GENERAL_ANSWERS", "true"); });

  it("starts by asking for the problem in the person's own words, with no topic chooser", () => {
    mockResponses();
    openGuide();
    expect(screen.getByRole("heading", { name: uz.copy.emptyTitle })).toBeVisible();
    for (const tip of uz.copy.emptyTips) expect(screen.getByText(tip)).toBeVisible();
    expect(screen.queryByText(uz.copy.intro)).not.toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: uz.questions.journey })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: uz.journeys.wages })).not.toBeInTheDocument();
  });

  it("shows a general answer with its level, notice and verified quote", async () => {
    const answer = guideTurn("general_guide");
    const mock = mockResponses(answer);
    openGuide();
    typeAndSend(question);
    expect(requestBody(mock)).toMatchObject({ message: question, actions: [] });
    expect(await screen.findByRole("heading", { name: uz.states.guide })).toHaveFocus();
    const card = screen.getByRole("article");
    expect(card).toHaveAttribute("data-level", "general");
    expect(within(card).getByText(uz.levels.general)).toBeVisible();
    expect(within(card).getByText(uz.copy.generalNotice)).toBeVisible();
    const claim = answer.claims[0];
    const quote = claim?.citations[0]?.quote;
    if (!claim || !quote) throw new Error("Expected a cited general claim");
    expect(within(card).getByText(claim.text)).toBeVisible();
    expect(within(card).getByText(quote, { selector: "blockquote" })).toBeInTheDocument();
  });

  it("asks one follow-up in the model's words and accepts the reply from the composer", async () => {
    const [asked, answered] = guideTurns("general_follow_up");
    if (asked?.state !== "clarify" || !answered) throw new Error("Expected a follow-up fixture");
    const mock = mockResponses(asked, answered);
    openGuide();
    typeAndSend(question);
    const panel = await screen.findByRole("region", { name: uz.questions.general_follow_up });
    expect(within(panel).getByText(asked.question.prompt ?? "")).toBeVisible();
    expect(within(panel).getByText(uz.copy.answerInComposer)).toBeVisible();
    expect(within(panel).getByRole("button", { name: uz.copy.unknown })).toBeEnabled();

    typeAndSend("Ha, yozma.");
    expect(requestBody(mock)).toMatchObject({ message: "Ha, yozma.", actions: [], state_token: asked.state_token });
    expect(await screen.findByRole("heading", { name: uz.states.guide })).toHaveFocus();
    expect(screen.queryByRole("region", { name: uz.questions.general_follow_up })).not.toBeInTheDocument();
  });

  it("answers a follow-up with unknown", async () => {
    const [asked] = guideTurns("general_follow_up");
    if (asked?.state !== "clarify") throw new Error("Expected a follow-up fixture");
    const mock = mockResponses(asked, guideTurn("general_abstain"));
    openGuide();
    typeAndSend(question);
    const panel = await screen.findByRole("region", { name: uz.questions.general_follow_up });
    await act(async () => fireEvent.click(within(panel).getByRole("button", { name: uz.copy.unknown })));
    expect(requestBody(mock).actions).toEqual([{ type: "answer_pending", question_id: asked.question.question_id, value: "unknown" }]);
  });

  it("offers another topic in the chooser and asks for the question without an unknown option", async () => {
    const [chooser, other] = guideTurns("general_chooser");
    const mock = mockResponses(chooser, other);
    openGuide();
    typeAndSend("Bir savolim bor.");
    const panel = await screen.findByRole("region", { name: uz.questions.journey });
    expect(within(panel).getAllByRole("button").map((button) => button.textContent)).toEqual([
      uz.journeys.wages, uz.journeys.purchase, uz.journeys.other, uz.copy.unknown,
    ]);
    fireEvent.click(within(panel).getByRole("button", { name: uz.journeys.other }));
    expect(requestBody(mock).actions).toEqual([{ type: "choose_journey", journey: "other" }]);
    const ask = await screen.findByRole("region", { name: uz.questions.general_question });
    expect(within(ask).queryByRole("button")).not.toBeInTheDocument();
  });

  it("sends general_abstain to professional help without the model's claims", async () => {
    const help = guideTurn("general_abstain");
    mockResponses(help);
    openGuide();
    typeAndSend(question);
    expect(await screen.findByRole("heading", { name: uz.states.professional_help })).toHaveFocus();
    expect(screen.getByText(uz.reasons.general_abstain)).toBeVisible();
    expect(screen.queryByText(uz.copy.generalNotice)).not.toBeInTheDocument();
    expect(document.querySelector("blockquote")).toBeNull();
    for (const channel of help.channels) expect(screen.getByRole("link", { name: channel.label })).toBeVisible();
  });

  it("sends general_risk to professional help and keeps the verified articles beside the referral", async () => {
    const help = guideTurn("general_risk");
    mockResponses(help);
    openGuide();
    typeAndSend(question);
    expect(await screen.findByRole("heading", { name: uz.states.professional_help })).toHaveFocus();
    expect(screen.getByText(uz.reasons.general_risk)).toBeVisible();
    expect(screen.getByText(uz.copy.generalNotice)).toBeVisible();
    expect(document.querySelector("blockquote")).not.toBeNull();
    for (const channel of help.channels) expect(screen.getByRole("link", { name: channel.label })).toBeVisible();
  });
});

describe("general answers switched off", () => {
  it("starts the guided level from the person's own words, without a topic chooser", () => {
    vi.stubEnv("NEXT_PUBLIC_GENERAL_ANSWERS", "false");
    mockResponses();
    openGuide();
    expect(screen.getByText(uz.copy.intro)).toBeVisible();
    expect(screen.getByRole("heading", { name: uz.copy.emptyTitle })).toBeVisible();
    for (const tip of uz.copy.emptyTips) expect(screen.getByText(tip)).toBeVisible();
    expect(screen.queryByRole("heading", { name: uz.questions.journey })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: uz.journeys.wages })).not.toBeInTheDocument();
    expect(screen.queryByText(uz.levels.guided)).not.toBeInTheDocument();
  });
});
