import { act, fireEvent, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { guideTurn, resetFixture } from "./fixtures";
import { deferred, json, messageBox, mockResponses, openGuide, requestBody, typeAndSend, uz } from "./guide-helpers";

describe("guide requests", () => {
  it("starts a new case with only the reset action and asks for a fresh description", async () => {
    const guide = guideTurn("wages_uz_latn", 4);
    const mock = mockResponses(guide, guideTurn("chooser"));
    openGuide();
    expect(screen.getByRole("button", { name: "Yangi holat" })).toBeDisabled();
    typeAndSend("Oyligim haqida.");
    await screen.findByRole("heading", { name: uz.states.guide });
    fireEvent.click(screen.getByRole("button", { name: "Yangi holat" }));
    expect(requestBody(mock, 1)).toEqual({ message: null, answer_locale: "uz_latn", state_token: guide.state_token,
      actions: [{ type: "start_new_case" }] });
    expect(await screen.findByRole("heading", { name: uz.copy.emptyTitle })).toHaveFocus();
    expect(screen.queryByRole("button", { name: uz.journeys.purchase })).not.toBeInTheDocument();
    expect(screen.queryByRole("article")).not.toBeInTheDocument();
    expect(screen.queryByText(uz.copy.draft)).not.toBeInTheDocument();
  });

  it("keeps the closed case in this tab's list of earlier cases and shows it read-only", async () => {
    mockResponses(guideTurn("wages_uz_latn", 4), guideTurn("chooser"));
    openGuide();
    typeAndSend("Oyligim haqida.");
    await screen.findByRole("heading", { name: uz.states.guide });
    fireEvent.click(screen.getByRole("button", { name: "Yangi holat" }));
    await screen.findByRole("heading", { name: uz.copy.emptyTitle });
    const earlier = screen.getByRole("navigation", { name: "Oldingi holatlar" });
    fireEvent.click(within(earlier).getByRole("button", { name: /Oyligim haqida\./ }));
    expect(screen.getByText("Oldingi holat (faqat oʻqish uchun)")).toBeInTheDocument();
    expect(screen.queryByRole("textbox")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Joriy holatga qaytish" }));
    expect(messageBox()).toBeInTheDocument();
  });

  it("recovers from a 409 on Confirm by restarting with the next typed description", async () => {
    const mock = mockResponses(guideTurn("wages_uz_latn"), json(resetFixture(), 409), guideTurn("purchase_uz_latn"));
    openGuide();
    typeAndSend("Oktabr oyligimning yarmini oldim.");
    await screen.findByRole("heading", { name: uz.questions.payment_month });
    fireEvent.click(screen.getByRole("button", { name: uz.copy.confirm }));
    expect(await screen.findByRole("alert")).toHaveTextContent(uz.copy.sessionReset);
    expect(messageBox()).toHaveValue("");
    expect(screen.getByRole("button", { name: uz.copy.send })).toBeDisabled();
    expect(screen.getByRole("heading", { name: uz.copy.emptyTitle })).toHaveFocus();
    expect(screen.queryByRole("button", { name: uz.journeys.purchase })).not.toBeInTheDocument();
    typeAndSend("Sotib olgan telefonim buzuq chiqdi.");
    expect(requestBody(mock, 2)).toEqual({ message: "Sotib olgan telefonim buzuq chiqdi.", answer_locale: "uz_latn", state_token: null,
      actions: [{ type: "start_new_case" }] });
    await screen.findByRole("heading", { name: uz.questions.defect_reported });
  });

  it("drops a superseded card when the next accepted turn does not reference one", async () => {
    mockResponses(guideTurn("wages_uz_latn", 4), guideTurn("wages_uz_latn", 6), guideTurn("chooser"));
    openGuide();
    typeAndSend("Oyligim haqida.");
    await screen.findByRole("heading", { name: uz.states.guide });
    typeAndSend("Tuzatish.");
    await screen.findByText(new RegExp(uz.copy.superseded));
    typeAndSend("Keyingi xabar.");
    await screen.findByRole("heading", { name: uz.questions.journey });
    expect(screen.queryByText(new RegExp(uz.copy.superseded))).not.toBeInTheDocument();
  });

  it("shows the sent message at once, clears the box and moves focus to the accepted question", async () => {
    const answer = deferred<Response>();
    const mock = vi.fn<typeof fetch>().mockReturnValue(answer.promise);
    vi.stubGlobal("fetch", mock);
    const { container } = openGuide();
    typeAndSend("Hozir javob kutyapman.");
    expect(messageBox()).toHaveValue("");
    expect(screen.getAllByText("Hozir javob kutyapman.").length).toBeGreaterThan(0);
    expect(screen.getByRole("status")).toHaveTextContent(uz.copy.sending);
    await act(async () => answer.resolve(json(guideTurn("wages_uz_latn"))));
    expect(messageBox()).toHaveValue("");
    expect(screen.getByRole("heading", { name: uz.questions.payment_month })).toHaveFocus();
    expect(container.querySelector("[aria-live]")).toHaveAttribute("aria-live", "polite");
  });

  it("sends one turn at a time so a second Enter cannot cancel the reply being written", async () => {
    const first = deferred<Response>();
    const mock = vi.fn<typeof fetch>().mockReturnValueOnce(first.promise)
      .mockResolvedValueOnce(json(guideTurn("purchase_uz_latn")));
    vi.stubGlobal("fetch", mock);
    openGuide();
    typeAndSend("Birinchi xabar.");
    typeAndSend("Keyingi xabar.");
    expect(mock).toHaveBeenCalledTimes(1);
    expect(mock.mock.calls[0]?.[1]?.signal?.aborted).toBe(false);
    expect(messageBox()).toHaveValue("Keyingi xabar.");
    await act(async () => first.resolve(json(guideTurn("wages_uz_latn"))));
    expect(screen.getByRole("heading", { name: uz.questions.payment_month })).toHaveFocus();
    expect(messageBox()).toHaveValue("Keyingi xabar.");
  });

  it("keeps newer unsent typing when an earlier message is accepted", async () => {
    const answer = deferred<Response>();
    vi.stubGlobal("fetch", vi.fn<typeof fetch>().mockReturnValue(answer.promise));
    openGuide();
    typeAndSend("Yuborilgan matn.");
    fireEvent.change(messageBox(), { target: { value: "Yangi qoralama." } });
    await act(async () => answer.resolve(json(guideTurn("wages_uz_latn"))));
    expect(messageBox()).toHaveValue("Yangi qoralama.");
  });

  it.each(["503", "network"])("keeps the draft on %s and retries the exact original request", async (failure) => {
    const answer = guideTurn("wages_uz_latn");
    const mock = failure === "503"
      ? mockResponses(json({ error: { code: "unavailable" } }, 503), answer)
      : vi.fn<typeof fetch>().mockRejectedValueOnce(new TypeError("network failed")).mockResolvedValueOnce(json(answer));
    vi.stubGlobal("fetch", mock);
    openGuide();
    typeAndSend("Saqlanadigan matn.");
    expect(await screen.findByRole("alert")).toHaveTextContent(uz.copy.unavailable);
    expect(messageBox()).toHaveValue("Saqlanadigan matn.");
    fireEvent.click(screen.getByRole("button", { name: uz.copy.retry }));
    expect(requestBody(mock, 1)).toEqual(requestBody(mock, 0));
    await screen.findByRole("heading", { name: uz.questions.payment_month });
    expect(messageBox()).toHaveValue("");
  });

  it("resets a 409 session and starts a new case with the retained message", async () => {
    const current = guideTurn("wages_uz_latn");
    const mock = mockResponses(current, json(resetFixture(), 409), guideTurn("chooser"));
    openGuide();
    typeAndSend("Boshlang‘ich.");
    await screen.findByRole("heading", { name: uz.questions.payment_month });
    typeAndSend("Qayta yuboriladigan yozuv.");
    expect(await screen.findByRole("alert")).toHaveTextContent(uz.copy.sessionReset);
    expect(messageBox()).toHaveValue("Qayta yuboriladigan yozuv.");
    expect(requestBody(mock, 1).state_token).toBe(current.state_token);
    fireEvent.click(screen.getByRole("button", { name: uz.copy.send }));
    expect(requestBody(mock, 2)).toEqual({
      message: "Qayta yuboriladigan yozuv.", answer_locale: "uz_latn", state_token: null, actions: [{ type: "start_new_case" }],
    });
    await screen.findByRole("heading", { name: uz.questions.journey });
  });

  it("shows a generic 422 and keeps the message", async () => {
    mockResponses(json({ error: { code: "invalid_request", detail: "private detail" } }, 422));
    openGuide();
    typeAndSend("Qayta tekshiriladigan matn.");
    expect(await screen.findByRole("alert")).toHaveTextContent(uz.copy.invalid);
    expect(screen.queryByText("private detail")).not.toBeInTheDocument();
    expect(messageBox()).toHaveValue("Qayta tekshiriladigan matn.");
  });

  it("blocks retries before the 429 Retry-After deadline", async () => {
    vi.useFakeTimers();
    const mock = mockResponses(json({}, 429, { "Retry-After": "2" }), guideTurn("wages_uz_latn"));
    openGuide();
    await act(async () => typeAndSend("Navbatdagi matn."));
    const retry = screen.getByRole("button", { name: uz.copy.retry });
    expect(retry).toBeDisabled();
    expect(screen.getByRole("alert")).toHaveTextContent(uz.copy.rateLimited);
    expect(messageBox()).toHaveValue("Navbatdagi matn.");
    fireEvent.click(retry);
    expect(mock).toHaveBeenCalledTimes(1);
    await act(async () => { await vi.advanceTimersByTimeAsync(1999); });
    expect(retry).toBeDisabled();
    await act(async () => { await vi.advanceTimersByTimeAsync(1); });
    expect(retry).toBeEnabled();
    await act(async () => fireEvent.click(retry));
    expect(requestBody(mock, 1)).toEqual(requestBody(mock, 0));
    expect(messageBox()).toHaveValue("");
  });

  it("answers each message in the language it was written in", async () => {
    const mock = mockResponses(guideTurn("wages_uz_cyrl", 4), guideTurn("wages_ru", 4));
    openGuide();
    typeAndSend("Маошим ўтган ой тўланмади.");
    await screen.findByText("ҚОРАЛАМА – юридик маслаҳат эмас");
    expect(requestBody(mock, 0).answer_locale).toBe("uz_cyrl");
    typeAndSend("Мне не заплатили зарплату.");
    await screen.findByText("ЧЕРНОВИК – не юридическая консультация");
    expect(requestBody(mock, 1).answer_locale).toBe("ru");
    // The interface keeps its own language; only the replies follow the writer.
    expect(document.documentElement.lang).toBe("uz-Latn");
  });
});
