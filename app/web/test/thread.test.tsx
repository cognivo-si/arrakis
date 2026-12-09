import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { guideTurn } from "./fixtures";
import { messageBox, mockResponses, openGuide, typeAndSend, uz } from "./guide-helpers";

function threadItems() {
  const thread = document.querySelector("ol.thread");
  return thread ? within(thread as HTMLElement).getAllByRole("listitem").map((item) => item.textContent) : [];
}

describe("conversation thread", () => {
  it("keeps the person's words, button choices and earlier questions in order", async () => {
    mockResponses(guideTurn("wages_uz_latn"), guideTurn("wages_uz_latn", 1), guideTurn("wages_uz_latn", 2), guideTurn("chooser"));
    openGuide();
    typeAndSend("Oktabr oyligimning yarmini oldim.");
    const month = await screen.findByRole("region", { name: uz.questions.payment_month });
    fireEvent.click(within(month).getByRole("button", { name: uz.copy.confirm }));
    await screen.findByRole("heading", { name: uz.questions.payment_year });
    fireEvent.click(screen.getByRole("button", { name: `${uz.copy.confirm} · ${uz.fields.payment_status} · ${uz.values.partial}` }));
    await waitFor(() => expect(threadItems()).toHaveLength(5));

    expect(threadItems()).toEqual([
      `${uz.copy.you}: Oktabr oyligimning yarmini oldim.`,
      `Huquqim AI: ${uz.questions.payment_month}`,
      `${uz.copy.you}: ${uz.copy.confirm}: ${uz.fields.payment_month} · ${uz.months[9]}`,
      // The year question came back unchanged with the next turn, so it appears once.
      `Huquqim AI: ${uz.questions.payment_year}`,
      `${uz.copy.you}: ${uz.copy.confirm}: ${uz.fields.payment_status} · ${uz.values.partial}`,
    ]);
    // Earlier questions are text, not headings, so only the live question is a heading.
    expect(screen.getAllByRole("heading", { name: uz.questions.payment_year })).toHaveLength(1);

    fireEvent.click(screen.getByRole("button", { name: uz.copy.newCase }));
    await screen.findByRole("heading", { name: uz.copy.emptyTitle });
    expect(threadItems()).toEqual([]);
  });

  it("sends on Enter and keeps Shift+Enter for a new line", async () => {
    const mock = mockResponses(guideTurn("wages_uz_latn"));
    openGuide();
    fireEvent.change(messageBox(), { target: { value: "Oktabr oyligimning yarmini oldim." } });
    fireEvent.keyDown(messageBox(), { key: "Enter", shiftKey: true });
    expect(mock).not.toHaveBeenCalled();
    fireEvent.keyDown(messageBox(), { key: "Enter" });
    await screen.findByRole("region", { name: uz.questions.payment_month });
    expect(mock).toHaveBeenCalledTimes(1);
  });
});
