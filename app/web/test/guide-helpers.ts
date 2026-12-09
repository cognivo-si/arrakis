import { fireEvent, render, screen } from "@testing-library/react";
import { createElement } from "react";
import { vi } from "vitest";
import Guide from "../app/guide/guide";
import type { GuideRequest } from "../lib/api";
import { dictionaries } from "../lib/locale";

export const uz = dictionaries.uz_latn;

export function json(body: unknown, status = 200, headers: HeadersInit = {}): Response {
  return new Response(JSON.stringify(body), { status, headers });
}

export function mockResponses(...bodies: unknown[]) {
  const mock = vi.fn<typeof fetch>().mockRejectedValue(new Error("unexpected fetch"));
  for (const body of bodies) mock.mockResolvedValueOnce(body instanceof Response ? body : json(body));
  vi.stubGlobal("fetch", mock);
  return mock;
}

export function requestBody(mock: ReturnType<typeof mockResponses>, call = mock.mock.calls.length - 1): GuideRequest {
  const body = mock.mock.calls[call]?.[1]?.body;
  if (typeof body !== "string") throw new Error("Expected a JSON request");
  return JSON.parse(body) as GuideRequest;
}

export function openGuide() { return render(createElement(Guide)); }
export function messageBox() { return screen.getByRole("textbox", { name: uz.copy.message }); }
export function typeAndSend(message: string) {
  fireEvent.change(messageBox(), { target: { value: message } });
  fireEvent.click(screen.getByRole("button", { name: uz.copy.send }));
}

export function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((accept) => { resolve = accept; });
  return { promise, resolve };
}
