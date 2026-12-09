import { act, fireEvent, render, screen } from "@testing-library/react";
import { createElement } from "react";
import { describe, expect, it, vi } from "vitest";
import GuideGate from "../app/guide/gate";
import { emailStep } from "../lib/session";
import { json, mockResponses, uz } from "./guide-helpers";

const signedOut = { sign_in: "required", methods: ["google", "email"], user: null };
const user = { email: "person@example.invalid", name: "Test Person", methods: ["email"] };
const password = "correct horse battery";

function body(mock: ReturnType<typeof mockResponses>, call: number) {
  const raw = mock.mock.calls[call]?.[1]?.body;
  if (typeof raw !== "string") throw new Error("Expected a JSON request");
  return JSON.parse(raw) as Record<string, string>;
}

function url(mock: ReturnType<typeof mockResponses>, call: number) {
  return String(mock.mock.calls[call]?.[0]);
}

async function openSignIn(...responses: unknown[]) {
  const mock = mockResponses(signedOut, ...responses);
  render(createElement(GuideGate, { navigate: vi.fn() }));
  await screen.findByRole("heading", { level: 1, name: uz.auth.signInTitle });
  return mock;
}

function type(label: string, value: string) {
  fireEvent.change(screen.getByLabelText(label), { target: { value } });
}

async function submit(name: string) {
  await act(async () => fireEvent.click(screen.getByRole("button", { name })));
}

describe("email sign-in", () => {
  it("signs in with email and password and opens the guide", async () => {
    const mock = await openSignIn(json({ user }));
    type(uz.auth.email, " person@example.invalid ");
    type(uz.auth.password, password);
    await submit(uz.auth.submitSignIn);
    expect(url(mock, 1)).toBe("http://localhost:8080/v1/auth/email/sign-in");
    expect(mock.mock.calls[1]?.[1]).toMatchObject({ method: "POST", credentials: "include" });
    expect(body(mock, 1)).toEqual({ email: "person@example.invalid", password });
    expect(await screen.findByRole("textbox", { name: uz.copy.message })).toBeVisible();
    expect(screen.getByText("Test Person")).toBeVisible();
  });

  it("names a wrong password without saying which part was wrong", async () => {
    await openSignIn(json({ request_id: "x", error: { code: "invalid_credentials" } }, 401));
    type(uz.auth.email, "person@example.invalid");
    type(uz.auth.password, "wrong password");
    await submit(uz.auth.submitSignIn);
    expect(await screen.findByRole("alert")).toHaveTextContent(uz.auth.wrongCredentials);
    expect(screen.getByLabelText(uz.auth.email)).toHaveValue("person@example.invalid");
  });

  it("shows and hides the password", async () => {
    await openSignIn();
    const field = screen.getByLabelText(uz.auth.password);
    expect(field).toHaveAttribute("type", "password");
    expect(field).toHaveAttribute("autocomplete", "current-password");
    fireEvent.click(screen.getByRole("button", { name: uz.auth.showPassword }));
    expect(field).toHaveAttribute("type", "text");
    expect(screen.getByRole("button", { name: uz.auth.showPassword })).toHaveAttribute("aria-pressed", "true");
  });

  it("creates an account with a code sent by email", async () => {
    const mock = await openSignIn(new Response(null, { status: 202 }), json({ user }));
    fireEvent.click(screen.getByRole("button", { name: uz.auth.toSignUp }));
    expect(screen.getByRole("heading", { level: 1, name: uz.auth.signUpTitle })).toHaveFocus();
    type(uz.auth.name, "Test Person");
    type(uz.auth.email, "person@example.invalid");
    type(uz.auth.password, password);
    expect(screen.getByLabelText(uz.auth.password)).toHaveAttribute("autocomplete", "new-password");
    await submit(uz.auth.submitSignUp);
    expect(url(mock, 1)).toBe("http://localhost:8080/v1/auth/email/sign-up");
    expect(body(mock, 1)).toEqual({ email: "person@example.invalid", name: "Test Person", password, locale: "uz_latn" });

    expect(screen.getByRole("heading", { level: 1, name: uz.auth.verifyTitle })).toHaveFocus();
    expect(screen.getByText(uz.auth.codeSentTo.replace("{email}", "person@example.invalid"))).toBeVisible();
    expect(screen.getByRole("status")).toHaveTextContent(uz.auth.resendIn.replace("{seconds}", "60"));
    const code = screen.getByLabelText(uz.auth.code);
    expect(code).toHaveAttribute("autocomplete", "one-time-code");
    fireEvent.change(code, { target: { value: "12 34-56x9" } });
    expect(code).toHaveValue("123456");
    await submit(uz.auth.verify);
    expect(url(mock, 2)).toBe("http://localhost:8080/v1/auth/email/verify");
    expect(body(mock, 2)).toEqual({ email: "person@example.invalid", code: "123456" });
    expect(await screen.findByRole("textbox", { name: uz.copy.message })).toBeVisible();
  });

  it("says when a code is wrong and when it is used up", async () => {
    await openSignIn(new Response(null, { status: 202 }),
      json({ request_id: "x", error: { code: "invalid_code" } }, 401), json({ request_id: "x", error: { code: "code_expired" } }, 410));
    fireEvent.click(screen.getByRole("button", { name: uz.auth.toSignUp }));
    type(uz.auth.name, "Test Person");
    type(uz.auth.email, "person@example.invalid");
    type(uz.auth.password, password);
    await submit(uz.auth.submitSignUp);
    type(uz.auth.code, "000000");
    await submit(uz.auth.verify);
    expect(await screen.findByRole("alert")).toHaveTextContent(uz.auth.wrongCode);
    await submit(uz.auth.verify);
    expect(await screen.findByRole("alert")).toHaveTextContent(uz.auth.codeExpired);
  });

  it("resets a forgotten password with an emailed code", async () => {
    const mock = await openSignIn(new Response(null, { status: 202 }), json({ user }));
    type(uz.auth.email, "person@example.invalid");
    fireEvent.click(screen.getByRole("button", { name: uz.auth.forgot }));
    expect(screen.getByRole("heading", { level: 1, name: uz.auth.resetTitle })).toHaveFocus();
    expect(screen.getByLabelText(uz.auth.email)).toHaveValue("person@example.invalid");
    await submit(uz.auth.sendCode);
    expect(url(mock, 1)).toBe("http://localhost:8080/v1/auth/email/reset");
    expect(body(mock, 1)).toEqual({ email: "person@example.invalid", locale: "uz_latn" });
    expect(screen.getByText(uz.auth.resetSentTo.replace("{email}", "person@example.invalid"))).toBeVisible();
    type(uz.auth.code, "654321");
    type(uz.auth.newPassword, "a brand new password");
    await submit(uz.auth.savePassword);
    expect(url(mock, 2)).toBe("http://localhost:8080/v1/auth/email/reset/confirm");
    expect(body(mock, 2)).toEqual({ email: "person@example.invalid", code: "654321", password: "a brand new password" });
    expect(await screen.findByRole("textbox", { name: uz.copy.message })).toBeVisible();
  });

  it("goes back from the code step to the form", async () => {
    await openSignIn(new Response(null, { status: 202 }));
    type(uz.auth.email, "person@example.invalid");
    fireEvent.click(screen.getByRole("button", { name: uz.auth.forgot }));
    await submit(uz.auth.sendCode);
    fireEvent.click(screen.getByRole("button", { name: uz.auth.back }));
    expect(screen.getByRole("heading", { level: 1, name: uz.auth.resetTitle })).toHaveFocus();
    fireEvent.click(screen.getByRole("button", { name: uz.auth.back }));
    expect(screen.getByRole("heading", { level: 1, name: uz.auth.signInTitle })).toHaveFocus();
  });
});

describe("email step client", () => {
  it.each([
    [new Response(null, { status: 202 }), "codeSent"],
    [json({ request_id: "x", error: { code: "rate_limited" } }, 429, { "Retry-After": "12" }), "rateLimited"],
    [new Response("down", { status: 503 }), "unavailable"],
    [json({ request_id: "x", error: { code: "constructor" } }, 401), "invalid"],
    [json({ user: { ...user, id: "leak" } }), "invalid"],
    [json({ request_id: "x", error: { code: "invalid_request" } }, 422), "invalid"],
  ])("maps %#", async (response, kind) => {
    mockResponses(response);
    expect((await emailStep("sign-in", { email: "a@b.c", password })).kind).toBe(kind);
  });

  it("reports a network failure as unavailable", async () => {
    vi.stubGlobal("fetch", vi.fn<typeof fetch>().mockRejectedValue(new TypeError("offline")));
    expect((await emailStep("reset", { email: "a@b.c" })).kind).toBe("unavailable");
  });
});
