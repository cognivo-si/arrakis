import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { createElement } from "react";
import { describe, expect, it, vi } from "vitest";
import GuideGate from "../app/guide/gate";
import { isMe, signInURL } from "../lib/session";
import { json, mockResponses, openGuide, typeAndSend, uz } from "./guide-helpers";

const person = { email: "person@example.invalid", name: "Test Person", methods: ["google"] };
const signedIn = { sign_in: "required", methods: ["google", "email"], user: person };
const signedOut = { sign_in: "required", methods: ["google", "email"], user: null };

function openGate() {
  const navigate = vi.fn<(url: string) => void>();
  render(createElement(GuideGate, { navigate }));
  return navigate;
}

describe("sign-in gate", () => {
  it("shows the sign-in page with Google and email instead of leaving for Google", async () => {
    mockResponses(signedOut);
    const navigate = openGate();
    expect(await screen.findByRole("heading", { level: 1, name: uz.auth.signInTitle })).toBeVisible();
    expect(screen.getByRole("link", { name: uz.auth.continueGoogle })).toHaveAttribute("href", signInURL);
    expect(signInURL).toBe("http://localhost:8080/v1/auth/google/start");
    expect(screen.getByLabelText(uz.auth.email)).toBeVisible();
    expect(screen.queryByRole("textbox", { name: uz.copy.message })).not.toBeInTheDocument();
    expect(navigate).not.toHaveBeenCalled();
  });

  it("offers only Google when email sign-in is off", async () => {
    mockResponses({ ...signedOut, methods: ["google"] });
    openGate();
    expect(await screen.findByRole("link", { name: uz.auth.continueGoogle })).toBeVisible();
    expect(screen.queryByLabelText(uz.auth.email)).not.toBeInTheDocument();
    expect(screen.queryByText(uz.auth.or)).not.toBeInTheDocument();
  });

  it("stays on the page after a failed Google sign-in and offers to try again", async () => {
    window.history.replaceState(null, "", "/guide?sign_in=failed");
    mockResponses(signedOut);
    const navigate = openGate();
    expect(await screen.findByRole("alert")).toHaveTextContent(uz.copy.signInFailed);
    expect(screen.getByRole("link", { name: uz.auth.continueGoogle })).toHaveAttribute("href", signInURL);
    expect(navigate).not.toHaveBeenCalled();
    expect(window.location.search).toBe("");
  });

  it("explains instead of looping when a successful Google sign-in left no session", async () => {
    window.history.replaceState(null, "", "/guide?sign_in=ok");
    mockResponses(signedOut);
    openGate();
    expect(await screen.findByRole("alert")).toHaveTextContent(uz.copy.signInBlocked);
    expect(window.location.search).toBe("");
  });

  it("opens the guide after a successful sign-in", async () => {
    window.history.replaceState(null, "", "/guide?sign_in=ok");
    mockResponses(signedIn);
    const navigate = openGate();
    expect(await screen.findByText("Test Person")).toBeVisible();
    expect(screen.getByRole("textbox", { name: uz.copy.message })).toBeVisible();
    expect(navigate).not.toHaveBeenCalled();
    expect(window.location.search).toBe("");
  });

  it("shows the signed-in person and signs out with the API", async () => {
    const mock = mockResponses(signedIn, new Response(null, { status: 204 }));
    const navigate = openGate();
    expect(await screen.findByText("Test Person")).toBeVisible();
    expect(mock.mock.calls[0]?.[0]).toBe("http://localhost:8080/v1/me");
    expect(mock.mock.calls[0]?.[1]).toMatchObject({ credentials: "include" });
    fireEvent.click(screen.getByRole("button", { name: /Test Person/ }));
    await act(async () => fireEvent.click(screen.getByRole("menuitem", { name: uz.copy.signOut })));
    expect(mock.mock.calls[1]?.[0]).toBe("http://localhost:8080/v1/auth/logout");
    expect(mock.mock.calls[1]?.[1]).toMatchObject({ method: "POST", credentials: "include" });
    expect(navigate).toHaveBeenCalledWith("/");
  });

  it.each([
    ["sign-in is off", json({ sign_in: "off", methods: [], user: null })],
    ["the API is unreachable", new Response("down", { status: 503 })],
  ])("opens the guide when %s", async (_, response) => {
    mockResponses(response);
    const navigate = openGate();
    expect(await screen.findByRole("textbox", { name: uz.copy.message })).toBeVisible();
    expect(screen.queryByRole("button", { name: uz.copy.signOut })).not.toBeInTheDocument();
    expect(navigate).not.toHaveBeenCalled();
  });

  it("asks to sign in again when the guide's session has expired", async () => {
    mockResponses(json({ request_id: "8775de2b-6817-41e5-8547-b4fb2b96a730", error: { code: "sign_in_required" } }, 401));
    openGuide();
    typeAndSend("Oktabr oyligimning yarmini oldim.");
    expect(await screen.findByRole("alert")).toHaveTextContent(uz.copy.signInRequired);
    expect(screen.getByRole("link", { name: uz.copy.signIn })).toHaveAttribute("href", "/guide");
  });

  it("accepts only the documented /v1/me shape", () => {
    expect(isMe(signedIn)).toBe(true);
    expect(isMe(signedOut)).toBe(true);
    expect(isMe({ ...signedIn, extra: true })).toBe(false);
    expect(isMe({ ...signedOut, methods: ["sms"] })).toBe(false);
    expect(isMe({ ...signedOut, methods: ["email", "email"] })).toBe(false);
    expect(isMe({ sign_in: "required", user: null })).toBe(false);
    expect(isMe({ ...signedOut, sign_in: "maybe" })).toBe(false);
    expect(isMe({ ...signedOut, user: { email: "", name: "", methods: [] } })).toBe(false);
    expect(isMe({ ...signedOut, user: { ...person, id: "1" } })).toBe(false);
  });

  it("checks the session before showing anything", async () => {
    mockResponses(signedOut);
    openGate();
    expect(screen.getByRole("status")).toHaveTextContent(uz.copy.checkingSignIn);
    await waitFor(() => expect(screen.queryByText(uz.copy.checkingSignIn)).not.toBeInTheDocument());
  });
});
