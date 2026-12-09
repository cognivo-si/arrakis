import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import Guide from "../app/guide/guide";
import { detectLocale } from "../lib/detect";
import { dictionaries } from "../lib/locale";
import { mockResponses, uz } from "./guide-helpers";

const ru = dictionaries.ru;
const account = { email: "person@example.invalid", name: "Test Person", methods: ["google", "email"] as ("google" | "email")[] };

describe("answer language", () => {
  it.each([
    ["Oktabr oyligimning yarmini oldim.", "uz_latn"],
    ["Ойлигимнинг ярмини олдим, қолганини беришмади.", "uz_cyrl"],
    ["Мне выплатили только половину зарплаты.", "ru"],
    ["2026", "ru"],
  ] as const)("follows how %s is written", (text, locale) => {
    expect(detectLocale(text, "ru")).toBe(locale);
  });
});

describe("profile and settings", () => {
  it("opens settings from the profile menu, changes the interface language and remembers it", async () => {
    mockResponses();
    const signOut = vi.fn();
    render(<Guide account={account} onSignOut={signOut} />);
    const profile = screen.getByRole("button", { name: /Test Person/ });
    expect(profile).toHaveAttribute("aria-haspopup", "menu");
    fireEvent.click(profile);
    const menu = screen.getByRole("menu");
    expect(within(menu).getByRole("menuitem", { name: uz.copy.settings })).toHaveFocus();
    fireEvent.click(within(menu).getByRole("menuitem", { name: uz.copy.settings }));

    const dialog = screen.getByRole("dialog", { name: uz.copy.settings });
    expect(within(dialog).getByRole("button", { name: uz.copy.close })).toHaveFocus();
    const tabs = within(dialog).getAllByRole("tab").map((tab) => tab.textContent);
    expect(tabs).toEqual([uz.copy.general, uz.copy.account, uz.copy.privacy]);
    fireEvent.click(within(dialog).getByRole("tab", { name: uz.copy.account }));
    expect(within(dialog).getByText(account.email)).toBeVisible();
    expect(within(dialog).getByText("Google")).toBeVisible();
    expect(within(dialog).getByText(uz.copy.emailMethod)).toBeVisible();
    fireEvent.keyDown(within(dialog).getByRole("tab", { name: uz.copy.account }), { key: "ArrowDown" });
    expect(within(dialog).getByRole("tab", { name: uz.copy.privacy })).toHaveFocus();
    expect(within(dialog).getByText(uz.copy.tabOnly)).toBeVisible();
    fireEvent.click(within(dialog).getByRole("tab", { name: uz.copy.general }));
    const language = within(dialog).getByRole("combobox", { name: uz.copy.interfaceLanguage });
    expect(language).toHaveValue("uz_latn");
    fireEvent.change(language, { target: { value: "ru" } });
    expect(document.documentElement.lang).toBe("ru");
    expect(screen.getByRole("dialog", { name: ru.copy.settings })).toBeVisible();
    expect(localStorage.getItem("huquqim.interface-locale")).toBe("ru");

    await act(async () => { fireEvent.keyDown(document, { key: "Escape" }); });
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(profile).toHaveFocus();
    expect(screen.getByRole("button", { name: ru.copy.send })).toBeVisible();
  });

  it("starts in the remembered interface language", () => {
    localStorage.setItem("huquqim.interface-locale", "uz_cyrl");
    mockResponses();
    render(<Guide />);
    expect(screen.getByRole("button", { name: dictionaries.uz_cyrl.copy.send })).toBeVisible();
  });
});
