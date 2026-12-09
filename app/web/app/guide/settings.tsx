import { useEffect, useRef, useState, type KeyboardEvent as ReactKeyboardEvent, type ReactNode, type Ref } from "react";
import { htmlLanguage, locales, member, type Locale } from "../../lib/api";
import { languageNames, type Dictionary } from "../../lib/locale";
import type { SignInMethod } from "../../lib/session";
import { ChevronIcon, CloseIcon, GoogleMark, LockIcon, MailIcon, PersonIcon, SettingsIcon, SignOutIcon } from "../landing/icons";

export interface Account {
  email: string;
  name: string;
  /** How this account can sign in; absent means unknown. */
  methods?: SignInMethod[];
}

export function initials(name: string) {
  return name.split(/\s+/).filter(Boolean).slice(0, 2).map((part) => Array.from(part)[0]?.toUpperCase() ?? "").join("") || "?";
}

// The profile button at the foot of the sidebar opens a small menu, as in other chat apps.
export function AccountMenu({ account, dictionary, buttonRef, onSettings, onSignOut }: {
  account: Account | null;
  dictionary: Dictionary;
  buttonRef: Ref<HTMLButtonElement>;
  onSettings: () => void;
  onSignOut?: () => void;
}) {
  const { copy } = dictionary;
  const [open, setOpen] = useState(false);
  const menu = useRef<HTMLDivElement>(null);
  const name = account ? account.name || account.email : copy.settings;

  useEffect(() => {
    if (!open) return;
    menu.current?.querySelector<HTMLButtonElement>("[role=menuitem]")?.focus();
    function dismiss(event: PointerEvent | KeyboardEvent) {
      if (event instanceof KeyboardEvent ? event.key === "Escape" : !menu.current?.parentElement?.contains(event.target as Node)) {
        setOpen(false);
      }
    }
    document.addEventListener("pointerdown", dismiss);
    document.addEventListener("keydown", dismiss);
    return () => {
      document.removeEventListener("pointerdown", dismiss);
      document.removeEventListener("keydown", dismiss);
    };
  }, [open]);

  function choose(action: () => void) {
    setOpen(false);
    action();
  }

  return (
    <div className="account-menu">
      {/* Phones show only the initials, so the name is also the button's label. */}
      <button ref={buttonRef} type="button" className="profile" aria-label={name} aria-haspopup={account ? "menu" : "dialog"}
        aria-expanded={account ? open : undefined} onClick={() => account ? setOpen((value) => !value) : onSettings()}>
        {account ? <span className="avatar" aria-hidden="true">{initials(name)}</span> : <SettingsIcon width="20" height="20" />}
        <span className="profile-text">
          <span className="account-name">{name}</span>
          {account?.name && <span className="account-email">{account.email}</span>}
        </span>
      </button>
      {open && (
        <div className="menu" role="menu" aria-label={name} ref={menu}>
          <button type="button" role="menuitem" onClick={() => choose(onSettings)}>
            <SettingsIcon width="18" height="18" />{copy.settings}
          </button>
          {onSignOut && (
            <button type="button" role="menuitem" onClick={() => choose(onSignOut)}>
              <SignOutIcon width="18" height="18" />{copy.signOut}
            </button>
          )}
        </div>
      )}
    </div>
  );
}

type Tab = "general" | "account" | "privacy";

function Row({ id, title, hint, children }: { id: string; title: string; hint?: string; children?: ReactNode }) {
  return (
    <div className="settings-row">
      <div className="settings-label">
        <h3 id={id}>{title}</h3>
        {hint && <p>{hint}</p>}
      </div>
      {children && <div className="settings-control">{children}</div>}
    </div>
  );
}

// Settings in the familiar two-pane layout: sections on the left, one row per setting on the right.
export function SettingsDialog({ account, dictionary, locale, onLocale, onSignOut, onClose }: {
  account: Account | null;
  dictionary: Dictionary;
  locale: Locale;
  onLocale: (locale: Locale) => void;
  onSignOut?: () => void;
  onClose: () => void;
}) {
  const { copy } = dictionary;
  const closeButton = useRef<HTMLButtonElement>(null);
  const tabs: Tab[] = account ? ["general", "account", "privacy"] : ["general", "privacy"];
  const [tab, setTab] = useState<Tab>("general");
  const labels: Record<Tab, string> = { general: copy.general, account: copy.account, privacy: copy.privacy };
  const icons: Record<Tab, typeof SettingsIcon> = { general: SettingsIcon, account: PersonIcon, privacy: LockIcon };

  useEffect(() => {
    closeButton.current?.focus();
    function onKey(event: KeyboardEvent) {
      if (event.key === "Escape") onClose();
    }
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [onClose]);

  // Arrow keys move between sections, as in any tab list.
  function moveTab(event: ReactKeyboardEvent<HTMLDivElement>) {
    const step = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[event.key];
    if (!step) return;
    event.preventDefault();
    const next = tabs[(tabs.indexOf(tab) + step + tabs.length) % tabs.length] ?? "general";
    setTab(next);
    event.currentTarget.querySelector<HTMLButtonElement>(`#settings-tab-${next}`)?.focus();
  }

  return (
    <div className="modal-backdrop" onPointerDown={(event) => { if (event.target === event.currentTarget) onClose(); }}>
      <div className="modal settings" role="dialog" aria-modal="true" aria-labelledby="settings-title">
        <div className="modal-head">
          <h2 id="settings-title">{copy.settings}</h2>
          <button ref={closeButton} type="button" className="icon-button" aria-label={copy.close} onClick={onClose}>
            <CloseIcon width="20" height="20" />
          </button>
        </div>
        <div className="settings-body">
          <div className="settings-tabs" role="tablist" aria-orientation="vertical" aria-label={copy.settings} onKeyDown={moveTab}>
            {tabs.map((item) => {
              const Icon = icons[item];
              return (
                <button key={item} id={`settings-tab-${item}`} type="button" role="tab" aria-selected={item === tab}
                  aria-controls="settings-panel" tabIndex={item === tab ? 0 : -1} onClick={() => setTab(item)}>
                  <Icon width="18" height="18" />{labels[item]}
                </button>
              );
            })}
          </div>
          <div className="settings-panel" id="settings-panel" role="tabpanel" aria-labelledby={`settings-tab-${tab}`}>
            {tab === "general" && (
              <>
                <Row id="settings-language" title={copy.interfaceLanguage} hint={copy.interfaceLanguageHint}>
                  <span className="select">
                    <select aria-labelledby="settings-language" value={locale}
                      onChange={(event) => { if (member(event.target.value, locales)) onLocale(event.target.value); }}>
                      {locales.map((item) => <option key={item} value={item} lang={htmlLanguage[item]}>{languageNames[item]}</option>)}
                    </select>
                    <ChevronIcon width="18" height="18" />
                  </span>
                </Row>
                <Row id="settings-answer" title={copy.answerLanguage} hint={copy.answerLanguageHint}>
                  <span className="settings-value">{copy.answerAuto}</span>
                </Row>
              </>
            )}
            {tab === "account" && account && (
              <>
                <div className="settings-account">
                  <span className="avatar large" aria-hidden="true">{initials(account.name || account.email)}</span>
                  <span className="profile-text">
                    <span className="account-name">{account.name || account.email}</span>
                    {account.name && <span className="account-email">{account.email}</span>}
                  </span>
                </div>
                {account.methods && account.methods.length > 0 && (
                  <Row id="settings-method" title={copy.signInMethod}>
                    <span className="settings-methods">
                      {account.methods.map((method) => method === "google"
                        ? <span key={method} className="settings-value with-mark"><GoogleMark width="16" height="16" />Google</span>
                        : <span key={method} className="settings-value with-mark"><MailIcon width="16" height="16" />{copy.emailMethod}</span>)}
                    </span>
                  </Row>
                )}
                {onSignOut && (
                  <Row id="settings-sign-out" title={copy.signOut}>
                    <button type="button" className="button compact" onClick={onSignOut}>
                      <SignOutIcon width="18" height="18" />{copy.signOut}
                    </button>
                  </Row>
                )}
              </>
            )}
            {tab === "privacy" && (
              <>
                <Row id="settings-conversations" title={copy.conversations} hint={copy.tabOnly} />
                <Row id="settings-stored" title={copy.storedData} hint={copy.storedDataBody} />
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
