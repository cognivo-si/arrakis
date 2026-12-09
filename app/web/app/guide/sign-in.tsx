"use client";

import { useEffect, useLayoutEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import type { Locale } from "../../lib/api";
import type { Dictionary } from "../../lib/locale";
import { emailStep, signInURL, type EmailBody, type EmailResult, type EmailRoute, type SignInMethod, type User } from "../../lib/session";
import { BackIcon, EyeIcon, EyeOffIcon, GoogleMark } from "../landing/icons";

type Step = "signIn" | "signUp" | "verify" | "reset" | "resetConfirm";
type Failure = Exclude<EmailResult["kind"], "signedIn" | "codeSent">;

const resendSeconds = 60;

function fill(template: string, values: Record<string, string | number>) {
  return template.replace(/\{(\w+)\}/g, (match, key: string) => (key in values ? String(values[key]) : match));
}

function Field({ id, label, hint, children }: { id: string; label: string; hint?: string; children: ReactNode }) {
  return (
    <div className="auth-field">
      <label htmlFor={id}>{label}</label>
      {children}
      {hint && <p id={`${id}-hint`} className="auth-hint">{hint}</p>}
    </div>
  );
}

function PasswordInput({ id, value, onChange, autoComplete, label, hint }: {
  id: string; value: string; onChange: (value: string) => void; autoComplete: "current-password" | "new-password";
  label: string; hint?: string;
}) {
  const [shown, setShown] = useState(false);
  return (
    <div className="password-input">
      <input id={id} type={shown ? "text" : "password"} value={value} onChange={(event) => onChange(event.target.value)}
        autoComplete={autoComplete} required minLength={autoComplete === "new-password" ? 8 : undefined} maxLength={128}
        aria-describedby={hint ? `${id}-hint` : undefined} />
      <button type="button" className="reveal" aria-label={label} aria-pressed={shown} onClick={() => setShown(!shown)}>
        {shown ? <EyeOffIcon width="20" height="20" /> : <EyeIcon width="20" height="20" />}
      </button>
    </div>
  );
}

// The sign-in card: Google and email side by side, then the emailed code on its own step.
export function SignInPanel({ locale, dictionary, methods, notice, onSignedIn }: {
  locale: Locale;
  dictionary: Dictionary;
  methods: SignInMethod[];
  /** What happened on the way back from Google, if anything. */
  notice: "failed" | "blocked" | null;
  onSignedIn: (user: User) => void;
}) {
  const { auth, copy } = dictionary;
  const google = methods.includes("google");
  const email = methods.includes("email");
  const [step, setStep] = useState<Step>("signIn");
  const [address, setAddress] = useState("");
  const [name, setName] = useState("");
  const [password, setPassword] = useState("");
  const [code, setCode] = useState("");
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<Failure | null>(null);
  const [sentAt, setSentAt] = useState(0);
  const [now, setNow] = useState(() => Date.now());
  const titleRef = useRef<HTMLHeadingElement>(null);
  const firstStep = useRef(true);
  // The sign-up password is kept only to resend the code; it never leaves this component otherwise.
  const pendingPassword = useRef("");

  // Each new step is announced by moving focus to its heading.
  useLayoutEffect(() => {
    if (firstStep.current) {
      firstStep.current = false;
      return;
    }
    titleRef.current?.focus();
  }, [step]);

  const waiting = Math.max(0, resendSeconds - Math.floor((now - sentAt) / 1000));
  useEffect(() => {
    if (waiting <= 0) return;
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [waiting]);

  function go(next: Step) {
    setFailure(null);
    setStep(next);
  }

  async function call(route: EmailRoute, body: EmailBody, onCodeSent?: () => void) {
    setBusy(true);
    setFailure(null);
    const result = await emailStep(route, body);
    setBusy(false);
    if (result.kind === "signedIn") onSignedIn(result.user);
    else if (result.kind === "codeSent") {
      setSentAt(Date.now());
      setNow(Date.now());
      onCodeSent?.();
    } else setFailure(result.kind);
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy) return;
    const base = { email: address.trim() };
    switch (step) {
      case "signIn":
        void call("sign-in", { ...base, password });
        break;
      case "signUp":
        pendingPassword.current = password;
        void call("sign-up", { ...base, name: name.trim(), password, locale }, () => {
          setPassword("");
          setCode("");
          go("verify");
        });
        break;
      case "verify":
        void call("verify", { ...base, code });
        break;
      case "reset":
        void call("reset", { ...base, locale }, () => {
          setCode("");
          setPassword("");
          go("resetConfirm");
        });
        break;
      case "resetConfirm":
        void call("reset/confirm", { ...base, code, password });
        break;
    }
  }

  // A resend repeats the request that sent the first code; the API ignores it within the minute.
  function resend() {
    if (busy || waiting > 0) return;
    setCode("");
    if (step === "verify") void call("sign-up", { email: address.trim(), name: name.trim(), password: pendingPassword.current, locale });
    else void call("reset", { email: address.trim(), locale });
  }

  const failureText: Record<Failure, string> = {
    wrongCredentials: auth.wrongCredentials, wrongCode: auth.wrongCode, codeExpired: auth.codeExpired,
    invalid: auth.invalid, unavailable: copy.unavailable, rateLimited: copy.rateLimited,
  };
  const entry = step === "signIn" || step === "signUp";
  const titles: Record<Step, string> = {
    signIn: auth.signInTitle, signUp: auth.signUpTitle, verify: auth.verifyTitle, reset: auth.resetTitle, resetConfirm: auth.resetTitle,
  };
  const leads: Record<Step, string> = {
    signIn: auth.lead, signUp: auth.lead, verify: fill(auth.codeSentTo, { email: address.trim() }),
    reset: auth.resetLead, resetConfirm: fill(auth.resetSentTo, { email: address.trim() }),
  };
  const submitLabels: Record<Step, string> = {
    signIn: auth.submitSignIn, signUp: auth.submitSignUp, verify: auth.verify, reset: auth.sendCode, resetConfirm: auth.savePassword,
  };
  const codeField = (
    <Field id="auth-code" label={auth.code}>
      <input id="auth-code" className="code-input" value={code} required inputMode="numeric" autoComplete="one-time-code"
        pattern="[0-9]{6}" maxLength={6} onChange={(event) => setCode(event.target.value.replace(/\D/g, "").slice(0, 6))} />
    </Field>
  );

  return (
    <section className="auth-card" aria-labelledby="auth-title">
      {!entry && (
        <button type="button" className="auth-back" onClick={() => go(step === "resetConfirm" ? "reset" : step === "reset" ? "signIn" : "signUp")}>
          <BackIcon width="18" height="18" />{auth.back}
        </button>
      )}
      <div className="auth-head">
        <h1 id="auth-title" ref={titleRef} tabIndex={-1}>{titles[step]}</h1>
        <p>{leads[step]}</p>
      </div>

      {notice && entry && <p className="auth-notice" role="alert">{notice === "failed" ? copy.signInFailed : copy.signInBlocked}</p>}
      {failure && <p className="auth-notice" role="alert">{failureText[failure]}</p>}

      {entry && google && (
        <a className="auth-google" href={signInURL}>
          <GoogleMark width="20" height="20" />
          <span>{auth.continueGoogle}</span>
        </a>
      )}
      {entry && google && email && <p className="auth-or"><span>{auth.or}</span></p>}

      {(email || !entry) && (
        <form className="auth-form" onSubmit={submit} aria-busy={busy}>
          {step === "signUp" && (
            <Field id="auth-name" label={auth.name}>
              <input id="auth-name" value={name} onChange={(event) => setName(event.target.value)} autoComplete="name" required maxLength={100} />
            </Field>
          )}
          {(entry || step === "reset") && (
            <Field id="auth-email" label={auth.email}>
              <input id="auth-email" type="email" value={address} onChange={(event) => setAddress(event.target.value)}
                autoComplete="email" inputMode="email" spellCheck={false} required maxLength={254} />
            </Field>
          )}
          {(step === "verify" || step === "resetConfirm") && codeField}
          {(entry || step === "resetConfirm") && (
            <Field id="auth-password" label={step === "resetConfirm" ? auth.newPassword : auth.password}
              hint={step === "signIn" ? undefined : auth.passwordHint}>
              <PasswordInput id="auth-password" value={password} onChange={setPassword} label={auth.showPassword}
                autoComplete={step === "signIn" ? "current-password" : "new-password"} hint={step === "signIn" ? undefined : auth.passwordHint} />
            </Field>
          )}
          {step === "signIn" && (
            <button type="button" className="auth-link forgot" onClick={() => go("reset")}>{auth.forgot}</button>
          )}
          <button type="submit" className="auth-submit" disabled={busy}>{busy ? auth.working : submitLabels[step]}</button>
          {entry && (
            <p className="auth-switch">
              {step === "signIn" ? auth.noAccount : auth.haveAccount}{" "}
              <button type="button" className="auth-link" onClick={() => go(step === "signIn" ? "signUp" : "signIn")}>
                {step === "signIn" ? auth.toSignUp : auth.toSignIn}
              </button>
            </p>
          )}
          {(step === "verify" || step === "resetConfirm") && (
            <div className="auth-resend">
              {waiting > 0
                ? <p role="status">{fill(auth.resendIn, { seconds: waiting })}</p>
                : <button type="button" className="auth-link" onClick={resend} disabled={busy}>{auth.resend}</button>}
              {step === "verify" && <p className="auth-hint">{auth.codeMissing}</p>}
            </div>
          )}
        </form>
      )}
    </section>
  );
}
