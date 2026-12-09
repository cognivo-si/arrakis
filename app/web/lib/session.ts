import { apiBase, retryTime, type Locale } from "./api";

export const signInModes = ["required", "optional", "off"] as const;
export type SignInMode = (typeof signInModes)[number];
export const signInMethods = ["google", "email"] as const;
export type SignInMethod = (typeof signInMethods)[number];

export interface User {
  email: string;
  name: string;
  /** How this account can sign in. */
  methods: SignInMethod[];
}

export interface Me {
  sign_in: SignInMode;
  /** The ways in this deployment offers. */
  methods: SignInMethod[];
  user: User | null;
}

function text(value: unknown, max: number): value is string {
  return typeof value === "string" && value.length <= max;
}

function methodList(value: unknown): value is SignInMethod[] {
  return Array.isArray(value) && value.length <= signInMethods.length &&
    value.every((item, index) => signInMethods.some((method) => method === item) && value.indexOf(item) === index);
}

export function isUser(value: unknown): value is User {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const user = value as Record<string, unknown>;
  return Object.keys(user).length === 3 && text(user.email, 320) && user.email.length > 0 && text(user.name, 200) &&
    methodList(user.methods);
}

export function isMe(value: unknown): value is Me {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const body = value as Record<string, unknown>;
  if (Object.keys(body).length !== 3 || !signInModes.some((mode) => mode === body.sign_in) || !methodList(body.methods)) return false;
  return body.user === null || isUser(body.user);
}

/** The API's Google sign-in entry; a top-level navigation, never a fetch. */
export const signInURL = new URL("/v1/auth/google/start", apiBase).href;

export async function loadMe(signal: AbortSignal): Promise<Me | null> {
  try {
    const response = await fetch(new URL("/v1/me", apiBase).href, { credentials: "include", cache: "no-store", signal });
    const value: unknown = response.ok ? await response.json() : undefined;
    return isMe(value) ? value : null;
  } catch {
    return null;
  }
}

export async function signOut(): Promise<boolean> {
  try {
    const response = await fetch(new URL("/v1/auth/logout", apiBase).href, { method: "POST", credentials: "include", cache: "no-store" });
    return response.status === 204;
  } catch {
    return false;
  }
}

export type EmailResult =
  | { kind: "signedIn"; user: User }
  | { kind: "codeSent" }
  | { kind: "rateLimited"; retryAt: number }
  | { kind: "wrongCredentials" | "wrongCode" | "codeExpired" | "invalid" | "unavailable" };


export type EmailRoute = "sign-up" | "verify" | "sign-in" | "reset" | "reset/confirm";

export interface EmailBody {
  email: string;
  name?: string;
  password?: string;
  code?: string;
  locale?: Locale;
}

type Rejection = "wrongCredentials" | "wrongCode" | "codeExpired";

const failures: Record<string, Rejection> = {
  invalid_credentials: "wrongCredentials", invalid_code: "wrongCode", code_expired: "codeExpired",
};

/** Calls one email sign-in step. The body goes only in the JSON payload, never in the URL. */
export async function emailStep(route: EmailRoute, body: EmailBody): Promise<EmailResult> {
  let response: Response;
  try {
    response = await fetch(new URL(`/v1/auth/email/${route}`, apiBase).href, {
      method: "POST", credentials: "include", cache: "no-store",
      headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
  } catch {
    return { kind: "unavailable" };
  }
  if (response.status === 202) return { kind: "codeSent" };
  if (response.status === 429) return { kind: "rateLimited", retryAt: retryTime(response.headers.get("Retry-After")) };
  if (response.status === 503) return { kind: "unavailable" };
  const value: unknown = await response.json().catch(() => undefined);
  if (response.ok) {
    const user = typeof value === "object" && value !== null ? (value as { user?: unknown }).user : undefined;
    return isUser(user) ? { kind: "signedIn", user } : { kind: "invalid" };
  }
  const code = typeof value === "object" && value !== null ? (value as { error?: { code?: unknown } }).error?.code : undefined;
  return { kind: typeof code === "string" && Object.hasOwn(failures, code) ? failures[code] ?? "invalid" : "invalid" };
}
