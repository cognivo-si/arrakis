import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { expect, it, vi } from "vitest";

it("ships a single-column mobile layout and 44 px control targets", () => {
  const css = readFileSync(resolve("app/guide.css"), "utf8");
  const base = css.split("@media")[0];
  expect(base).toMatch(/\.month-grid\s*\{[^}]*repeat\(3,\s*minmax\(0,\s*1fr\)\)/);
  expect(base).toMatch(/\.button\s*\{[^}]*min-height:\s*2\.75rem/);
  expect(base).toMatch(/select, input, textarea\s*\{[^}]*min-height:\s*2\.75rem/);
});

it("sets the browser security headers for every route and uses the configured API origin", async () => {
  vi.stubEnv("NEXT_PUBLIC_API_BASE_URL", "https://api.example.test:8443");
  const configURL = pathToFileURL(resolve("next.config.mjs")).href;
  const next = await import(/* @vite-ignore */ configURL) as {
    default: {
      poweredByHeader: boolean;
      headers: () => Promise<{ source: string; headers: { key: string; value: string }[] }[]>;
    };
  };
  expect(next.default.poweredByHeader).toBe(false);
  const [rule] = await next.default.headers();
  expect(rule?.source).toBe("/:path*");
  const headers = new Map(rule?.headers.map(({ key, value }) => [key, value]));
  const csp = headers.get("Content-Security-Policy")?.split("; ");
  expect(csp).toEqual(expect.arrayContaining([
    "default-src 'self'", "connect-src 'self' https://api.example.test:8443",
    "img-src 'self'", "style-src 'self'", "frame-ancestors 'none'", "base-uri 'self'", "form-action 'self'",
  ]));
  expect(csp?.find((part) => part.startsWith("script-src "))).not.toContain("'unsafe-eval'");
  expect(headers.get("Referrer-Policy")).toBe("no-referrer");
  expect(headers.get("X-Content-Type-Options")).toBe("nosniff");
  expect(headers.get("Permissions-Policy")).toBe("camera=(), microphone=(), geolocation=()");
});

it("fails production configuration without an explicit API origin", () => {
  const env: NodeJS.ProcessEnv = { ...process.env, NODE_ENV: "production" };
  delete env.NEXT_PUBLIC_API_BASE_URL;
  const args = ["--input-type=module", "-e", 'await import("./next.config.mjs")'];
  const missing = spawnSync(process.execPath, args, { env, encoding: "utf8" });
  expect(missing.status).not.toBe(0);
  expect(missing.stderr).toContain("NEXT_PUBLIC_API_BASE_URL is required for production builds");

  const configured = spawnSync(process.execPath, args, {
    env: { ...env, NEXT_PUBLIC_API_BASE_URL: "http://localhost:8080" }, encoding: "utf8",
  });
  expect(configured.status).toBe(0);
});

it("rejects a general-only build without general answers", () => {
  const args = ["--input-type=module", "-e", 'await import("./next.config.mjs")'];
  const run = (extra: Record<string, string>) => spawnSync(process.execPath, args, {
    env: { ...process.env, NEXT_PUBLIC_API_BASE_URL: "http://localhost:8080", ...extra }, encoding: "utf8",
  });
  const broken = run({ GUIDED_ANSWERS: "false", GENERAL_ANSWERS: "false" });
  expect(broken.status).not.toBe(0);
  expect(broken.stderr).toContain("GUIDED_ANSWERS=false requires GENERAL_ANSWERS=true");
  expect(run({ GUIDED_ANSWERS: "no" }).stderr).toContain("GUIDED_ANSWERS must be true or false");
  expect(run({ GUIDED_ANSWERS: "false", GENERAL_ANSWERS: "true" }).status).toBe(0);
});
