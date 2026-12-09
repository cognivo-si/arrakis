const configuredOrigin = process.env.NEXT_PUBLIC_API_BASE_URL;
if (process.env.NODE_ENV === "production" && !configuredOrigin) {
  throw new Error("NEXT_PUBLIC_API_BASE_URL is required for production builds");
}

const api = new URL(configuredOrigin || "http://localhost:8080");
if (!["http:", "https:"].includes(api.protocol) || api.username || api.password ||
    api.pathname !== "/" || api.search || api.hash || !/^(?:[a-z0-9.-]+|\[[a-f0-9:.]+\])$/i.test(api.hostname)) {
  throw new Error("NEXT_PUBLIC_API_BASE_URL must be an HTTP(S) origin");
}

// The API and the web copy share one switch, so the landing never promises answers the API will not give.
const generalAnswers = process.env.GENERAL_ANSWERS || "false";
if (!["true", "false"].includes(generalAnswers)) {
  throw new Error("GENERAL_ANSWERS must be true or false");
}
// GUIDED_ANSWERS=false means every question gets a general answer, as in the API.
const guidedAnswers = process.env.GUIDED_ANSWERS || "true";
if (!["true", "false"].includes(guidedAnswers)) {
  throw new Error("GUIDED_ANSWERS must be true or false");
}
if (guidedAnswers === "false" && generalAnswers !== "true") {
  throw new Error("GUIDED_ANSWERS=false requires GENERAL_ANSWERS=true");
}

const development = process.env.NODE_ENV === "development";
const policy = [
  "default-src 'self'",
  `connect-src 'self' ${api.origin}`,
  // The static App Router emits inline bootstrap scripts. Development also uses eval.
  `script-src 'self' 'unsafe-inline'${development ? " 'unsafe-eval'" : ""}`,
  "img-src 'self'",
  "style-src 'self'",
  "frame-ancestors 'none'",
  "base-uri 'self'",
  "form-action 'self'",
].join("; ");

/** @type {import("next").NextConfig} */
const config = {
  poweredByHeader: false,
  devIndicators: false,
  env: { NEXT_PUBLIC_GENERAL_ANSWERS: generalAnswers, NEXT_PUBLIC_GUIDED_ANSWERS: guidedAnswers },
  turbopack: { root: import.meta.dirname },
  async headers() {
    return [{
      source: "/:path*",
      headers: [
        { key: "Content-Security-Policy", value: policy },
        { key: "Referrer-Policy", value: "no-referrer" },
        { key: "X-Content-Type-Options", value: "nosniff" },
        { key: "Permissions-Policy", value: "camera=(), microphone=(), geolocation=()" },
      ],
    }];
  },
};

export default config;
