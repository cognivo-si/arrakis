# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Primary: ordinary people in Uzbekistan with a concrete legal problem: a worker whose wages were not paid or only partly paid, or a buyer whose purchase turned out defective. They are mostly on phones, often stressed, and not legal experts. They read Uzbek (Latin or Cyrillic) or Russian.

Secondary (confirmed, lower priority): partners and investors evaluating Cognivo's approach. The landing page speaks to people with a problem first and explains the mechanism for partners further down.

## Product Purpose

Huquqim AI by Cognivo Inc. answers a person's legal question, written in plain language, at one of two levels:

- **Guided** ("Aniq hisob-kitob"): for unpaid wages and defective purchases it turns the description into a structured case, asks one question at a time until the facts are confirmed, and answers with the specific article that applies, quoted verbatim from LexUZ with a link to the official text.
- **General** ("Umumiy huquqiy ma'lumot"): for every other question, retrieval finds candidate articles and a language model writes general information from them. The model may abstain, ask one follow-up, or flag risk; abstain and risk both route to professional help. When no article is found the answer says so and suggests a lawyer.

Success: the person knows where they stand and the concrete next step, or is routed to professional help when the situation is risky (for example, dismissal or a court deadline).

## Positioning

Every answer names its level, and every claim about the product must name the level it is true for.

- Guided answers are decided by reviewed rules stored as data, not by a language model. Facts extracted from the user's words stay "proposed" until the user confirms them.
- General answers are written by a language model from the retrieved articles. They are general information, not a ruling on the person's case.
- On both levels every legal statement must cite an exact passage from the official LexUZ text loaded for that request; a claim whose citation fails verification is dropped. Risky situations escalate to people instead of being answered.

## Operating Context

- Mobile web, often on a small Android phone (360 px wide is the design floor).
- Three locales: `uz_latn` (default), `uz_cyrl`, `ru`. Source quotes stay in their source language.
- The guide works as a short conversation: describe the problem, confirm or correct proposed facts, answer one question at a time ("I don't know" is always allowed), receive an answer card with explanation, sources, assumptions and next step.
- Four outcomes: guide (cited answer), clarify (one question), limited (cannot answer safely), professional help (referral).

## Capabilities and Constraints

- Guided level: two journeys today, unpaid or partially paid wages and defective purchases from a business seller.
- General level: sits behind the `GENERAL_ANSWERS` switch, which gates both the API route and the landing and guide copy that describes it. Its corpus covers six acts captured from LexUZ on 2026-11-21: Civil Code parts 1 and 2, Labour Code, Family Code, Housing Code, and the Law on the protection of consumers' rights. Questions outside them (traffic fines, taxes, criminal law) should abstain, and the copy must not promise them.
- The general level keeps at most one earlier turn (capped at 1,000 characters) inside the encrypted state token, and only while a follow-up is open.
- Web: Next.js 16 App Router, static, browser calls the Go API directly. State lives in an encrypted token held in memory; no message text in URLs, storage, logs or analytics.
- Security headers include a strict CSP: `style-src 'self'`, `img-src 'self'`, no third-party scripts, fonts or CDNs. Fonts and images must be self-hosted.
- Sign-in: Google sign-in (run by the Go API) is required to use the guide; `REQUIRE_SIGN_IN=false` opens it for local runs only. The landing's Google buttons lead to `/guide`, which sends signed-out visitors to Google.
- Account data: the `users` table stores each person's Google account ID, email and name. These are personal data under Uzbekistan's Law on Personal Data, whose Article 27-1 requires citizens' personal data to be stored on servers inside Uzbekistan. **Launch blocker:** host the database in Uzbekistan, or get counsel's written confirmation of another arrangement, before the guide is public. Question text is still never stored or linked to an account.
- Open decision: the legal rules are currently DRAFT pending counsel review. The user chose to present the landing page as a launched product, on the understanding that the rules will be reviewed before the page is public.

## Brand Commitments

- Name and lockup: "Huquqim AI by Cognivo Inc." No logo asset exists yet.
- Inside the guide, any draft answer shows a DRAFT banner ("not legal advice").

## Evidence on Hand

- Real cited sources: Labour Code of the Republic of Uzbekistan, Articles 153 and 253 (https://lex.uz/uz/docs/-6257288); Law "On the protection of consumers' rights", Article 13 (https://lex.uz/uz/docs/-4704); Civil Code part 2, Article 615, used for the general-level landing sample (https://lex.uz/uz/docs/-180552).
- No user counts, testimonials, accuracy figures, partner logos, press, or pricing exist. Do not fabricate any of them.

## Product Principles

1. Cite, don't claim: every legal statement points to the exact official text.
2. On the guided level the person confirms their own facts; nothing is assumed silently.
3. One question at a time, always with "I don't know".
4. Escalate risk to people instead of answering it.
5. Private by construction: the problem text never leaves the request.

## Accessibility & Inclusion

Plain language for non-experts under stress; full parity across uz_latn, uz_cyrl and ru; 44 px tap targets; works at 360 px; keyboard focus visible; screen-reader live updates for answers.
