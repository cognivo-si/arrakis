---
name: Huquqim AI
description: Plain-language legal guide that ends every case in the verbatim article of Uzbek law.
colors:
  ink: "#17181e"
  ink-2: "#3b3d46"
  muted: "#5d6070"
  paper: "#ffffff"
  mist: "#f3f4fa"
  line: "#e4e6ef"
  line-strong: "#cdd1e3"
  action-blue: "#2f53f5"
  action-blue-deep: "#2343d8"
  confirmed-lime: "#cbef67"
  confirmed-lime-deep: "#b6dd4a"
  escalate-red: "#d93a3f"
  escalate-red-wash: "#fdecec"
  night-raised: "#22232b"
  night-rule: "#3a3c47"
  night-text: "#f4f5f8"
  night-muted: "#b4b7c4"
typography:
  display:
    fontFamily: "Onest, system-ui, sans-serif"
    fontSize: "clamp(2.75rem, 1.3rem + 4.6vw, 5.5rem)"
    fontWeight: 650
    lineHeight: 0.98
    letterSpacing: "-0.04em"
    fontFeature: "\"ss01\", \"cv11\""
  headline:
    fontFamily: "Onest, system-ui, sans-serif"
    fontSize: "clamp(2rem, 1.2rem + 2.4vw, 3.25rem)"
    fontWeight: 650
    lineHeight: 1.04
    letterSpacing: "-0.035em"
  card-title:
    fontFamily: "Onest, system-ui, sans-serif"
    fontSize: "clamp(1.625rem, 1.2rem + 1vw, 2.125rem)"
    fontWeight: 650
    lineHeight: 1.1
    letterSpacing: "-0.03em"
  title:
    fontFamily: "Onest, system-ui, sans-serif"
    fontSize: "1.25rem"
    fontWeight: 600
    lineHeight: 1.3
    letterSpacing: "-0.015em"
  lead:
    fontFamily: "Onest, system-ui, sans-serif"
    fontSize: "clamp(1.125rem, 1rem + 0.4vw, 1.3125rem)"
    fontWeight: 400
    lineHeight: 1.55
  body:
    fontFamily: "Onest, system-ui, sans-serif"
    fontSize: "1.0625rem"
    fontWeight: 400
    lineHeight: 1.6
    fontFeature: "\"ss01\", \"cv11\""
  label:
    fontFamily: "Onest, system-ui, sans-serif"
    fontSize: "0.875rem"
    fontWeight: 600
    lineHeight: 1.4
rounded:
  tail: "6px"
  mark: "10px"
  card: "20px"
  panel: "28px"
  pill: "999px"
spacing:
  xs: "8px"
  sm: "12px"
  md: "20px"
  lg: "32px"
  gutter: "clamp(1.25rem, 4vw, 3rem)"
  section: "clamp(4rem, 9vw, 7.5rem)"
components:
  button-primary:
    backgroundColor: "{colors.action-blue}"
    textColor: "{colors.paper}"
    rounded: "{rounded.pill}"
    padding: "6px 28px 6px 6px"
    height: "56px"
  button-primary-hover:
    backgroundColor: "{colors.action-blue-deep}"
  button-dark:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.paper}"
    rounded: "{rounded.pill}"
    padding: "0 20px"
    height: "44px"
  locale-switch:
    backgroundColor: "{colors.mist}"
    textColor: "{colors.muted}"
    rounded: "{rounded.pill}"
    padding: "3px"
  locale-switch-active:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
  fact-chip:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    rounded: "{rounded.pill}"
    padding: "8px 8px 8px 18px"
    height: "56px"
  state-confirmed:
    backgroundColor: "{colors.confirmed-lime}"
    textColor: "{colors.ink}"
    rounded: "{rounded.pill}"
    padding: "4px 10px"
  state-escalate:
    backgroundColor: "{colors.escalate-red-wash}"
    textColor: "{colors.escalate-red}"
    rounded: "{rounded.pill}"
    size: "44px"
  article-card:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    rounded: "{rounded.card}"
    padding: "20px 22px 18px"
  journey-card:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    rounded: "{rounded.panel}"
    padding: "clamp(1.5rem, 3vw, 2.5rem)"
  source-link:
    textColor: "{colors.action-blue}"
    height: "44px"
---

# Design System: Huquqim AI

## Overview

**Creative North Star: "The Confirmed Fact"**

The system is a calm, white, almost administrative surface in which colour is reserved for meaning. Ink type on paper and cool mist carries everything that is merely information; a colour appears only when something is actionable (blue), has been confirmed by the person (lime), or has to go to a human (red). The page proves the mechanism instead of claiming it, so the signature is a demonstration, not an illustration: a case strip where a person's words become fact chips that turn from outlined proposals into lime confirmations, ending in a card that quotes the law verbatim.

Density is generous and editorial: large, tight, left-aligned display type; long reading measures held to 40–68ch; sections separated by whole background bands (paper, mist, ink) rather than by ornaments. Shapes are soft and friendly (pills and 20–28px panels) because the audience is stressed non-experts on small phones, but the rest of the surface is restrained: fine 1px lines, near-flat panels, no decoration that is not doing work.

Rejected by the direction contract: the scales-of-justice legal hero and the split hero with a chatbot screenshot.

**Key Characteristics:**
- White and mist ground, ink text, colour used only as state or action.
- One Onest variable family, tight negative tracking at display sizes.
- Pill controls and soft 20–28px panels with hairline #E4E6EF borders.
- A three-state vocabulary shared by every surface: dashed outline = proposed, lime = confirmed, red wash = escalate.
- Verbatim law quotes in «guillemets» with an explicit blue source link.

## Colors

A neutral ink-on-paper system with three strictly assigned signal colours, pinned by the user from reference screenshots.

### Primary
- **Action Blue** (`action-blue`): every action and link, and nothing else. The Google continue pill, source links ("open on LexUZ"), the hover underline colour of the quiet secondary link, and the keyboard focus ring. Deepens to `action-blue-deep` on hover. Carries a tinted drop under the primary pill only.

### Secondary
- **Confirmed Lime** (`confirmed-lime`): the person has confirmed this fact. Used for the confirmed state badge, the confirmed point icon, the brand-mark dot, and text selection. `confirmed-lime-deep` is the chip border once confirmed. Text on lime is always ink.

### Tertiary
- **Escalate Red** (`escalate-red`) on **Escalate Wash** (`escalate-red-wash`): the case goes to a person. Used only on the escalation marker. Never used for errors, emphasis or decoration.

### Neutral
- **Ink** (`ink`): primary text, the sign-in pill, the brand mark, the dark approach band and footer.
- **Ink Soft** (`ink-2`): body copy, lead paragraphs, nav links.
- **Muted Slate** (`muted`): field names, captions, the "proposed" state text, secondary brand text.
- **Paper** (`paper`): page ground and every raised card.
- **Cool Mist** (`mist`): the case strip panel, the journeys band, the locale switch track.
- **Hairline** (`line`): 1px borders on cards, chips, rules between list rows and in the header.
- **Strong Hairline** (`line-strong`): the dashed proposed outline, the case strip connector line, underline colour of quiet links, scrollbar thumb.
- **Night** family (`night-raised`, `night-rule`, `night-text`, `night-muted`): only inside the ink approach band and footer, for the raised closing panel, column rules, headline text and body text.

### Named Rules
**The Colour Means Something Rule.** Blue is for actions and links, lime is for confirmed, red is for escalation. If an element is none of those, it is ink, slate, mist or paper. A lime or blue element that is not confirmed or actionable is a bug.

**The Ink Over Lime Rule.** Lime never carries white or slate text; content on lime is ink.

## Typography

**Display Font:** Onest variable (self-hosted woff2, SIL OFL, weights 100–900), fallback system-ui, sans-serif
**Body Font:** Onest, same file
**Label/Mono Font:** none; labels are Onest at 600.

**Character:** One humanist grotesque doing everything. Display sizes use the intermediate weight 650 with tight negative tracking so headlines read dense and confident; body stays at 400 with stylistic sets ss01 and cv11 on for clearer letterforms in Uzbek Latin, Cyrillic and Russian.

### Hierarchy
- **Display** (650, clamp 2.75–5.5rem, 0.98, -0.04em): the hero headline only, max 17ch. On phones it drops to clamp(2.25rem, 1.4rem + 4.2vw, 2.75rem) at line-height 1.02.
- **Headline** (650, clamp 2–3.25rem, 1.04, -0.035em): section titles. The closing panel uses a smaller step, clamp(1.75rem, 1.2rem + 1.6vw, 2.625rem).
- **Card Title** (650, clamp 1.625–2.125rem, 1.1, -0.03em): journey card titles.
- **Title** (600, 1.25rem, 1.3, -0.015em): list-row and column headings.
- **Lead** (400, clamp 1.125–1.3125rem, 1.55): hero subhead, max 68ch, ink-soft.
- **Body** (400, 1.0625rem, 1.6): running text; reading copy capped at 40–56ch.
- **Label** (600, 0.8125–0.9375rem): nav, switch, state badges, captions, small subheads in muted slate. Sentence case, no tracking, never uppercase.

### Named Rules
**The Balanced Headline Rule.** Headings use `text-wrap: balance`, paragraphs `text-wrap: pretty`.

**The Verbatim Quote Rule.** Law text is set as a blockquote in body size, wrapped in « », tagged with its source language and `cite` URL, and followed by a blue source link. Elided passages end in an explicit "…".

## Layout

A single centred column, max 78rem, with a fluid side gutter of clamp(1.25rem, 4vw, 3rem). Sections stack as full-bleed bands (paper hero, paper "how", mist journeys, ink approach and footer) with vertical padding of clamp(4rem, 9vw, 7.5rem). Everything is left-aligned.

Grids used: the hero case strip is three uneven columns (0.9fr / 1fr / 1.45fr) joined by one 2px connector line; "how it works" is 5fr / 7fr with a sticky intro; journeys are two equal cards; approach is three columns separated by top rules. Card and grid gaps sit at 1.25rem; chip stacks at 0.5rem.

Breakpoints: at 64rem the nav hides, the case strip becomes a vertical timeline (connector runs down the left), and the how, approach and footer grids collapse to one column. At 48rem the journey grid collapses, the primary pill goes full width, and hero spacing tightens. At 26rem header gaps and switch buttons shrink. Every interactive target stays at least 44px.

## Elevation & Depth

Depth is mostly tonal: paper cards on a mist band, mist on paper, a slightly lighter raised panel (`night-raised`) inside the ink band. Shadows are soft, low-opacity, ink-tinted and offset downward with negative spread, so they read as lift rather than outline. The one coloured shadow belongs to the primary action.

### Shadow Vocabulary
- **Switch lift** (`box-shadow: 0 1px 3px rgb(23 24 30 / .12)`): the active locale button.
- **Message lift** (`box-shadow: 0 6px 18px -12px rgb(23 24 30 / .25)`): the person's message bubble.
- **Article lift** (`box-shadow: 0 18px 40px -24px rgb(23 24 30 / .35)`): the law article card, the end of the strip.
- **Action glow** (`box-shadow: 0 8px 20px -8px rgb(47 83 245 / .55)`, hover `0 12px 26px -10px rgb(47 83 245 / .6)`): the blue primary pill only.

### Named Rules
**The Lift Follows The Story Rule.** Shadow depth grows along the case: message (light), chips (flat, bordered), article (deepest). Do not give equal lift to every card.

## Shapes

Soft and round. Controls, chips and state badges are full pills (999px). Large containers (case strip, journey cards, closing panel) use 28px corners; inner cards (law article) use 20px. The message bubble is 20px with one 6px corner at bottom-left, the speech tail. The brand mark is a 32px ink square at 10px radius with a lime dot. Circles mark stages and list bullets: hollow ink rings for steps in progress, a filled ink disc for the final stage. Borders are 1px hairlines; the proposed state is a 1–1.5px dashed strong hairline.

## Components

### Buttons
Rounded and plain; colour tells you what kind.
- **Shape:** full pill (999px).
- **Primary (continue with Google):** action blue, white text 1.0625rem/600, 56px tall, padding 6px 28px 6px 6px with a 44px white disc holding the Google mark at the leading edge. Action glow shadow. Full width under 48rem.
- **Hover / Active:** background to action-blue-deep and a larger glow over 0.2s on the shared ease; active nudges down 1px.
- **Dark (sign in):** ink pill, white text 0.9375rem/600, 44px tall, padding 0 20px; hover lightens to #2b2d36.
- **Quiet link:** ink 600 text with a strong-hairline underline that turns blue on hover.
- **Focus:** 3px action-blue outline, 3px offset, 6px radius everywhere; lime outline inside the ink band.

### Chips (fact chips and state badges)
- **Fact chip:** a paper pill, 1px hairline border, 56px tall, laid out as field name (muted) / value (ink 600) / state badge.
- **State badge:** small pill, 0.875rem/600. Proposed = muted text inside a dashed strong-hairline border. Confirmed = ink text on lime with a check icon. On load each chip's badge swaps from proposed to confirmed in sequence (0.7s, 1.15s, 1.6s) and its border warms to confirmed-lime-deep; reduced motion shows the confirmed state immediately.

### Cards / Containers
- **Corner Style:** 28px for panels and journey cards, 20px for the article card.
- **Background:** paper on mist, or mist on paper; `night-raised` inside the ink band.
- **Shadow Strategy:** see Elevation; journey cards are flat with a hairline border.
- **Border:** 1px hairline.
- **Internal Padding:** clamp(1.25rem, 3vw, 2.25rem) for the strip, clamp(1.5rem, 3vw, 2.5rem) for journeys, 20–22px for the article card.

### Navigation
Header row 72px tall with a hairline bottom border. Brand lockup (mark + "Huquqim AI" 700 with "AI" in muted 600 + a muted "by Cognivo Inc." separated by a hairline). Three anchor links in ink-soft 0.9375rem/500 that turn ink and underline on hover; hidden below 64rem. The locale switch is a mist pill track holding three 44px pill buttons; the pressed one becomes paper with ink text and switch lift.

### Case Strip (signature)
A mist panel captioned "sample case" holding three ordered stages joined by one strong-hairline connector: the person's message bubble, the stack of fact chips confirming in order, and the law article card (act name in muted slate, article number at 1.5rem/650, verbatim quote, blue source link). The article card resolves after the chips (opacity 0.55, 4px blur and 6px drop to rest over 0.8s at 1.9s). Below 64rem it becomes a vertical timeline.

### State Rows
List rows separated by hairlines, each led by a 44px circular marker that reuses the case-strip vocabulary: lime disc with check = confirmed, dashed ring with question icon = proposed, red-wash disc with person icon = escalate. Rows without a state carry no marker.

### Icons
Inline SVG, 24px grid, 1.75 stroke, round caps and joins, `currentColor`. The only multicolour mark is Google's own.

## Do's and Don'ts

### Do:
- **Do** keep blue (#2F53F5) for actions and links only, lime (#CBEF67) for confirmed only, red (#D93A3F) for escalation only.
- **Do** show state with the shared vocabulary: dashed outline = proposed, lime = confirmed, red wash = escalate.
- **Do** quote law verbatim in « », with `lang`, `cite` and a blue "open on LexUZ" link.
- **Do** use pill controls at 44px minimum and 28px / 20px panel corners.
- **Do** separate sections with full background bands (paper, mist, ink) instead of dividers or ornaments.
- **Do** use the shared ease `cubic-bezier(.16, 1, .3, 1)` and collapse all motion under `prefers-reduced-motion`.
- **Do** self-host every font and image; the CSP forbids third-party sources.

### Don't:
- **Don't** use lime or blue as decoration, section backgrounds or emphasis.
- **Don't** put white or slate text on lime.
- **Don't** use a scales-of-justice legal hero or a split hero with a chatbot screenshot.
- **Don't** add uppercase tracked kickers or eyebrows above headings; small labels are sentence-case muted 600.
