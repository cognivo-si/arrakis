"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { htmlLanguage, locales, type Locale } from "../../lib/api";
import type { AnswerMode } from "../../lib/flags";
import {
  generalLandingCopy, generalOnlyLandingCopy, landingCopy, sources, switchNames,
  type GeneralLandingCopy, type GeneralOnlyLandingCopy, type LandingCopy,
} from "../../lib/landing-copy";
import { CheckIcon, ExternalIcon, PersonIcon, QuestionIcon } from "./icons";

const guidePath = "/guide";
// Rows reuse the case strip's states: lime confirmed, dashed proposed, red escalation; stateless rows carry no badge.
const pointStates = [undefined, "confirmed", "proposed", "escalate", undefined] as const;
const pointIcons = [null, CheckIcon, QuestionIcon, PersonIcon, null] as const;

// Sign-in may be Google, email or both, so the call to action names no provider.
function StartButton({ label }: { label: string }) {
  return <Link className="lp-start" href={guidePath}>{label}</Link>;
}

// A passage taken from inside the official text shows an explicit elision on each cut side.
function quoteText(key: keyof typeof sources) {
  const source = sources[key];
  return `${source.opens ? "" : "… "}${source.quote}${source.elided ? " …" : ""}`;
}

function SourceLink({ href, label }: { href: string; label: string }) {
  return (
    <a className="lp-source-link" href={href} target="_blank" rel="noopener noreferrer">
      {label}<ExternalIcon width="18" height="18" />
    </a>
  );
}

function JourneyCards({ t, nested }: { t: LandingCopy; nested: boolean }) {
  const Title = nested ? "h4" : "h3";
  const Asks = nested ? "h5" : "h4";
  return (
    <div className="lp-journey-grid">
      {(["wages", "purchase"] as const).map((key) => {
        const journey = t.journeys[key];
        return (
          <article className="lp-journey" key={key}>
            <Title className="lp-journey-title">{journey.title}</Title>
            <p className="lp-journey-body">{journey.body}</p>
            <Asks className="lp-journey-asks">{t.journeys.asksLabel}</Asks>
            <ul>{journey.asks.map((ask) => <li key={ask}>{ask}</li>)}</ul>
            <div className="lp-journey-law">
              <p className="lp-law-name">{journey.law}</p>
              <blockquote lang="uz-Latn" cite={sources[key].url}>{quoteText(key)}</blockquote>
              <SourceLink href={sources[key].url} label={t.sample.open} />
            </div>
          </article>
        );
      })}
    </div>
  );
}

// Guided and general answers side by side, each stating what decides its answer.
function Levels({ t }: { t: GeneralLandingCopy }) {
  const { levels, generalSample: sample } = t;
  return (
    <>
      <div className="lp-levels-intro">
        <h2 id="lp-journeys-title">{levels.title}</h2>
        <p>{levels.body}</p>
      </div>
      <section className="lp-level" data-level="guided" aria-labelledby="lp-level-guided">
        <div className="lp-level-head">
          <h3 id="lp-level-guided">{levels.guided.name}</h3>
          <p>{levels.guided.body}</p>
          <p className="lp-level-note">{t.journeys.title}</p>
        </div>
        <JourneyCards t={t} nested />
      </section>
      <section className="lp-level" data-level="general" aria-labelledby="lp-level-general">
        <div className="lp-level-head">
          <h3 id="lp-level-general">{levels.general.name}</h3>
          <p>{levels.general.body}</p>
          <p className="lp-level-note">{levels.general.coverage}</p>
        </div>
        <figure className="lp-general-sample" aria-label={sample.label}>
          <figcaption className="lp-strip-label">{sample.label}</figcaption>
          <p className="lp-message">{sample.question}</p>
          <div className="lp-article lp-general-answer">
            <p className="lp-general-claim">{sample.answer}</p>
            <div className="lp-general-source">
              <header>
                <span>{sample.act}</span>
                <strong>{sample.article}</strong>
              </header>
              <blockquote lang="uz-Latn" cite={sources.housing.url}>{quoteText("housing")}</blockquote>
              <SourceLink href={sources.housing.url} label={t.sample.open} />
            </div>
            <p className="lp-general-notice">{sample.notice}</p>
          </div>
        </figure>
      </section>
    </>
  );
}

// General answers only: the question and its cited answer, with no facts to confirm.
function GeneralStrip({ t }: { t: GeneralOnlyLandingCopy }) {
  const { sample } = t;
  return (
    <figure className="lp-strip" aria-label={sample.label}>
      <figcaption className="lp-strip-label">{sample.label}</figcaption>
      <ol className="lp-stages lp-stages-two">
        <li className="lp-stage">
          <span className="lp-stage-name">{sample.write}</span>
          <p className="lp-message">{sample.question}</p>
        </li>
        <li className="lp-stage">
          <span className="lp-stage-name">{sample.answer}</span>
          <div className="lp-article lp-general-answer">
            <p className="lp-general-claim">{sample.claim}</p>
            <div className="lp-general-source">
              <header>
                <span>{sample.act}</span>
                <strong>{sample.article}</strong>
              </header>
              <blockquote lang="uz-Latn" cite={sources.housing.url}>{quoteText("housing")}</blockquote>
              <SourceLink href={sources.housing.url} label={sample.open} />
            </div>
            <p className="lp-general-notice">{sample.notice}</p>
          </div>
        </li>
      </ol>
    </figure>
  );
}

function Coverage({ t }: { t: GeneralOnlyLandingCopy }) {
  return (
    <section id="coverage" className="lp-journeys" aria-labelledby="lp-coverage-title">
      <div className="lp-wrap lp-coverage">
        <div className="lp-levels-intro">
          <h2 id="lp-coverage-title">{t.coverage.title}</h2>
          <p>{t.coverage.body}</p>
        </div>
        <ul className="lp-acts">{t.coverage.acts.map((act) => <li key={act}>{act}</li>)}</ul>
        <p className="lp-coverage-missing">{t.coverage.missing}</p>
      </div>
    </section>
  );
}

export default function Landing({ mode = "guided" }: { mode?: AnswerMode }) {
  const [locale, setLocale] = useState<Locale>("uz_latn");
  const generalOnly = mode === "general" ? generalOnlyLandingCopy[locale] : null;
  const generalCopy = mode === "both" ? generalLandingCopy[locale] : null;
  const guided: LandingCopy = generalCopy ?? landingCopy[locale];
  // The sections every mode shares read from whichever copy is in use.
  const t: LandingCopy | GeneralOnlyLandingCopy = generalOnly ?? guided;
  useEffect(() => { document.documentElement.lang = htmlLanguage[locale]; }, [locale]);

  return (
    <div className="lp">
      <header className="lp-header">
        <div className="lp-wrap lp-header-row">
          <Link className="lp-brand" href="/" aria-label="Huquqim AI by Cognivo Inc.">
            <span className="lp-brand-mark" aria-hidden="true" />
            <span className="lp-brand-name">Huquqim<span>AI</span></span>
            <span className="lp-brand-by">by Cognivo Inc.</span>
          </Link>
          <nav className="lp-nav" aria-label="Huquqim AI">
            <a href="#how">{t.nav.how}</a>
            {generalOnly ? <a href="#coverage">{generalOnly.nav.coverage}</a> : <a href="#journeys">{guided.nav.journeys}</a>}
            <a href="#approach">{t.nav.approach}</a>
          </nav>
          <div className="lp-header-actions">
            <div className="lp-switch" role="group" aria-label={t.switchLabel}>
              {locales.map((item) => (
                <button key={item} type="button" lang={htmlLanguage[item]} aria-pressed={item === locale}
                  onClick={() => setLocale(item)}>{switchNames[item]}</button>
              ))}
            </div>
            <Link className="lp-signin" href={guidePath}>{t.nav.signIn}</Link>
          </div>
        </div>
      </header>

      <main>
        <section className="lp-hero lp-wrap" aria-labelledby="lp-title">
          <h1 id="lp-title">{t.hero.title}</h1>
          <p className="lp-lead">{t.hero.body}</p>
          <div className="lp-actions">
            <StartButton label={t.hero.cta} />
            <a className="lp-quiet" href="#how">{t.hero.secondary}</a>
          </div>

          {generalOnly ? <GeneralStrip t={generalOnly} /> : <figure className="lp-strip" aria-label={guided.sample.label}>
            <figcaption className="lp-strip-label">{guided.sample.label}</figcaption>
            <ol className="lp-stages">
              <li className="lp-stage">
                <span className="lp-stage-name">{guided.sample.write}</span>
                <p className="lp-message">{guided.sample.message}</p>
              </li>
              <li className="lp-stage">
                <span className="lp-stage-name">{guided.sample.confirm}</span>
                <ul className="lp-facts">
                  {guided.sample.facts.map((fact) => (
                    <li className="lp-fact" key={fact.field}>
                      <span className="lp-fact-field">{fact.field}</span>
                      <strong>{fact.value}</strong>
                      <span className="lp-fact-state">
                        <span className="lp-was" aria-hidden="true">{guided.sample.proposed}</span>
                        <span className="lp-now"><CheckIcon width="16" height="16" />{guided.sample.confirmed}</span>
                      </span>
                    </li>
                  ))}
                </ul>
              </li>
              <li className="lp-stage">
                <span className="lp-stage-name">{guided.sample.law}</span>
                <article className="lp-article">
                  <header>
                    <span>{guided.sample.act}</span>
                    <strong>{guided.sample.article}</strong>
                  </header>
                  <blockquote lang="uz-Latn" cite={sources.wages.url}>{quoteText("wages")}</blockquote>
                  <SourceLink href={sources.wages.url} label={guided.sample.open} />
                </article>
              </li>
            </ol>
          </figure>}
        </section>

        <section id="how" className="lp-how lp-wrap" aria-labelledby="lp-how-title">
          <div className="lp-how-intro">
            <h2 id="lp-how-title">{t.how.title}</h2>
            <p>{t.how.body}</p>
          </div>
          <ul className="lp-points">
            {t.how.points.map((point, index) => {
              const Icon = pointIcons[index];
              return (
                <li key={point.title} data-state={pointStates[index]}>
                  <span className="lp-point-icon">{Icon && <Icon />}</span>
                  <div>
                    <h3>{point.title}</h3>
                    <p>{point.body}</p>
                  </div>
                </li>
              );
            })}
          </ul>
        </section>

        {generalOnly ? <Coverage t={generalOnly} /> : (
          <section id="journeys" className="lp-journeys" aria-labelledby="lp-journeys-title">
            <div className="lp-wrap">
              {generalCopy ? <Levels t={generalCopy} /> : (
                <>
                  <h2 id="lp-journeys-title">{guided.journeys.title}</h2>
                  <JourneyCards t={guided} nested={false} />
                </>
              )}
            </div>
          </section>
        )}

        <section id="approach" className="lp-approach" aria-labelledby="lp-approach-title">
          <div className="lp-wrap">
            <h2 id="lp-approach-title">{t.approach.title}</h2>
            <div className="lp-approach-grid">
              {t.approach.points.map((point) => (
                <div key={point.title}>
                  <h3>{point.title}</h3>
                  <p>{point.body}</p>
                </div>
              ))}
            </div>
            <div className="lp-close">
              <div>
                <h2>{t.close.title}</h2>
                <p>{t.close.body}</p>
              </div>
              <StartButton label={t.hero.cta} />
            </div>
          </div>
        </section>
      </main>

      <footer className="lp-footer">
        <div className="lp-wrap lp-footer-row">
          <p className="lp-footer-brand">Huquqim AI by Cognivo Inc.</p>
          <p>{t.footer.disclaimer}</p>
          <p>{t.footer.sources}</p>
          <p>{t.footer.rights}</p>
        </div>
      </footer>
    </div>
  );
}
