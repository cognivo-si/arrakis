import type { Locale } from "./api";

const cyrillic = /\p{Script=Cyrillic}/gu;
const latin = /\p{Script=Latin}/gu;
// Letters Uzbek Cyrillic uses and Russian does not.
const uzbekCyrillic = /[ўқғҳ]/iu;

/** The answer follows how the person writes: Uzbek in either script, or Russian. Text without letters keeps the fallback. */
export function detectLocale(text: string, fallback: Locale): Locale {
  const cyrillicCount = text.match(cyrillic)?.length ?? 0;
  const latinCount = text.match(latin)?.length ?? 0;
  if (cyrillicCount === 0 && latinCount === 0) return fallback;
  if (cyrillicCount > latinCount) return uzbekCyrillic.test(text) ? "uz_cyrl" : "ru";
  return "uz_latn";
}
