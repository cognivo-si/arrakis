import type { AnswerLevel, EnumValue, FactField, FactStatus, FactValue, GuideState, JourneyOption, Locale, QuestionField, ReasonCode } from "./api";

interface Copy {
  heading: string;
  intro: string;
  language: string;
  message: string;
  placeholder: string;
  send: string;
  newCase: string;
  sending: string;
  reviewFacts: string;
  factsEmpty: string;
  you: string;
  emptyTitle: string;
  emptyTips: readonly [string, string, string];
  currentCase: string;
  noCase: string;
  tabOnly: string;
  enterHint: string;
  sources: string;
  confirmedCount: string;
  settings: string;
  close: string;
  profile: string;
  interfaceLanguage: string;
  interfaceLanguageHint: string;
  answerLanguage: string;
  answerLanguageHint: string;
  privacy: string;
  placeholderGeneral: string;
  sourcesEmpty: string;
  general: string;
  account: string;
  signInMethod: string;
  answerAuto: string;
  storedData: string;
  storedDataBody: string;
  conversations: string;
  confirm: string;
  change: string;
  save: string;
  cancel: string;
  unknown: string;
  assumptions: string;
  nextStep: string;
  explanation: string;
  source: string;
  officialSource: string;
  referrals: string;
  draft: string;
  superseded: string;
  retry: string;
  retryIn: string;
  unavailable: string;
  sessionReset: string;
  invalid: string;
  rateLimited: string;
  signInRequired: string;
  signIn: string;
  emailMethod: string;
  signInFailed: string;
  signInBlocked: string;
  signOut: string;
  checkingSignIn: string;
  /** Used only while general answers are enabled. */
  introGeneral: string;
  levelsHeading: string;
  levelHints: Record<AnswerLevel, string>;
  generalNotice: string;
  answerInComposer: string;
}

/** The sign-in page: Google, email and password, and the emailed codes. */
interface AuthCopy {
  signInTitle: string;
  signUpTitle: string;
  lead: string;
  continueGoogle: string;
  or: string;
  noAccount: string;
  toSignUp: string;
  haveAccount: string;
  toSignIn: string;
  email: string;
  password: string;
  newPassword: string;
  name: string;
  passwordHint: string;
  showPassword: string;
  forgot: string;
  submitSignIn: string;
  submitSignUp: string;
  verifyTitle: string;
  /** {email} is replaced with the address. */
  codeSentTo: string;
  codeMissing: string;
  code: string;
  verify: string;
  resend: string;
  /** {seconds} is replaced with the wait. */
  resendIn: string;
  back: string;
  resetTitle: string;
  resetLead: string;
  sendCode: string;
  /** {email} is replaced with the address. */
  resetSentTo: string;
  savePassword: string;
  wrongCredentials: string;
  wrongCode: string;
  codeExpired: string;
  invalid: string;
  working: string;
}

export interface Dictionary {
  copy: Copy;
  auth: AuthCopy;
  fields: Record<QuestionField, string>;
  questions: Record<QuestionField, string>;
  values: Record<EnumValue, string>;
  statuses: Record<FactStatus, string>;
  states: Record<GuideState, string>;
  reasons: Record<ReasonCode, string>;
  journeys: Record<JourneyOption, string>;
  levels: Record<AnswerLevel, string>;
  months: readonly [string, string, string, string, string, string, string, string, string, string, string, string];
}

export const languageNames: Record<Locale, string> = { uz_latn: "O‘zbekcha", uz_cyrl: "Ўзбекча", ru: "Русский" };

export const dictionaries = {
  uz_latn: {
    copy: {
      heading: "Huquqiy yo‘l-yo‘riq",
      intro: "Ish haqi yoki xarid bilan bog‘liq holatingizni yozing.",
      language: "Til", message: "Holatingiz", placeholder: "Masalan, oktabr oyligimning yarmini oldim.",
      send: "Yuborish", newCase: "Yangi holat", sending: "Javob tayyorlanmoqda…", reviewFacts: "Holat tafsilotlari", factsEmpty: "Holatingizni yozganingizdan so‘ng uning tafsilotlari shu yerda paydo bo‘ladi. Har birini tasdiqlash yoki o‘zgartirish mumkin.", you: "Siz",
      emptyTitle: "Holatingizni o‘z so‘zlaringiz bilan yozing",
      emptyTips: ["Nima bo‘ldi va kim ishtirok etdi", "Qachon bo‘ldi: sana, oy yoki yil", "Nimani bilmoqchisiz yoki nimadan xavotirdasiz"],
      currentCase: "Joriy holat", noCase: "Hali holat yo‘q",
      tabOnly: "Suhbat faqat shu oynada turadi: sahifani yangilasangiz, boshidan boshlanadi.",
      enterHint: "Enter bilan yuboring, Shift + Enter bilan yangi qator.", sources: "Manbalar", confirmedCount: "{confirmed} / {total} tasdiqlangan",
      settings: "Sozlamalar", close: "Yopish", profile: "Profil",
      interfaceLanguage: "Interfeys tili", interfaceLanguageHint: "Tugmalar va yozuvlar shu tilda ko‘rsatiladi.",
      answerLanguage: "Javob tili", answerLanguageHint: "Huquqim AI siz yozgan tilda javob beradi: o‘zbekcha (lotin yoki kirill) yoki ruscha.",
      privacy: "Maxfiylik",
      general: "Umumiy", account: "Hisob", signInMethod: "Kirish usuli", answerAuto: "Avtomatik",
      storedData: "Saqlanadigan ma’lumotlar", conversations: "Suhbatlar",
      storedDataBody: "Hisobingiz uchun faqat Google identifikatori, email va ism saqlanadi. Savollaringiz va javoblar saqlanmaydi.",
      placeholderGeneral: "Masalan, uy egasi meni ogohlantirmasdan kvartiradan chiqarmoqchi.", sourcesEmpty: "Javobda keltirilgan qonun moddalari shu yerda LexUZ havolasi bilan chiqadi.",
      confirm: "Tasdiqlash", change: "O‘zgartirish", save: "Saqlash", cancel: "Bekor qilish", unknown: "Bilmayman",
      assumptions: "Tasdiqlangan ma’lumotlar", nextStep: "Keyingi qadam", explanation: "Izoh",
      source: "Manba", officialSource: "Rasmiy manbani ochish", referrals: "Murojaat uchun manzillar",
      draft: "QORALAMA – yuridik maslahat emas", superseded: "O‘rniga yangi javob berildi",
      retry: "Qayta urinish", retryIn: "Qayta urinishgacha: {seconds} soniya",
      unavailable: "Xizmat vaqtincha mavjud emas.",
      sessionReset: "Sessiya muddati tugadi. Ma’lumotlaringizni qayta tasdiqlang.",
      invalid: "So‘rovni qayta ishlab bo‘lmadi.", rateLimited: "Juda ko‘p so‘rov yuborildi. Biroz kuting.",
      signInRequired: "Davom etish uchun hisobingizga kiring.", signIn: "Kirish", emailMethod: "Pochta va parol",
      signInFailed: "Kirish amalga oshmadi. Qayta urinib ko‘ring.",
      signInBlocked: "Google kirishni tasdiqladi, lekin brauzer uni saqlamadi. Bu sayt uchun cookie fayllariga ruxsat bering va qayta urinib ko‘ring.",
      signOut: "Chiqish", checkingSignIn: "Kirish tekshirilmoqda…",
      introGeneral: "Huquqiy savolingizni o‘z so‘zlaringiz bilan yozing.",
      levelsHeading: "Javob ikki darajada beriladi",
      levelHints: {
        guided: "To‘lanmagan ish haqi va nuqsonli xarid. Javobni ko‘rib chiqilgan qoidalar va siz tasdiqlagan faktlar belgilaydi.",
        general: "Boshqa savollar. Javobni til modeli LexUZ’dan topilgan moddalar asosida yozadi, har bir iqtibos tekshiriladi.",
      },
      generalNotice: "Bu sizning ishingiz bo‘yicha qaror emas: topilgan moddalar asosidagi umumiy ma’lumot.",
      answerInComposer: "Javobingizni savol maydoniga yozing.",
    },
    auth: {
      signInTitle: "Huquqim AI’ga kirish", signUpTitle: "Hisob yaratish",
      lead: "Muammoingizni o‘z so‘zlaringiz bilan yozing. Javob qonun moddasiga tayanadi.",
      continueGoogle: "Google orqali davom etish", or: "yoki",
      noAccount: "Hisobingiz yo‘qmi?", toSignUp: "Ro‘yxatdan o‘ting", haveAccount: "Hisobingiz bormi?", toSignIn: "Kiring",
      email: "Elektron pochta", password: "Parol", newPassword: "Yangi parol", name: "Ismingiz",
      passwordHint: "Kamida 8 ta belgi.", showPassword: "Parolni ko‘rsatish", forgot: "Parolni unutdingizmi?",
      submitSignIn: "Kirish", submitSignUp: "Hisob yaratish",
      verifyTitle: "Pochtangizni tasdiqlang", codeSentTo: "{email} manziliga 6 xonali kod yubordik. U 10 daqiqa amal qiladi.",
      codeMissing: "Kod kelmasa, “Spam” jildini tekshiring. Bu manzil bilan hisob allaqachon bo‘lsa, kod yuborilmaydi: kiring yoki parolni tiklang.",
      code: "Tasdiqlash kodi", verify: "Tasdiqlash", resend: "Kodni qayta yuborish", resendIn: "Qayta yuborish {seconds} soniyadan keyin",
      back: "Orqaga", resetTitle: "Parolni tiklash", resetLead: "Pochtangizni kiriting, tiklash kodini yuboramiz.",
      sendCode: "Kod yuborish", resetSentTo: "{email} bilan hisob bo‘lsa, unga 6 xonali kod yubordik.",
      savePassword: "Saqlash va kirish", wrongCredentials: "Pochta yoki parol noto‘g‘ri.",
      wrongCode: "Kod noto‘g‘ri. Xatdagi kodni qayta tekshiring.",
      codeExpired: "Bu kod endi ishlamaydi: muddati o‘tgan yoki ko‘p marta xato kiritilgan. Yangi kod so‘rang.",
      invalid: "Maydonlarni tekshiring: pochta manzili to‘g‘ri, parol kamida 8 ta belgidan iborat bo‘lsin.", working: "Bajarilmoqda…",
    },
    fields: {
      journey: "Mavzu", general_question: "Savolingiz", general_follow_up: "Aniqlashtirish", payment_month: "Ish haqi oyi", payment_year: "Ish haqi yili", payment_status: "To‘lov holati",
      dismissal_reported: "Ishdan bo‘shatilish", defect_reported: "Nuqson aniqlangan", days_after_purchase: "Xariddan keyin o‘tgan kunlar",
      seller_type: "Sotuvchi turi",
    },
    questions: {
      journey: "Qaysi masala bo‘yicha yordam kerak?", general_question: "Savolingizni o‘z so‘zlaringiz bilan yozing.",
      general_follow_up: "Bitta aniqlashtiruvchi savol", payment_month: "Bu qaysi oy uchun ish haqi?",
      payment_year: "Bu qaysi yil uchun ish haqi?", payment_status: "Ish haqi qanday to‘langan?",
      dismissal_reported: "Ish beruvchi sizni ishdan bo‘shatganini tasdiqlaysizmi?",
      defect_reported: "Mahsulotda nuqson aniqladingizmi?", days_after_purchase: "Xariddan necha kun o‘tib nuqsonni payqadingiz?",
      seller_type: "Mahsulotni kimdan sotib oldingiz?",
    },
    values: {
      none: "To‘lanmagan", partial: "Qisman to‘langan", full: "To‘liq to‘langan", yes: "Ha", no: "Yo‘q",
      business: "Do‘kon yoki tadbirkor", private: "Jismoniy shaxs", unknown: "Noma’lum",
    },
    statuses: { proposed: "Taklif qilingan", confirmed: "Tasdiqlangan", corrected: "Tuzatilgan", unknown: "Noma’lum" },
    states: { clarify: "Aniqlashtirish", guide: "Yo‘l-yo‘riq", limited: "Yo‘l-yo‘riq cheklangan", professional_help: "Mutaxassis yordami" },
    reasons: {
      citation_failed: "Manba iqtibosini tekshirib bo‘lmadi.", draft_disabled: "Bu holat bo‘yicha tasdiqlangan yo‘l-yo‘riq hali tayyor emas.",
      evidence_missing: "Yo‘l-yo‘riq uchun kerakli manba yetishmaydi.",
      general_abstain: "Bu savolga mos modda topilmadi. Advokat yoki yuridik maslahat markaziga murojaat qiling.",
      general_risk: "Savolingizda muddat, sud yoki boshqa jiddiy oqibat bo‘lishi mumkin. Advokat bilan maslahatlashing.",
      locale_unsupported: "Tanlangan tilda yo‘l-yo‘riq mavjud emas.",
      no_matching_rule: "Bu holat uchun mos yo‘l-yo‘riq topilmadi.", predicates_false: "Tasdiqlangan ma’lumotlar bu yo‘l-yo‘riqqa mos kelmadi.",
      repeated_unknown: "Hozircha yo‘l-yo‘riq berish uchun ma’lumot yetarli emas.",
      risk_dismissal: "Ishdan bo‘shatilish masalasini mutaxassis bilan muhokama qiling.",
      temporal_unverified: "Manba shu davrda amal qilganini tekshirib bo‘lmadi.", withdrawn: "Bu yo‘l-yo‘riqning manbasi qaytarib olindi.",
    },
    journeys: { wages: "Ish haqi", purchase: "Xarid", other: "Boshqa mavzu" },
    levels: { guided: "Aniq hisob-kitob", general: "Umumiy huquqiy ma’lumot" },
    months: ["Yanvar", "Fevral", "Mart", "Aprel", "May", "Iyun", "Iyul", "Avgust", "Sentabr", "Oktabr", "Noyabr", "Dekabr"],
  },
  uz_cyrl: {
    copy: {
      heading: "Ҳуқуқий йўл-йўриқ",
      intro: "Иш ҳақи ёки харид билан боғлиқ ҳолатингизни ёзинг.",
      language: "Тил", message: "Ҳолатингиз", placeholder: "Масалан, октябр ойлигимнинг ярмини олдим.",
      send: "Юбориш", newCase: "Янги ҳолат", sending: "Жавоб тайёрланмоқда…", reviewFacts: "Ҳолат тафсилотлари", factsEmpty: "Ҳолатингизни ёзганингиздан сўнг унинг тафсилотлари шу ерда пайдо бўлади. Ҳар бирини тасдиқлаш ёки ўзгартириш мумкин.", you: "Сиз",
      emptyTitle: "Ҳолатингизни ўз сўзларингиз билан ёзинг",
      emptyTips: ["Нима бўлди ва ким иштирок этди", "Қачон бўлди: сана, ой ёки йил", "Нимани билмоқчисиз ёки нимадан хавотирдасиз"],
      currentCase: "Жорий ҳолат", noCase: "Ҳали ҳолат йўқ",
      tabOnly: "Суҳбат фақат шу ойнада туради: саҳифани янгиласангиз, бошидан бошланади.",
      enterHint: "Enter билан юборинг, Shift + Enter билан янги қатор.", sources: "Манбалар", confirmedCount: "{confirmed} / {total} тасдиқланган",
      settings: "Созламалар", close: "Ёпиш", profile: "Профил",
      interfaceLanguage: "Интерфейс тили", interfaceLanguageHint: "Тугмалар ва ёзувлар шу тилда кўрсатилади.",
      answerLanguage: "Жавоб тили", answerLanguageHint: "Huquqim AI сиз ёзган тилда жавоб беради: ўзбекча (лотин ёки кирилл) ёки русча.",
      privacy: "Махфийлик",
      general: "Умумий", account: "Ҳисоб", signInMethod: "Кириш усули", answerAuto: "Автоматик",
      storedData: "Сақланадиган маълумотлар", conversations: "Суҳбатлар",
      storedDataBody: "Ҳисобингиз учун фақат Google идентификатори, email ва исм сақланади. Саволларингиз ва жавоблар сақланмайди.",
      placeholderGeneral: "Масалан, уй эгаси мени огоҳлантирмасдан квартирадан чиқармоқчи.", sourcesEmpty: "Жавобда келтирилган қонун моддалари шу ерда LexUZ ҳаволаси билан чиқади.",
      confirm: "Тасдиқлаш", change: "Ўзгартириш", save: "Сақлаш", cancel: "Бекор қилиш", unknown: "Билмайман",
      assumptions: "Тасдиқланган маълумотлар", nextStep: "Кейинги қадам", explanation: "Изоҳ",
      source: "Манба", officialSource: "Расмий манбани очиш", referrals: "Мурожаат учун манзиллар",
      draft: "ҚОРАЛАМА – юридик маслаҳат эмас", superseded: "Ўрнига янги жавоб берилди",
      retry: "Қайта уриниш", retryIn: "Қайта уринишгача: {seconds} сония",
      unavailable: "Хизмат вақтинча мавжуд эмас.",
      sessionReset: "Сессия муддати тугади. Маълумотларингизни қайта тасдиқланг.",
      invalid: "Сўровни қайта ишлаб бўлмади.", rateLimited: "Жуда кўп сўров юборилди. Бироз кутинг.",
      signInRequired: "Давом этиш учун ҳисобингизга киринг.", signIn: "Кириш", emailMethod: "Почта ва парол",
      signInFailed: "Кириш амалга ошмади. Қайта уриниб кўринг.",
      signInBlocked: "Google киришни тасдиқлади, лекин браузер уни сақламади. Бу сайт учун cookie файлларига рухсат беринг ва қайта уриниб кўринг.",
      signOut: "Чиқиш", checkingSignIn: "Кириш текширилмоқда…",
      introGeneral: "Ҳуқуқий саволингизни ўз сўзларингиз билан ёзинг.",
      levelsHeading: "Жавоб икки даражада берилади",
      levelHints: {
        guided: "Тўланмаган иш ҳақи ва нуқсонли харид. Жавобни кўриб чиқилган қоидалар ва сиз тасдиқлаган фактлар белгилайди.",
        general: "Бошқа саволлар. Жавобни тил модели LexUZ’дан топилган моддалар асосида ёзади, ҳар бир иқтибос текширилади.",
      },
      generalNotice: "Бу сизнинг ишингиз бўйича қарор эмас: топилган моддалар асосидаги умумий маълумот.",
      answerInComposer: "Жавобингизни савол майдонига ёзинг.",
    },
    auth: {
      signInTitle: "Huquqim AI’га кириш", signUpTitle: "Ҳисоб яратиш",
      lead: "Муаммоингизни ўз сўзларингиз билан ёзинг. Жавоб қонун моддасига таянади.",
      continueGoogle: "Google орқали давом этиш", or: "ёки",
      noAccount: "Ҳисобингиз йўқми?", toSignUp: "Рўйхатдан ўтинг", haveAccount: "Ҳисобингиз борми?", toSignIn: "Киринг",
      email: "Электрон почта", password: "Парол", newPassword: "Янги парол", name: "Исмингиз",
      passwordHint: "Камида 8 та белги.", showPassword: "Паролни кўрсатиш", forgot: "Паролни унутдингизми?",
      submitSignIn: "Кириш", submitSignUp: "Ҳисоб яратиш",
      verifyTitle: "Почтангизни тасдиқланг", codeSentTo: "{email} манзилига 6 хонали код юбордик. У 10 дақиқа амал қилади.",
      codeMissing: "Код келмаса, “Spam” жилдини текширинг. Бу манзил билан ҳисоб аллақачон бўлса, код юборилмайди: киринг ёки паролни тикланг.",
      code: "Тасдиқлаш коди", verify: "Тасдиқлаш", resend: "Кодни қайта юбориш", resendIn: "Қайта юбориш {seconds} сониядан кейин",
      back: "Орқага", resetTitle: "Паролни тиклаш", resetLead: "Почтангизни киритинг, тиклаш кодини юборамиз.",
      sendCode: "Код юбориш", resetSentTo: "{email} билан ҳисоб бўлса, унга 6 хонали код юбордик.",
      savePassword: "Сақлаш ва кириш", wrongCredentials: "Почта ёки парол нотўғри.",
      wrongCode: "Код нотўғри. Хатдаги кодни қайта текширинг.",
      codeExpired: "Бу код энди ишламайди: муддати ўтган ёки кўп марта хато киритилган. Янги код сўранг.",
      invalid: "Майдонларни текширинг: почта манзили тўғри, парол камида 8 та белгидан иборат бўлсин.", working: "Бажарилмоқда…",
    },
    fields: {
      journey: "Мавзу", general_question: "Саволингиз", general_follow_up: "Аниқлаштириш", payment_month: "Иш ҳақи ойи", payment_year: "Иш ҳақи йили", payment_status: "Тўлов ҳолати",
      dismissal_reported: "Ишдан бўшатилиш", defect_reported: "Нуқсон аниқланган", days_after_purchase: "Хариддан кейин ўтган кунлар",
      seller_type: "Сотувчи тури",
    },
    questions: {
      journey: "Қайси масала бўйича ёрдам керак?", general_question: "Саволингизни ўз сўзларингиз билан ёзинг.",
      general_follow_up: "Битта аниқлаштирувчи савол", payment_month: "Бу қайси ой учун иш ҳақи?",
      payment_year: "Бу қайси йил учун иш ҳақи?", payment_status: "Иш ҳақи қандай тўланган?",
      dismissal_reported: "Иш берувчи сизни ишдан бўшатганини тасдиқлайсизми?",
      defect_reported: "Маҳсулотда нуқсон аниқладингизми?", days_after_purchase: "Хариддан неча кун ўтиб нуқсонни пайқадингиз?",
      seller_type: "Маҳсулотни кимдан сотиб олдингиз?",
    },
    values: {
      none: "Тўланмаган", partial: "Қисман тўланган", full: "Тўлиқ тўланган", yes: "Ҳа", no: "Йўқ",
      business: "Дўкон ёки тадбиркор", private: "Жисмоний шахс", unknown: "Номаълум",
    },
    statuses: { proposed: "Таклиф қилинган", confirmed: "Тасдиқланган", corrected: "Тузатилган", unknown: "Номаълум" },
    states: { clarify: "Аниқлаштириш", guide: "Йўл-йўриқ", limited: "Йўл-йўриқ чекланган", professional_help: "Мутахассис ёрдами" },
    reasons: {
      citation_failed: "Манба иқтибосини текшириб бўлмади.", draft_disabled: "Бу ҳолат бўйича тасдиқланган йўл-йўриқ ҳали тайёр эмас.",
      evidence_missing: "Йўл-йўриқ учун керакли манба етишмайди.",
      general_abstain: "Бу саволга мос модда топилмади. Адвокат ёки юридик маслаҳат марказига мурожаат қилинг.",
      general_risk: "Саволингизда муддат, суд ёки бошқа жиддий оқибат бўлиши мумкин. Адвокат билан маслаҳатлашинг.",
      locale_unsupported: "Танланган тилда йўл-йўриқ мавжуд эмас.",
      no_matching_rule: "Бу ҳолат учун мос йўл-йўриқ топилмади.", predicates_false: "Тасдиқланган маълумотлар бу йўл-йўриққа мос келмади.",
      repeated_unknown: "Ҳозирча йўл-йўриқ бериш учун маълумот етарли эмас.",
      risk_dismissal: "Ишдан бўшатилиш масаласини мутахассис билан муҳокама қилинг.",
      temporal_unverified: "Манба шу даврда амал қилганини текшириб бўлмади.", withdrawn: "Бу йўл-йўриқнинг манбаси қайтариб олинди.",
    },
    journeys: { wages: "Иш ҳақи", purchase: "Харид", other: "Бошқа мавзу" },
    levels: { guided: "Аниқ ҳисоб-китоб", general: "Умумий ҳуқуқий маълумот" },
    months: ["Январ", "Феврал", "Март", "Апрел", "Май", "Июн", "Июл", "Август", "Сентабр", "Октабр", "Ноябр", "Декабр"],
  },
  ru: {
    copy: {
      heading: "Правовая справка",
      intro: "Опишите ситуацию с зарплатой или покупкой.",
      language: "Язык", message: "Ваша ситуация", placeholder: "Например, мне выплатили половину зарплаты за октябрь.",
      send: "Отправить", newCase: "Новая ситуация", sending: "Готовим ответ…", reviewFacts: "Данные о ситуации", factsEmpty: "Когда вы опишете ситуацию, её детали появятся здесь. Каждую можно подтвердить или изменить.", you: "Вы",
      emptyTitle: "Опишите ситуацию своими словами",
      emptyTips: ["Что произошло и кто участвует", "Когда это было: дата, месяц или год", "Что вы хотите узнать или что вас беспокоит"],
      currentCase: "Текущая ситуация", noCase: "Ситуации пока нет",
      tabOnly: "Разговор хранится только в этой вкладке: после перезагрузки он начнётся заново.",
      enterHint: "Enter отправляет, Shift + Enter переносит строку.", sources: "Источники", confirmedCount: "Подтверждено: {confirmed} из {total}",
      settings: "Настройки", close: "Закрыть", profile: "Профиль",
      interfaceLanguage: "Язык интерфейса", interfaceLanguageHint: "На этом языке показываются кнопки и подписи.",
      answerLanguage: "Язык ответа", answerLanguageHint: "Huquqim AI отвечает на том языке, на котором вы пишете: узбекском (латиница или кириллица) или русском.",
      privacy: "Конфиденциальность",
      general: "Общие", account: "Аккаунт", signInMethod: "Способ входа", answerAuto: "Автоматически",
      storedData: "Какие данные хранятся", conversations: "Разговоры",
      storedDataBody: "Для аккаунта хранятся только идентификатор Google, email и имя. Ваши вопросы и ответы не сохраняются.",
      placeholderGeneral: "Например, хозяин квартиры хочет выселить меня без предупреждения.", sourcesEmpty: "Статьи закона, на которые опирается ответ, появятся здесь со ссылкой на LexUZ.",
      confirm: "Подтвердить", change: "Изменить", save: "Сохранить", cancel: "Отмена", unknown: "Не знаю",
      assumptions: "Подтверждённые данные", nextStep: "Следующий шаг", explanation: "Пояснение",
      source: "Источник", officialSource: "Открыть официальный источник", referrals: "Куда обратиться",
      draft: "ЧЕРНОВИК – не юридическая консультация", superseded: "Заменено новым ответом",
      retry: "Повторить", retryIn: "Повторить можно через {seconds} сек.",
      unavailable: "Сервис временно недоступен.",
      sessionReset: "Срок действия сеанса истёк. Подтвердите данные заново.",
      invalid: "Не удалось обработать запрос.", rateLimited: "Слишком много запросов. Подождите немного.",
      signInRequired: "Чтобы продолжить, войдите в аккаунт.", signIn: "Войти", emailMethod: "Почта и пароль",
      signInFailed: "Не удалось войти. Попробуйте ещё раз.",
      signInBlocked: "Google подтвердил вход, но браузер его не сохранил. Разрешите cookie для этого сайта и попробуйте ещё раз.",
      signOut: "Выйти", checkingSignIn: "Проверяем вход…",
      introGeneral: "Опишите свой правовой вопрос своими словами.",
      levelsHeading: "Ответ бывает двух уровней",
      levelHints: {
        guided: "Невыплаченная зарплата и товар с недостатком. Ответ определяют проверенные правила и подтверждённые вами факты.",
        general: "Остальные вопросы. Ответ пишет языковая модель по статьям, найденным на LexUZ; каждая цитата проверяется.",
      },
      generalNotice: "Это не решение по вашему делу, а общая информация по найденным статьям.",
      answerInComposer: "Напишите ответ в поле для вопроса.",
    },
    auth: {
      signInTitle: "Вход в Huquqim AI", signUpTitle: "Создать аккаунт",
      lead: "Опишите проблему своими словами. Ответ опирается на статью закона.",
      continueGoogle: "Продолжить с Google", or: "или",
      noAccount: "Нет аккаунта?", toSignUp: "Зарегистрируйтесь", haveAccount: "Уже есть аккаунт?", toSignIn: "Войдите",
      email: "Электронная почта", password: "Пароль", newPassword: "Новый пароль", name: "Ваше имя",
      passwordHint: "Не менее 8 символов.", showPassword: "Показать пароль", forgot: "Забыли пароль?",
      submitSignIn: "Войти", submitSignUp: "Создать аккаунт",
      verifyTitle: "Подтвердите почту", codeSentTo: "Мы отправили 6-значный код на {email}. Он действует 10 минут.",
      codeMissing: "Если кода нет, проверьте папку «Спам». Если на этот адрес уже есть аккаунт, код не придёт: войдите или сбросьте пароль.",
      code: "Код подтверждения", verify: "Подтвердить", resend: "Отправить код ещё раз", resendIn: "Повторно через {seconds} с",
      back: "Назад", resetTitle: "Сброс пароля", resetLead: "Введите почту, и мы пришлём код для сброса.",
      sendCode: "Отправить код", resetSentTo: "Если на {email} есть аккаунт, мы отправили туда 6-значный код.",
      savePassword: "Сохранить и войти", wrongCredentials: "Неверная почта или пароль.",
      wrongCode: "Неверный код. Проверьте код в письме.",
      codeExpired: "Этот код больше не работает: истёк срок или он введён неверно слишком много раз. Запросите новый.",
      invalid: "Проверьте поля: нужен корректный адрес почты и пароль не короче 8 символов.", working: "Выполняется…",
    },
    fields: {
      journey: "Тема", general_question: "Ваш вопрос", general_follow_up: "Уточнение", payment_month: "Месяц начисления зарплаты", payment_year: "Год начисления зарплаты", payment_status: "Статус выплаты",
      dismissal_reported: "Увольнение", defect_reported: "Обнаружен недостаток", days_after_purchase: "Дней после покупки", seller_type: "Тип продавца",
    },
    questions: {
      journey: "По какой теме вам нужна помощь?", general_question: "Опишите вопрос своими словами.",
      general_follow_up: "Один уточняющий вопрос", payment_month: "За какой месяц начислена зарплата?",
      payment_year: "За какой год начислена зарплата?", payment_status: "В каком объёме выплатили зарплату?",
      dismissal_reported: "Подтверждаете, что работодатель вас уволил?",
      defect_reported: "Вы обнаружили недостаток товара?", days_after_purchase: "Через сколько дней после покупки вы обнаружили недостаток?",
      seller_type: "У кого вы купили товар?",
    },
    values: {
      none: "Не выплачена", partial: "Выплачена частично", full: "Выплачена полностью", yes: "Да", no: "Нет",
      business: "Магазин или предприниматель", private: "Частное лицо", unknown: "Неизвестно",
    },
    statuses: { proposed: "Предложено", confirmed: "Подтверждено", corrected: "Исправлено", unknown: "Неизвестно" },
    states: { clarify: "Уточнение", guide: "Рекомендации", limited: "Справка ограничена", professional_help: "Помощь специалиста" },
    reasons: {
      citation_failed: "Не удалось проверить цитату в источнике.", draft_disabled: "Проверенная справка для этой ситуации ещё не готова.",
      evidence_missing: "Для справки не хватает источника.",
      general_abstain: "Подходящая статья не найдена. Обратитесь к юристу или в центр юридической помощи.",
      general_risk: "В вашем вопросе могут быть сроки, суд или другие серьёзные последствия. Посоветуйтесь с юристом.",
      locale_unsupported: "Справка на выбранном языке недоступна.",
      no_matching_rule: "Для этой ситуации не нашлось подходящей справки.", predicates_false: "Подтверждённые данные не подходят для этой справки.",
      repeated_unknown: "Данных для справки пока недостаточно.", risk_dismissal: "Обсудите вопрос об увольнении со специалистом.",
      temporal_unverified: "Не удалось подтвердить, что источник действовал в этот период.", withdrawn: "Источник этой справки был отозван.",
    },
    journeys: { wages: "Зарплата", purchase: "Покупка", other: "Другая тема" },
    levels: { guided: "Точный расчёт", general: "Общая правовая информация" },
    months: ["Январь", "Февраль", "Март", "Апрель", "Май", "Июнь", "Июль", "Август", "Сентябрь", "Октябрь", "Ноябрь", "Декабрь"],
  },
} satisfies Record<Locale, Dictionary>;

export function valueLabel(dictionary: Dictionary, field: FactField, value: FactValue): string {
  if (typeof value === "string") return dictionary.values[value];
  if (field === "payment_month") return dictionary.months[value - 1] ?? String(value);
  return String(value);
}
