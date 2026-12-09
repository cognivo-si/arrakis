import type { Locale } from "./api";

// Verbatim passages from LexUZ source texts: wages and purchase open their articles in db/releases/demo-draft-r1;
// housing is the second paragraph of Civil Code part 2, Art. 615, from the related corpus (test/sources).
export const sources = {
  wages: {
    url: "https://lex.uz/uz/docs/-6257288",
    quote:
      "Xodimlarga ish haqi toʻlash muddatlari jamoa shartnomasida yoki ichki hujjatda, ular mavjud boʻlmaganda esa mehnat shartnomasida shart qilib koʻrsatilgan muddatlarda belgilanadi va har yarim oyda bir martadan kam boʻlishi mumkin emas.",
    opens: true,
    elided: false,
  },
  purchase: {
    url: "https://lex.uz/uz/docs/-4704",
    quote:
      "Nuqsonli tovar sotilganda isteʼmolchi, agar bu hol shartnoma tuzish paytida aytib oʻtilmagan boʻlsa, oʻz xohishiga qarab quyidagilardan birini talab qilishga haqli:",
    opens: true,
    elided: true,
  },
  housing: {
    url: "https://lex.uz/uz/docs/-180552",
    quote:
      "Uy-joyni ijaraga oluvchi oʻzi bilan birga doimiy yashaydigan boshqa fuqarolarning roziligi bilan ijaraga beruvchini uch oy avval yozma ravishda ogohlantirib, istalgan vaqtda ijara shartnomasini bekor qilishga haqli.",
    opens: false,
    elided: true,
  },
} as const;

interface Point {
  title: string;
  body: string;
}

interface Journey {
  title: string;
  body: string;
  asks: readonly string[];
  law: string;
}

export interface LandingCopy {
  switchLabel: string;
  nav: { how: string; journeys: string; approach: string; signIn: string };
  hero: { title: string; body: string; cta: string; secondary: string };
  sample: {
    label: string;
    write: string;
    confirm: string;
    law: string;
    message: string;
    facts: readonly { field: string; value: string }[];
    proposed: string;
    confirmed: string;
    act: string;
    article: string;
    open: string;
  };
  how: { title: string; body: string; points: readonly [Point, Point, Point, Point, Point] };
  journeys: { title: string; asksLabel: string; wages: Journey; purchase: Journey };
  approach: { title: string; points: readonly [Point, Point, Point] };
  close: { title: string; body: string };
  footer: { disclaimer: string; sources: string; rights: string };
}

interface Level {
  name: string;
  body: string;
}

/** Copy shown while general answers are enabled; every claim names the level it is true for. */
export interface GeneralLandingCopy extends LandingCopy {
  levels: {
    title: string;
    body: string;
    guided: Level;
    general: Level & { coverage: string };
  };
  generalSample: {
    label: string;
    question: string;
    answer: string;
    notice: string;
    act: string;
    article: string;
  };
}

export const switchNames: Record<Locale, string> = { uz_latn: "O‘z", uz_cyrl: "Ўз", ru: "Ру" };

export const landingCopy: Record<Locale, LandingCopy> = {
  uz_latn: {
    switchLabel: "Til",
    nav: { how: "Qanday ishlaydi", journeys: "Yo‘nalishlar", approach: "Yondashuv", signIn: "Kirish" },
    hero: {
      title: "Huquqingizni qonunning o‘z so‘zlari bilan biling.",
      body: "To‘lanmagan ish haqi yoki nuqsonli xarid: holatingizni yozing va aniq moddani oling.",
      cta: "Boshlash",
      secondary: "Qanday ishlashini ko‘ring",
    },
    sample: {
      label: "Namuna holat",
      write: "Siz yozasiz",
      confirm: "Siz tasdiqlaysiz",
      law: "Qonun javob beradi",
      message: "Oktabr oyligimning yarmini oldim.",
      facts: [
        { field: "Oy", value: "Oktabr" },
        { field: "Yil", value: "2026" },
        { field: "To‘lov", value: "Qisman" },
      ],
      proposed: "Taklif",
      confirmed: "Tasdiqlandi",
      act: "Mehnat kodeksi",
      article: "253-modda",
      open: "LexUZ’da ochish",
    },
    how: {
      title: "Har bir javob tekshiriladi",
      body: "Holatingizni oddiy so‘zlar bilan yozing. Huquqim AI taxmin qilmaydi: javob faqat siz tasdiqlagan faktlar va LexUZ’dagi rasmiy qonun matni asosida beriladi.",
      points: [
        { title: "Aniq manba", body: "Har bir xulosa LexUZ’dagi rasmiy matndan so‘zma-so‘z keltiriladi va havola bilan beriladi." },
        { title: "Faktlarni siz tasdiqlaysiz", body: "Yozganingizdan olingan har bir fakt tasdiqlanmaguncha taklif bo‘lib qoladi. Istalgan vaqtda o‘zgartirishingiz mumkin." },
        { title: "Bir vaqtda bitta savol", body: "Ma’lumot yetmasa, bitta savol beriladi. «Bilmayman» deb javob berish ham mumkin." },
        { title: "Jiddiy holatda mutaxassis", body: "Ishdan bo‘shatish kabi jiddiy vaziyatlarda Huquqim AI javob o‘rniga mutaxassisga yo‘naltiradi." },
        { title: "Shaxsiy", body: "Yozganingiz manzil satriga va brauzer xotirasiga yozilmaydi." },
      ],
    },
    journeys: {
      title: "Hozir ikki yo‘nalish",
      asksLabel: "Nimalar so‘raladi",
      wages: {
        title: "To‘lanmagan ish haqi",
        body: "Oylik umuman yoki qisman to‘lanmagan bo‘lsa.",
        asks: ["Qaysi oy va yil uchun", "Qancha to‘langan: umuman, qisman yoki to‘liq"],
        law: "Mehnat kodeksi, 253-modda",
      },
      purchase: {
        title: "Nuqsonli xarid",
        body: "Sotib olgan tovaringizda nuqson chiqqan bo‘lsa.",
        asks: ["Nuqson aniqlanganmi", "Xariddan beri necha kun o‘tgan", "Sotuvchi tadbirkormi yoki jismoniy shaxs"],
        law: "Isteʼmolchilarning huquqlarini himoya qilish toʻgʻrisidagi Qonun, 13-modda",
      },
    },
    approach: {
      title: "Qoidalar tekshirilgan ma’lumot, taxmin emas",
      points: [
        { title: "Qoidalar ma’lumot sifatida", body: "Har bir huquqiy qoida alohida saqlanadi, ko‘rib chiqiladi va versiyalanadi. Javobni til modeli emas, shu qoidalar belgilaydi." },
        { title: "Iqtibos tekshiruvi", body: "Javobdagi har bir iqtibos o‘sha so‘rovda yuklangan rasmiy matn bilan harfma-harf solishtiriladi. Mos kelmasa, xulosa olib tashlanadi." },
        { title: "Model faqat taklif qiladi", body: "Sun’iy intellekt matningizdan faktlarni taklif qiladi, xolos. Qaror va iqtibos qoidalar hamda siz tasdiqlagan faktlarga tayanadi." },
      ],
    },
    close: { title: "Holatingizni hoziroq aniqlang", body: "Hisobingizga kiring va holatingizni o‘z so‘zlaringiz bilan yozing." },
    footer: {
      disclaimer: "Huquqim AI umumiy huquqiy ma’lumot beradi va advokat maslahatini almashtirmaydi.",
      sources: "Qonun matnlari: LexUZ, O‘zbekiston Respublikasi Qonunchilik ma’lumotlari milliy bazasi.",
      rights: "© 2026 Cognivo Inc.",
    },
  },
  uz_cyrl: {
    switchLabel: "Тил",
    nav: { how: "Қандай ишлайди", journeys: "Йўналишлар", approach: "Ёндашув", signIn: "Кириш" },
    hero: {
      title: "Ҳуқуқингизни қонуннинг ўз сўзлари билан билинг.",
      body: "Тўланмаган иш ҳақи ёки нуқсонли харид: ҳолатингизни ёзинг ва аниқ моддани олинг.",
      cta: "Бошлаш",
      secondary: "Қандай ишлашини кўринг",
    },
    sample: {
      label: "Намуна ҳолат",
      write: "Сиз ёзасиз",
      confirm: "Сиз тасдиқлайсиз",
      law: "Қонун жавоб беради",
      message: "Октябрь ойлигимнинг ярмини олдим.",
      facts: [
        { field: "Ой", value: "Октябрь" },
        { field: "Йил", value: "2026" },
        { field: "Тўлов", value: "Қисман" },
      ],
      proposed: "Таклиф",
      confirmed: "Тасдиқланди",
      act: "Меҳнат кодекси",
      article: "253-модда",
      open: "LexUZ’да очиш",
    },
    how: {
      title: "Ҳар бир жавоб текширилади",
      body: "Ҳолатингизни оддий сўзлар билан ёзинг. Huquqim AI тахмин қилмайди: жавоб фақат сиз тасдиқлаган фактлар ва LexUZ’даги расмий қонун матни асосида берилади.",
      points: [
        { title: "Аниқ манба", body: "Ҳар бир хулоса LexUZ’даги расмий матндан сўзма-сўз келтирилади ва ҳавола билан берилади." },
        { title: "Фактларни сиз тасдиқлайсиз", body: "Ёзганингиздан олинган ҳар бир факт тасдиқланмагунча таклиф бўлиб қолади. Исталган вақтда ўзгартиришингиз мумкин." },
        { title: "Бир вақтда битта савол", body: "Маълумот етмаса, битта савол берилади. «Билмайман» деб жавоб бериш ҳам мумкин." },
        { title: "Жиддий ҳолатда мутахассис", body: "Ишдан бўшатиш каби жиддий вазиятларда Huquqim AI жавоб ўрнига мутахассисга йўналтиради." },
        { title: "Шахсий", body: "Ёзганингиз манзил сатрига ва браузер хотирасига ёзилмайди." },
      ],
    },
    journeys: {
      title: "Ҳозир икки йўналиш",
      asksLabel: "Нималар сўралади",
      wages: {
        title: "Тўланмаган иш ҳақи",
        body: "Ойлик умуман ёки қисман тўланмаган бўлса.",
        asks: ["Қайси ой ва йил учун", "Қанча тўланган: умуман, қисман ёки тўлиқ"],
        law: "Меҳнат кодекси, 253-модда",
      },
      purchase: {
        title: "Нуқсонли харид",
        body: "Сотиб олган товарингизда нуқсон чиққан бўлса.",
        asks: ["Нуқсон аниқланганми", "Хариддан бери неча кун ўтган", "Сотувчи тадбиркорми ёки жисмоний шахс"],
        law: "Истеъмолчиларнинг ҳуқуқларини ҳимоя қилиш тўғрисидаги Қонун, 13-модда",
      },
    },
    approach: {
      title: "Қоидалар текширилган маълумот, тахмин эмас",
      points: [
        { title: "Қоидалар маълумот сифатида", body: "Ҳар бир ҳуқуқий қоида алоҳида сақланади, кўриб чиқилади ва версияланади. Жавобни тил модели эмас, шу қоидалар белгилайди." },
        { title: "Иқтибос текшируви", body: "Жавобдаги ҳар бир иқтибос ўша сўровда юкланган расмий матн билан ҳарфма-ҳарф солиштирилади. Мос келмаса, хулоса олиб ташланади." },
        { title: "Модел фақат таклиф қилади", body: "Сунъий интеллект матнингиздан фактларни таклиф қилади, холос. Қарор ва иқтибос қоидалар ҳамда сиз тасдиқлаган фактларга таянади." },
      ],
    },
    close: { title: "Ҳолатингизни ҳозироқ аниқланг", body: "Ҳисобингизга киринг ва ҳолатингизни ўз сўзларингиз билан ёзинг." },
    footer: {
      disclaimer: "Huquqim AI умумий ҳуқуқий маълумот беради ва адвокат маслаҳатини алмаштирмайди.",
      sources: "Қонун матнлари: LexUZ, Ўзбекистон Республикаси Қонунчилик маълумотлари миллий базаси.",
      rights: "© 2026 Cognivo Inc.",
    },
  },
  ru: {
    switchLabel: "Язык",
    nav: { how: "Как это работает", journeys: "Направления", approach: "Подход", signIn: "Войти" },
    hero: {
      title: "Узнайте свои права словами самого закона.",
      body: "Невыплаченная зарплата или брак в покупке: опишите ситуацию и получите точную статью.",
      cta: "Начать",
      secondary: "Посмотреть, как это работает",
    },
    sample: {
      label: "Пример",
      write: "Вы пишете",
      confirm: "Вы подтверждаете",
      law: "Отвечает закон",
      message: "Получил только половину зарплаты за октябрь.",
      facts: [
        { field: "Месяц", value: "Октябрь" },
        { field: "Год", value: "2026" },
        { field: "Оплата", value: "Частично" },
      ],
      proposed: "Предложено",
      confirmed: "Подтверждено",
      act: "Трудовой кодекс",
      article: "Статья 253",
      open: "Открыть на LexUZ",
    },
    how: {
      title: "Каждый ответ проверяется",
      body: "Опишите ситуацию простыми словами. Huquqim AI не угадывает: ответ строится только на подтверждённых вами фактах и официальном тексте закона на LexUZ.",
      points: [
        { title: "Точный источник", body: "Каждый вывод сопровождается дословной цитатой из официального текста на LexUZ и ссылкой на него." },
        { title: "Факты подтверждаете вы", body: "Каждый факт из вашего описания остаётся предложением, пока вы его не подтвердите. Его можно изменить в любой момент." },
        { title: "Один вопрос за раз", body: "Если данных не хватает, задаётся один вопрос. Можно ответить «Не знаю»." },
        { title: "В серьёзных случаях — специалист", body: "В серьёзных ситуациях, например при увольнении, Huquqim AI не отвечает сам, а направляет к специалисту." },
        { title: "Конфиденциально", body: "Ваш текст не попадает в адресную строку и не сохраняется в памяти браузера." },
      ],
    },
    journeys: {
      title: "Сейчас доступны два направления",
      asksLabel: "Что мы спросим",
      wages: {
        title: "Невыплаченная зарплата",
        body: "Зарплату не выплатили полностью или частично.",
        asks: ["За какой месяц и год", "Сколько выплачено: ничего, часть или всё"],
        law: "Трудовой кодекс, статья 253",
      },
      purchase: {
        title: "Товар с недостатком",
        body: "В купленном товаре обнаружился недостаток.",
        asks: ["Обнаружен ли недостаток", "Сколько дней прошло с покупки", "Продавец — предприниматель или частное лицо"],
        law: "Закон «О защите прав потребителей», статья 13",
      },
    },
    approach: {
      title: "Правила — проверенные данные, а не догадки",
      points: [
        { title: "Правила как данные", body: "Каждое правовое правило хранится отдельно, проходит проверку и имеет версию. Ответ определяют эти правила, а не языковая модель." },
        { title: "Проверка цитат", body: "Каждая цитата в ответе посимвольно сверяется с официальным текстом, загруженным для этого запроса. Если не совпадает, вывод удаляется." },
        { title: "Модель только предлагает", body: "ИИ лишь предлагает факты из вашего текста. Решение и цитата опираются на правила и подтверждённые вами факты." },
      ],
    },
    close: { title: "Разберитесь в своей ситуации прямо сейчас", body: "Войдите в аккаунт и опишите ситуацию своими словами." },
    footer: {
      disclaimer: "Huquqim AI даёт общую правовую информацию и не заменяет консультацию юриста.",
      sources: "Тексты законов: LexUZ, Национальная база данных законодательства Республики Узбекистан.",
      rights: "© 2026 Cognivo Inc.",
    },
  },
};

export const generalLandingCopy: Record<Locale, GeneralLandingCopy> = {
  uz_latn: {
    switchLabel: "Til",
    nav: { how: "Qanday ishlaydi", journeys: "Darajalar", approach: "Yondashuv", signIn: "Kirish" },
    hero: {
      title: "Huquqiy savolingizga qonun matni asosida javob.",
      body: "Istalgan huquqiy savolni yozing. Ish haqi va xarid bo‘yicha aniq hisob-kitob, boshqa mavzularda LexUZ moddalariga tayangan umumiy ma’lumot olasiz.",
      cta: "Boshlash",
      secondary: "Qanday ishlashini ko‘ring",
    },
    sample: { ...landingCopy.uz_latn.sample, label: "Namuna: aniq hisob-kitob" },
    how: {
      title: "Har bir iqtibos tekshiriladi",
      body: "Savolingizni oddiy so‘zlar bilan yozing. Aniq hisob-kitobda javob siz tasdiqlagan faktlar va ko‘rib chiqilgan qoidalarga tayanadi. Umumiy ma’lumotda javobni til modeli topilgan moddalar asosida yozadi. Ikkala darajada ham iqtiboslar LexUZ’dagi rasmiy matn bilan solishtiriladi.",
      points: [
        { title: "Aniq manba", body: "Ikkala darajada ham har bir xulosa LexUZ’dagi rasmiy matndan so‘zma-so‘z iqtibos va havola bilan beriladi." },
        { title: "Faktlarni siz tasdiqlaysiz", body: "Aniq hisob-kitobda yozganingizdan olingan har bir fakt tasdiqlanmaguncha taklif bo‘lib qoladi. Istalgan vaqtda o‘zgartirishingiz mumkin." },
        { title: "Bir vaqtda bitta savol", body: "Ma’lumot yetmasa, bitta savol beriladi. Umumiy ma’lumotda ko‘pi bilan bitta aniqlashtiruvchi savol bo‘ladi. «Bilmayman» deb javob berish ham mumkin." },
        { title: "Jiddiy holatda mutaxassis", body: "Ishdan bo‘shatish, sud yoki muddat kabi jiddiy vaziyatlarda javob o‘rniga mutaxassisga yo‘naltiriladi. Mos modda topilmasa, Huquqim AI buni ochiq aytadi va advokatga murojaat qilishni tavsiya qiladi." },
        landingCopy.uz_latn.how.points[4],
      ],
    },
    journeys: { ...landingCopy.uz_latn.journeys, title: "Aniq hisob-kitob: hozir ikki holat" },
    approach: {
      title: "Qayerda qoida, qayerda model",
      points: [
        { title: "Aniq hisob-kitobda qoidalar hal qiladi", body: "Ish haqi va xarid bo‘yicha har bir huquqiy qoida alohida saqlanadi, ko‘rib chiqiladi va versiyalanadi. Bu darajada javobni til modeli emas, shu qoidalar belgilaydi." },
        { title: "Iqtibos tekshiruvi", body: "Ikkala darajada ham javobdagi har bir iqtibos o‘sha so‘rovda yuklangan rasmiy matn bilan harfma-harf solishtiriladi. Mos kelmasa, xulosa olib tashlanadi." },
        { title: "Umumiy ma’lumotda javobni model yozadi", body: "Boshqa savollarda javobni til modeli topilgan moddalar asosida yozadi. Model javob bera olmasa yoki xavf belgisini qo‘ysa, sizni mutaxassisga yo‘naltiramiz." },
      ],
    },
    close: { title: "Savolingizni hoziroq yozing", body: "Hisobingizga kiring va savolingizni o‘z so‘zlaringiz bilan yozing." },
    footer: landingCopy.uz_latn.footer,
    levels: {
      title: "Javobning ikki darajasi",
      body: "Huquqim AI har bir javobda uning darajasini ko‘rsatadi.",
      guided: { name: "Aniq hisob-kitob", body: "To‘lanmagan ish haqi va nuqsonli xarid. Javobni ko‘rib chiqilgan qoidalar va siz tasdiqlagan faktlar belgilaydi." },
      general: {
        name: "Umumiy huquqiy ma’lumot",
        body: "Boshqa har qanday savol. Javobni til modeli LexUZ’dan topilgan moddalar asosida yozadi. Bu sizning ishingiz bo‘yicha qaror emas.",
        coverage: "Hozircha manbalar: Fuqarolik, Mehnat, Oila va Uy-joy kodekslari hamda Isteʼmolchilarning huquqlarini himoya qilish toʻgʻrisidagi Qonun. Mos modda topilmasa, buni ochiq aytamiz.",
      },
    },
    generalSample: {
      label: "Namuna: umumiy huquqiy ma’lumot",
      question: "Kvartirani ijaraga olganman. Shartnomani muddatidan oldin bekor qilsam bo‘ladimi?",
      answer: "Ijarachi birga doimiy yashaydigan fuqarolarning roziligi bilan uy egasini uch oy oldin yozma ogohlantirib, shartnomani istalgan vaqtda bekor qilishi mumkin.",
      notice: "Bu sizning ishingiz bo‘yicha qaror emas.",
      act: "Fuqarolik kodeksi (ikkinchi qism)",
      article: "615-modda",
    },
  },
  uz_cyrl: {
    switchLabel: "Тил",
    nav: { how: "Қандай ишлайди", journeys: "Даражалар", approach: "Ёндашув", signIn: "Кириш" },
    hero: {
      title: "Ҳуқуқий саволингизга қонун матни асосида жавоб.",
      body: "Исталган ҳуқуқий саволни ёзинг. Иш ҳақи ва харид бўйича аниқ ҳисоб-китоб, бошқа мавзуларда LexUZ моддаларига таянган умумий маълумот оласиз.",
      cta: "Бошлаш",
      secondary: "Қандай ишлашини кўринг",
    },
    sample: { ...landingCopy.uz_cyrl.sample, label: "Намуна: аниқ ҳисоб-китоб" },
    how: {
      title: "Ҳар бир иқтибос текширилади",
      body: "Саволингизни оддий сўзлар билан ёзинг. Аниқ ҳисоб-китобда жавоб сиз тасдиқлаган фактлар ва кўриб чиқилган қоидаларга таянади. Умумий маълумотда жавобни тил модели топилган моддалар асосида ёзади. Иккала даражада ҳам иқтибослар LexUZ’даги расмий матн билан солиштирилади.",
      points: [
        { title: "Аниқ манба", body: "Иккала даражада ҳам ҳар бир хулоса LexUZ’даги расмий матндан сўзма-сўз иқтибос ва ҳавола билан берилади." },
        { title: "Фактларни сиз тасдиқлайсиз", body: "Аниқ ҳисоб-китобда ёзганингиздан олинган ҳар бир факт тасдиқланмагунча таклиф бўлиб қолади. Исталган вақтда ўзгартиришингиз мумкин." },
        { title: "Бир вақтда битта савол", body: "Маълумот етмаса, битта савол берилади. Умумий маълумотда кўпи билан битта аниқлаштирувчи савол бўлади. «Билмайман» деб жавоб бериш ҳам мумкин." },
        { title: "Жиддий ҳолатда мутахассис", body: "Ишдан бўшатиш, суд ёки муддат каби жиддий вазиятларда жавоб ўрнига мутахассисга йўналтирилади. Мос модда топилмаса, Huquqim AI буни очиқ айтади ва адвокатга мурожаат қилишни тавсия қилади." },
        landingCopy.uz_cyrl.how.points[4],
      ],
    },
    journeys: { ...landingCopy.uz_cyrl.journeys, title: "Аниқ ҳисоб-китоб: ҳозир икки ҳолат" },
    approach: {
      title: "Қаерда қоида, қаерда модел",
      points: [
        { title: "Аниқ ҳисоб-китобда қоидалар ҳал қилади", body: "Иш ҳақи ва харид бўйича ҳар бир ҳуқуқий қоида алоҳида сақланади, кўриб чиқилади ва версияланади. Бу даражада жавобни тил модели эмас, шу қоидалар белгилайди." },
        { title: "Иқтибос текшируви", body: "Иккала даражада ҳам жавобдаги ҳар бир иқтибос ўша сўровда юкланган расмий матн билан ҳарфма-ҳарф солиштирилади. Мос келмаса, хулоса олиб ташланади." },
        { title: "Умумий маълумотда жавобни модел ёзади", body: "Бошқа саволларда жавобни тил модели топилган моддалар асосида ёзади. Модел жавоб бера олмаса ёки хавф белгисини қўйса, сизни мутахассисга йўналтирамиз." },
      ],
    },
    close: { title: "Саволингизни ҳозироқ ёзинг", body: "Ҳисобингизга киринг ва саволингизни ўз сўзларингиз билан ёзинг." },
    footer: landingCopy.uz_cyrl.footer,
    levels: {
      title: "Жавобнинг икки даражаси",
      body: "Huquqim AI ҳар бир жавобда унинг даражасини кўрсатади.",
      guided: { name: "Аниқ ҳисоб-китоб", body: "Тўланмаган иш ҳақи ва нуқсонли харид. Жавобни кўриб чиқилган қоидалар ва сиз тасдиқлаган фактлар белгилайди." },
      general: {
        name: "Умумий ҳуқуқий маълумот",
        body: "Бошқа ҳар қандай савол. Жавобни тил модели LexUZ’дан топилган моддалар асосида ёзади. Бу сизнинг ишингиз бўйича қарор эмас.",
        coverage: "Ҳозирча манбалар: Фуқаролик, Меҳнат, Оила ва Уй-жой кодекслари ҳамда Истеъмолчиларнинг ҳуқуқларини ҳимоя қилиш тўғрисидаги Қонун. Мос модда топилмаса, буни очиқ айтамиз.",
      },
    },
    generalSample: {
      label: "Намуна: умумий ҳуқуқий маълумот",
      question: "Квартирани ижарага олганман. Шартномани муддатидан олдин бекор қилсам бўладими?",
      answer: "Ижарачи бирга доимий яшайдиган фуқароларнинг розилиги билан уй эгасини уч ой олдин ёзма огоҳлантириб, шартномани исталган вақтда бекор қилиши мумкин.",
      notice: "Бу сизнинг ишингиз бўйича қарор эмас.",
      act: "Фуқаролик кодекси (иккинчи қисм)",
      article: "615-модда",
    },
  },
  ru: {
    switchLabel: "Язык",
    nav: { how: "Как это работает", journeys: "Уровни", approach: "Подход", signIn: "Войти" },
    hero: {
      title: "Ответ на правовой вопрос по тексту закона.",
      body: "Задайте любой правовой вопрос. По зарплате и покупкам — точный расчёт, по другим темам — общая информация со ссылками на статьи LexUZ.",
      cta: "Начать",
      secondary: "Посмотреть, как это работает",
    },
    sample: { ...landingCopy.ru.sample, label: "Пример: точный расчёт" },
    how: {
      title: "Каждая цитата проверяется",
      body: "Опишите вопрос простыми словами. В точном расчёте ответ опирается на подтверждённые вами факты и проверенные правила. В общей информации ответ пишет языковая модель по найденным статьям. На обоих уровнях цитаты сверяются с официальным текстом на LexUZ.",
      points: [
        { title: "Точный источник", body: "На обоих уровнях каждый вывод сопровождается дословной цитатой из официального текста на LexUZ и ссылкой на него." },
        { title: "Факты подтверждаете вы", body: "В точном расчёте каждый факт из вашего описания остаётся предложением, пока вы его не подтвердите. Его можно изменить в любой момент." },
        { title: "Один вопрос за раз", body: "Если данных не хватает, задаётся один вопрос. В общей информации — не больше одного уточняющего вопроса. Можно ответить «Не знаю»." },
        { title: "В серьёзных случаях — специалист", body: "При увольнении, суде, сроках и других серьёзных ситуациях вместо ответа вы получите направление к специалисту. Если подходящая статья не найдена, Huquqim AI скажет об этом прямо и посоветует обратиться к юристу." },
        landingCopy.ru.how.points[4],
      ],
    },
    journeys: { ...landingCopy.ru.journeys, title: "Точный расчёт: пока две ситуации" },
    approach: {
      title: "Где правила, а где модель",
      points: [
        { title: "В точном расчёте решают правила", body: "Каждое правило по зарплате и покупкам хранится отдельно, проходит проверку и имеет версию. На этом уровне ответ определяют эти правила, а не языковая модель." },
        { title: "Проверка цитат", body: "На обоих уровнях каждая цитата в ответе посимвольно сверяется с официальным текстом, загруженным для этого запроса. Если не совпадает, вывод удаляется." },
        { title: "Общую информацию пишет модель", body: "По другим вопросам ответ пишет языковая модель на основе найденных статей. Если модель не может ответить или отмечает риск, мы направим вас к специалисту." },
      ],
    },
    close: { title: "Задайте вопрос прямо сейчас", body: "Войдите в аккаунт и опишите вопрос своими словами." },
    footer: landingCopy.ru.footer,
    levels: {
      title: "Два уровня ответа",
      body: "Huquqim AI показывает уровень у каждого ответа.",
      guided: { name: "Точный расчёт", body: "Невыплаченная зарплата и товар с недостатком. Ответ определяют проверенные правила и подтверждённые вами факты." },
      general: {
        name: "Общая правовая информация",
        body: "Любой другой вопрос. Ответ пишет языковая модель по статьям, найденным на LexUZ. Это не решение по вашему делу.",
        coverage: "Пока источники: Гражданский, Трудовой, Семейный и Жилищный кодексы и Закон «О защите прав потребителей». Если подходящей статьи нет, мы скажем об этом прямо.",
      },
    },
    generalSample: {
      label: "Пример: общая правовая информация",
      question: "Я снимаю квартиру. Могу ли я расторгнуть договор досрочно?",
      answer: "Наниматель может в любое время расторгнуть договор, письменно предупредив наймодателя за три месяца и получив согласие постоянно проживающих с ним граждан.",
      notice: "Это не решение по вашему делу.",
      act: "Гражданский кодекс (часть вторая)",
      article: "Статья 615",
    },
  },
};

/** Copy for GUIDED_ANSWERS=false: every question gets a general answer, so nothing here promises calculations or fact checks. */
export interface GeneralOnlyLandingCopy {
  switchLabel: string;
  nav: { how: string; coverage: string; approach: string; signIn: string };
  hero: { title: string; body: string; cta: string; secondary: string };
  sample: {
    label: string;
    write: string;
    answer: string;
    question: string;
    claim: string;
    notice: string;
    act: string;
    article: string;
    open: string;
  };
  how: { title: string; body: string; points: readonly [Point, Point, Point, Point, Point] };
  coverage: { title: string; body: string; acts: readonly string[]; missing: string };
  approach: { title: string; points: readonly [Point, Point, Point] };
  close: { title: string; body: string };
  footer: LandingCopy["footer"];
}

export const generalOnlyLandingCopy: Record<Locale, GeneralOnlyLandingCopy> = {
  uz_latn: {
    switchLabel: "Til",
    nav: { how: "Qanday ishlaydi", coverage: "Qamrov", approach: "Yondashuv", signIn: "Kirish" },
    hero: {
      title: generalLandingCopy.uz_latn.hero.title,
      body: "Muammoingizni o‘z so‘zlaringiz bilan yozing. Javob LexUZ’dagi moddalarga tayanadi va har bir iqtibos rasmiy matn bilan tekshiriladi.",
      cta: landingCopy.uz_latn.hero.cta,
      secondary: landingCopy.uz_latn.hero.secondary,
    },
    sample: {
      label: "Namuna savol", write: "Siz yozasiz", answer: "Huquqim AI javob beradi",
      question: generalLandingCopy.uz_latn.generalSample.question, claim: generalLandingCopy.uz_latn.generalSample.answer,
      notice: generalLandingCopy.uz_latn.generalSample.notice, act: generalLandingCopy.uz_latn.generalSample.act,
      article: generalLandingCopy.uz_latn.generalSample.article, open: landingCopy.uz_latn.sample.open,
    },
    how: {
      title: "Har bir iqtibos tekshiriladi",
      body: "Savolingizni oddiy so‘zlar bilan yozing. Javobni til modeli LexUZ’dan topilgan moddalar asosida yozadi, keyin har bir iqtibos rasmiy matn bilan solishtiriladi.",
      points: [
        { title: "Aniq manba", body: "Har bir xulosa LexUZ’dagi rasmiy matndan so‘zma-so‘z iqtibos va havola bilan beriladi." },
        { title: "Iqtibos tekshiruvi", body: "Iqtibos rasmiy matn bilan harfma-harf mos kelmasa, xulosa javobdan olib tashlanadi." },
        { title: "Kerak bo‘lsa, bitta savol", body: "Ma’lumot yetmasa, ko‘pi bilan bitta aniqlashtiruvchi savol beriladi. «Bilmayman» deb javob berish ham mumkin." },
        { title: "Jiddiy holatda mutaxassis", body: "Sud, muddat yoki ishdan bo‘shatish kabi jiddiy vaziyatlarda javob o‘rniga mutaxassisga yo‘naltiriladi. Mos modda topilmasa, Huquqim AI buni ochiq aytadi." },
        landingCopy.uz_latn.how.points[4],
      ],
    },
    coverage: {
      title: "Nimalar haqida so‘rash mumkin",
      body: "Istalgan huquqiy savol. Hozircha javoblar quyidagi manbalarga tayanadi:",
      acts: ["Fuqarolik kodeksi", "Mehnat kodeksi", "Oila kodeksi", "Uy-joy kodeksi", "Isteʼmolchilarning huquqlarini himoya qilish toʻgʻrisidagi Qonun"],
      missing: "Savolingizga mos modda topilmasa, buni ochiq aytamiz va advokatga murojaat qilishni tavsiya qilamiz.",
    },
    approach: {
      title: "Javobni model yozadi, manbani qonun beradi",
      points: [
        { title: "Model moddalarga tayanadi", body: "Javobni til modeli savolingiz bo‘yicha LexUZ’dan topilgan moddalar asosida yozadi. Bu umumiy huquqiy ma’lumot, sizning ishingiz bo‘yicha qaror emas." },
        landingCopy.uz_latn.approach.points[1],
        { title: "Javob bo‘lmasa, mutaxassis", body: "Model javob bera olmasa yoki xavf belgisini qo‘ysa, javob o‘rniga sizni mutaxassisga yo‘naltiramiz." },
      ],
    },
    close: { title: generalLandingCopy.uz_latn.close.title, body: generalLandingCopy.uz_latn.close.body },
    footer: landingCopy.uz_latn.footer,
  },
  uz_cyrl: {
    switchLabel: "Тил",
    nav: { how: "Қандай ишлайди", coverage: "Қамров", approach: "Ёндашув", signIn: "Кириш" },
    hero: {
      title: generalLandingCopy.uz_cyrl.hero.title,
      body: "Муаммоингизни ўз сўзларингиз билан ёзинг. Жавоб LexUZ’даги моддаларга таянади ва ҳар бир иқтибос расмий матн билан текширилади.",
      cta: landingCopy.uz_cyrl.hero.cta,
      secondary: landingCopy.uz_cyrl.hero.secondary,
    },
    sample: {
      label: "Намуна савол", write: "Сиз ёзасиз", answer: "Huquqim AI жавоб беради",
      question: generalLandingCopy.uz_cyrl.generalSample.question, claim: generalLandingCopy.uz_cyrl.generalSample.answer,
      notice: generalLandingCopy.uz_cyrl.generalSample.notice, act: generalLandingCopy.uz_cyrl.generalSample.act,
      article: generalLandingCopy.uz_cyrl.generalSample.article, open: landingCopy.uz_cyrl.sample.open,
    },
    how: {
      title: "Ҳар бир иқтибос текширилади",
      body: "Саволингизни оддий сўзлар билан ёзинг. Жавобни тил модели LexUZ’дан топилган моддалар асосида ёзади, кейин ҳар бир иқтибос расмий матн билан солиштирилади.",
      points: [
        { title: "Аниқ манба", body: "Ҳар бир хулоса LexUZ’даги расмий матндан сўзма-сўз иқтибос ва ҳавола билан берилади." },
        { title: "Иқтибос текшируви", body: "Иқтибос расмий матн билан ҳарфма-ҳарф мос келмаса, хулоса жавобдан олиб ташланади." },
        { title: "Керак бўлса, битта савол", body: "Маълумот етмаса, кўпи билан битта аниқлаштирувчи савол берилади. «Билмайман» деб жавоб бериш ҳам мумкин." },
        { title: "Жиддий ҳолатда мутахассис", body: "Суд, муддат ёки ишдан бўшатиш каби жиддий вазиятларда жавоб ўрнига мутахассисга йўналтирилади. Мос модда топилмаса, Huquqim AI буни очиқ айтади." },
        landingCopy.uz_cyrl.how.points[4],
      ],
    },
    coverage: {
      title: "Нималар ҳақида сўраш мумкин",
      body: "Исталган ҳуқуқий савол. Ҳозирча жавоблар қуйидаги манбаларга таянади:",
      acts: ["Фуқаролик кодекси", "Меҳнат кодекси", "Оила кодекси", "Уй-жой кодекси", "Истеъмолчиларнинг ҳуқуқларини ҳимоя қилиш тўғрисидаги Қонун"],
      missing: "Саволингизга мос модда топилмаса, буни очиқ айтамиз ва адвокатга мурожаат қилишни тавсия қиламиз.",
    },
    approach: {
      title: "Жавобни модел ёзади, манбани қонун беради",
      points: [
        { title: "Модел моддаларга таянади", body: "Жавобни тил модели саволингиз бўйича LexUZ’дан топилган моддалар асосида ёзади. Бу умумий ҳуқуқий маълумот, сизнинг ишингиз бўйича қарор эмас." },
        landingCopy.uz_cyrl.approach.points[1],
        { title: "Жавоб бўлмаса, мутахассис", body: "Модел жавоб бера олмаса ёки хавф белгисини қўйса, жавоб ўрнига сизни мутахассисга йўналтирамиз." },
      ],
    },
    close: { title: generalLandingCopy.uz_cyrl.close.title, body: generalLandingCopy.uz_cyrl.close.body },
    footer: landingCopy.uz_cyrl.footer,
  },
  ru: {
    switchLabel: "Язык",
    nav: { how: "Как это работает", coverage: "Охват", approach: "Подход", signIn: "Войти" },
    hero: {
      title: generalLandingCopy.ru.hero.title,
      body: "Опишите проблему своими словами. Ответ опирается на статьи LexUZ, а каждая цитата сверяется с официальным текстом.",
      cta: landingCopy.ru.hero.cta,
      secondary: landingCopy.ru.hero.secondary,
    },
    sample: {
      label: "Пример вопроса", write: "Вы пишете", answer: "Huquqim AI отвечает",
      question: generalLandingCopy.ru.generalSample.question, claim: generalLandingCopy.ru.generalSample.answer,
      notice: generalLandingCopy.ru.generalSample.notice, act: generalLandingCopy.ru.generalSample.act,
      article: generalLandingCopy.ru.generalSample.article, open: landingCopy.ru.sample.open,
    },
    how: {
      title: "Каждая цитата проверяется",
      body: "Опишите вопрос простыми словами. Ответ пишет языковая модель по статьям, найденным на LexUZ, а затем каждая цитата сверяется с официальным текстом.",
      points: [
        { title: "Точный источник", body: "Каждый вывод сопровождается дословной цитатой из официального текста на LexUZ и ссылкой на него." },
        { title: "Проверка цитат", body: "Если цитата посимвольно не совпадает с официальным текстом, вывод удаляется из ответа." },
        { title: "Если нужно — один вопрос", body: "Если данных не хватает, задаётся не больше одного уточняющего вопроса. Можно ответить «Не знаю»." },
        { title: "В серьёзных случаях — специалист", body: "При суде, сроках, увольнении и других серьёзных ситуациях вместо ответа вы получите направление к специалисту. Если подходящая статья не найдена, Huquqim AI скажет об этом прямо." },
        landingCopy.ru.how.points[4],
      ],
    },
    coverage: {
      title: "О чём можно спросить",
      body: "О любом правовом вопросе. Пока ответы опираются на эти источники:",
      acts: ["Гражданский кодекс", "Трудовой кодекс", "Семейный кодекс", "Жилищный кодекс", "Закон «О защите прав потребителей»"],
      missing: "Если подходящей статьи нет, мы скажем об этом прямо и посоветуем обратиться к юристу.",
    },
    approach: {
      title: "Ответ пишет модель, источник даёт закон",
      points: [
        { title: "Модель опирается на статьи", body: "Ответ пишет языковая модель по статьям, найденным на LexUZ по вашему вопросу. Это общая правовая информация, а не решение по вашему делу." },
        landingCopy.ru.approach.points[1],
        { title: "Нет ответа — специалист", body: "Если модель не может ответить или отмечает риск, вместо ответа мы направим вас к специалисту." },
      ],
    },
    close: { title: generalLandingCopy.ru.close.title, body: generalLandingCopy.ru.close.body },
    footer: landingCopy.ru.footer,
  },
};
