# Phase 2 decisions needing counsel

- **Purchase date basis.** `days_after_purchase` represents elapsed time. Counsel needs to identify the event date that controls applicability and specify when a calendar date is required. The draft rule only requires a known duration.
- **Evidence selection.** Confirm that Labour Code Article 253 and consumer protection Article 13 support the intended demo decisions. Review whether the two Article 13 excerpts and their surrounding context are sufficient together.
- **Dismissal escalation.** Article 153 uses *ishdan chetlashtirish*, which refers to suspension from work (*отстранение от работы*). Counsel should confirm the provision for dismissal and review these questions. [Uzbekistan Labour Code, Article 153](https://lex.uz/docs/-6257288)
  - Does a threatened (planned) dismissal require escalation?
  - May the app escalate only after the user confirms a dismissal (current design), or must any mention escalate? The current design also escalates after two unknown answers.
  - Approve `professional_help` wording when the risk rule is not yet approved. Today the app shows available referrals without claim text when drafts are off.
- **Citation pinpoints.** The supplied `source_url` values resolve at document level. Agree on authoritative article and span links before using these citations in a reviewed release.
