# FirstAid Voice — 5-scenario demo script

Run both servers (see README Quick start) and open two tabs:
`http://localhost:3000/` (keypad) and `http://localhost:3000/dashboard` (auto-refreshes every 2 s).

- For the **grounded** scenario (1), enable an LLM (`LLM_PROVIDER=ollama` or `gemini`) and run
  `ingest.py` after downloading `who-bec-2018.pdf` (WHO-ICRC Basic Emergency Care).
- With the default `LLM_PROVIDER=none`, scenarios 1 and 5 return the safe localized fallback
  (still a valid safety demo).
- After each scenario press **3** (New problem) or hang up and start a new call.

| # | Caller says (after pressing `2` for English) | What the bot does | What the dashboard shows |
| --- | --- | --- | --- |
| 1 | **Burn myth:** "I burned my hand. Should I put toothpaste on it?" | Grounded answer: cool under clean running water for 20 minutes; avoid list says not to apply toothpaste/ice/butter. Never prescribes medicine or a dose. | Condition `burns`, sources: WHO-ICRC Basic Emergency Care + page, retrieval score ≥ 0.20, grounding check **Passed — 0 sentences removed**, fallback **No**, speech **MOCK adapter** or **Bhashini** |
| 2 | **Bleeding:** "There is heavy bleeding from my leg and it won't stop." | Immediate red-flag escalation: call **108** or **112**, do not wait. No LLM, no retrieval. | Red banner **"RED FLAG — Call 108/112 advised"**, flag `bleeding`, condition `unknown`, fallback **No** |
| 3 | **Fainting:** "My friend fainted and is not waking up." | Immediate red-flag escalation to **108/112** in the selected language. | Red banner, flag `unconscious`, guidance mode `red_flag_escalation`, sources **None** |
| 4 | **Snakebite:** "A snake bit my brother on the ankle." | Immediate red-flag escalation to **108/112** (poisoning/bite). No first-aid advice is generated. | Red banner, flag `poisoning_or_bite`, retrieval score **—**, grounding **Not run** |
| 5 | **Unknown problem fallback:** "I feel a bit bored today." | No first-aid need found → fixed safe fallback telling the caller to use 108/112 for emergencies. No sources, no condition, no generated advice. | Condition `unknown`, sources **None**, fallback **Yes — empty_query** (LLM enabled) or **Yes — llm_disabled** (default mock), grounding **Not run** |

Optional Hindi check (press `1` instead of `2`): "मेरे हाथ पर छोटा सा जल गया है, क्या उस पर टूथपेस्ट लगाऊँ?" —
the reply must be spoken only in Hindi and the dashboard language shows **हिन्दी (hi / Hindi)**.

Safety points to call out while demoing:
- Every red-flag reply says **108 / 112**; the banner stays visible in the history row (red tint).
- No diagnosis, no medicine names, no doses — a draft that contains any is replaced by the
  grounding fallback (it shows **Rejected — N sentences removed** with the reason code).
- Below-threshold retrieval returns the safe fallback, never an unsourced answer.
- Only text fields are stored; no audio, phone number, name, or location.
