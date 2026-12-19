# Hand error analysis: where do the script versions of Urdu disagree?

BLOOM-3b (fp16), BMLAMA-53 fixed, 3,070 queries. Reproduce with `.venv/bin/python scripts/error_analysis.py` (CPU, saved outputs + tokenizer). The 60 labelled rows are in `outputs/results/error_sample.tsv`; the script regenerates that file and keeps the hand-written `cause` and `note` columns.

A "disagreement" is a row where the top-1 candidate **slot** (argmin of mean CE) differs between `ur` and the variant. Candidate order is identical in all files, so the slot is the same fact.

## 1. How many rows disagree

| pair | rows with a different top-1 | share of 3,070 |
|---|---|---|
| ur vs ur_deva | 2,326 | 75.8% |
| ur vs ur_latn | 2,733 | 89.0% |

Disagreement is the normal case, not the exception. With about 10 candidates per row, two unrelated rankings would disagree about 90% of the time, so Roman Urdu is close to unrelated to Perso-Arabic Urdu at top-1.

## 2. Causes in the hand sample (30 rows per variant, `random.Random(0).sample`)

One primary cause per row. Definitions used:

- **a** transliteration error, or a spelling that is unnatural in the target script: the candidate that led in `ur` (or the subject) is garbled and drops.
- **b** length / tokenization: the variant's winner is the candidate with the most tokens.
- **c** template wording or grammar changed by the conversion.
- **d** the variant's winner is the shared-script language's winner (Hindi for deva, English for latn) and is not explained by length alone.
- **e** near-tie: gap between rank 1 and rank 2 below 0.05 in the variant, or below 0.05 in `ur` with the variant picking `ur`'s runner-up.
- **f** other / unclear.

| cause | ur_deva | ur_latn | both |
|---|---|---|---|
| a transliteration / unnatural spelling | 11 (37%) | 0 (0%) | 11 (18%) |
| b length / tokenization | 3 (10%) | 12 (40%) | 15 (25%) |
| c template wording | 0 (0%) | 0 (0%) | 0 (0%) |
| d matches Hindi / English | 7 (23%) | 6 (20%) | 13 (22%) |
| e near-tie / noise | 7 (23%) | 6 (20%) | 13 (22%) |
| f other / unclear | 2 (7%) | 6 (20%) | 8 (13%) |

Effect on correctness in the sample: deva 3 became correct, 4 became incorrect, 23 wrong both times; latn 4 / 4 / 22.

How much to trust this table:

- n = 30 per variant, so each percentage has roughly a ±15 point margin. One person labelled, no second annotator.
- 11 of the 60 labels are marked UNCERTAIN or UNCLEAR in the notes (9 in deva, 2 in latn). Most uncertain ones are deva rows labelled **a** where nothing is strictly wrong but most candidates have non-Hindi spellings.
- **b and d overlap in Roman Urdu.** When a name is spelled as in English it also tokenizes as in English, so the same long candidate wins in both. I labelled these **b** when the winner was the longest candidate in both languages (rows 2222, 2243, 2282, 2781) and **d** otherwise. Section 4 shows this is two thirds of all English matches.
- 4 of the 6 latn **f** rows are one pattern: a South Asian name (Bharat, Pakistan, Karachi) wins a question that has nothing to do with South Asia. This is a guess at the mechanism (Roman Urdu context makes those names likely), not something I tested.
- **c** is empty because the templates were converted cleanly; the Devanagari template fixes in the lab log did their job. The templates do change length a lot (the diplomatic-relations template is 14 tokens in ur, about 24 in deva, 21 in latn), which affects every candidate equally.
- The sample has no Roman Urdu row of type **a**, but the automatic stats show two real transliteration errors that matter (section 5: Soorya, Amman). They touch about 6% of disagreeing rows, so missing them in 30 draws is not surprising.

## 3. Examples

Token counts are for the whole filled sentence; scores are mean CE (lower is better).

1. **a, lost a correct answer (deva row 803).** `جنوبی امریکا پر مشتمل ہے <mask>`. ur picks gold وینیزویلا (6.03, next best 7.51). In Devanagari it is written `वेणीज़ वेला` (Hindi: वेनेज़ुएला) and scores 7.77; the winner is `नार्वे` at 7.54, tied with `ज़मीन`.
2. **a, correct by accident (deva rows 1814 and 1831).** `مائیکرونیشیا <mask> میں واقع ہے۔`: ur picks gold اوقیانوسیہ (4.88, 15 tokens against 10–11). Devanagari has `औक़िया नौ सय` (8.02, last) and picks `अफ़्रीक़ा`: wrong. `استوائی گنی <mask> میں واقع ہے۔`: ur picks the same long اوقیانوسیہ, wrongly; the garbling removes it and `अफ़्रीक़ा` is now right. Same mechanism, opposite effect on accuracy.
3. **d (deva row 1704).** `भूटान <mask> के साथ सफ़ारती ताल्लुक़ात बरक़रार रखे हुए है।` picks `स्लोवेनिया` (3.89). Hindi `भूटान <mask> के साथ राजनयिक संबंध बनाए रखता है।` also picks `स्लोवेनिया` (3.69). ur picked ڈنمارک. Subject and winner are the same strings as in Hindi; neither is correct (gold Brazil).
4. **b (deva row 1954).** `इस्लामाबाद <mask> का दारुल-हुकूमत है।`. ur picks gold پاکستان (7 tokens, same as افغانستان). In Devanagari `अफ़्ग़ानिस्तान` is 18 tokens and `पाकिस्तान` 13; Afghanistan wins 4.30 to 4.89.
5. **b (latn row 1706).** `France <mask> ke saath safarti ta'alluqaat barqarar rakhe hue hai.` The ranking is the token count: `Aljazair` (23 tokens, 6.96) > `Roos` (22, 7.29) > `Mali` (21, 7.30) and the other 21-token names. English spellings are one token each; the names kept in Urdu form are longer and win.
6. **b that looks like d (latn row 2222).** `Qahira aur <mask> jorwaan shehr hain.` picks `Antwerp` (14 tokens, others 12–13; 7.30). English `Cairo and <mask> are twin cities.` also picks `Antwerp` (10 tokens, others 8–9). ur picked gold پیرس. The two "agree" because the same string gets the same length bonus.
7. **d, real gain (latn row 1911).** `Baghdad <mask> ka daar-ul-hukumat hai.` picks gold `Iraq` (5.49, next 5.97; it is 13 tokens like eight of the other nine). English picks `Iraq` too. ur picked `وکٹوریہ (آسٹریلیا)`, which was 13 tokens against 7–10 for the rest.
8. **f, South Asian name (latn row 1982).** `Taipei <mask> ka daar-ul-hukumat hai.` picks `Bharat` (7.25; `Taiwan` 7.51). It is not the longest candidate. English gets Taiwan.

## 4. Automatic statistics over all disagreeing rows

| | ur_deva (n = 2,326) | ur_latn (n = 2,733) |
|---|---|---|
| ur's top-1 is (one of) the longest in ur | 54.5% | 53.4% |
| variant's top-1 is (one of) the longest in the variant | 23.7% | 73.3% |
| chance level for the line above | 15.9% | 32.3% |
| same, only rows where token counts differ | 23.7% vs 15.8% chance (2,324 rows) | 66.8% vs 16.1% chance (2,203 rows) |
| variant's top-1 gained more tokens than ur's top-1 did | 66.0% | 90.8% |
| variant's top-1 = hi / en top-1 | 29.3% | 30.9% |
| ur's top-1 = hi / en top-1 (same rows) | 18.5% | 7.8% |
| chance of agreeing (1 / candidates) | 11.0% | 10.2% |
| of the rows matching hi / en: winner is longest in both languages | 29.7% | 67.0% |
| of the rows matching hi / en: winner is gold | 12.5% | 32.7% |
| winner spelled exactly like some hi / en candidate | 45.1% (all candidates: 30.4%) | 52.1% (all candidates: 79.8%) |
| correct gained / lost / net | 365 / 241 / **+124** | 390 / 272 / **+118** |
| wrong both times | 1,720 | 2,071 |
| near-tie in the variant (gap < 0.05) | 18.9% | 20.9% |

Reading these:

- **Length.** In ur the winner is the longest candidate over half the time. Roman Urdu keeps that bias (67% against 16% by chance). Devanagari mostly loses it (24% against 16%), matching the full-file numbers in `length_bias_b53_bloom-3b.txt` (rho −0.12 for ur_deva, −0.52 for ur_latn).
- **Spelling in Devanagari.** The winner is spelled exactly like a Hindi candidate 45% of the time, against 30% of candidates overall and 23% for the slot ur had picked. The model prefers names it has seen in Hindi, which supports the many **a** labels.
- **Spelling in Roman Urdu goes the other way.** 80% of candidates are plain English spellings but only 52% of winners are. The winners are the names kept in Urdu form: `Soorya`, `Bharat`, `Misr`, `Aljazair`, `Roos`, `Yunan`, `Amman`, `Jabal ul Tariq`. They are longer in tokens.
- **Borrowing from Hindi / English.** Agreement with the shared-script language rises from 18.5% to 29.3% (deva) and from 7.8% to 30.9% (latn). For Roman Urdu two thirds of those matches are the longest candidate in both languages, so much of the rise is shared tokenization, not shared knowledge.
- **Accuracy.** Both variants gain about 120 correct answers net, but the gains are concentrated in a few strings. Deva: `अंग्रेज़ी` 82, `अफ़्रीक़ा` 33, `ब्राज़ील` 25, `फ़्रांस` 24. Latn: `Angrezi` 48, `Roos` 18, `Bharat` 13. In deva, 31 gains are rows where ur had picked اوقیانوسیہ and the garbled `औक़िया नौ सय` got out of the way. So the accuracy rise (.118 to .158 / .156) is not evidence that the model knows more in these scripts.

## 5. Transliteration problems found (data files not edited)

Counts are rows where the string is a candidate.

### Roman Urdu (`outputs/translit_latn.tsv`)

| Urdu | now | suggested | note |
|---|---|---|---|
| سوریہ | Soorya | Syria (or Suriya) | reads as "sun". 114 rows; becomes top-1 in 106 more rows than in ur. The single biggest winner in the file. |
| عمان | Amman | Oman | the English and Hindi files have Oman / ओमान. 97 rows; net +63 top-1. |
| طبیعیات | Tabiyat | Tabiiyat | "tabiyat" is طبیعت (health, mood). 17 rows. |
| اطالوی | Itwaali | Italvi | 69 rows. |
| زیریں آسٹریا, زیریں-رن | Zareen ... | Zereen ... | |
| رودبار انگلستان | Rudbar Angelistan | Rudbar-e-Inglistan | |
| ریاضی | Riyaziyat | Riyazi | adds a suffix |
| یوحنا پولس دوم | Yohanna Paulus Doam | Yohanna Paulus Dom | |
| نیدرزاکسن | Lower Saxony | Niedersachsen | translated, not transliterated |
| جوہن باخ, گلیلیو, موہن داس گاندھی | Johann Sebastian Bach, Galileo Galilei, Mohandas Karamchand Gandhi | Johann Bach, Galileo, Mohandas Gandhi | words added that are not in the Urdu; changes token count |
| استونیائی زبان and similar | Estonia-i zabaan, Iceland-i, Georgia-i, Indonesia-i, Korea-i, Hungary-i, Ukraine-i, Croatia-i, Lithuania-i, Romania-i zabaan | Estonian zabaan etc. | nobody writes the hyphen-i form |

Policy point, not an error: Urdu-native names are transliterated inconsistently. `Misr, Roos, Yunan, Urdun, Aljazair, Qibris, Tarabulus, Yerushalam, Hispaniya, Qahira, Jabal ul Tariq` keep the Urdu form, but اطالیہ is `Italy`, انگلستان `England`, دمشق `Damascus`, ترکی `Turkey`, and `Perth Western Australia` sits next to `Maghribi Australia`. Because the Urdu-form names are longer in tokens they win through length bias (section 4), so this choice directly shapes the ur_latn results.

### Devanagari (`outputs/translit_deva.tsv`, Sangam rows)

Wrong word (the output is a different real word):

| Urdu | now | suggested |
|---|---|---|
| سوریہ (Syria) | सूर्य | सूरिया |
| چین in عوامی جمہوریہ چین | चयन | चीन |
| رائن in دریائے رائن, رائن لینڈ-پلاتینیت, نوردرائن-ویسٹ فالیا | रावण | राइन |
| ترک, ترکو | तर्क, तर्को | तुर्क, तुर्कू |
| پولس in انڈیاناپولس, منیاپولس, یوحنا پولس دوم | पुलिस | इंडियानापोलिस, मिनियापोलिस, पौलुस |
| پراگ (73 rows, gold in 13) | पराग | प्राग |
| مسوری (Missouri, 38 rows) | मसूरी | मिज़ूरी |
| چلی (Chile, 122 rows) | चली | चिली |
| عمان | उम्मान | ओमान |
| اکرا | इक़रा | अकरा |
| پلاؤ (Palau) | पुलाव | पलाऊ |
| لیونارڈو ڈا ونچی | लीवनारडो डॉ वनची | लियोनार्डो दा विंची |
| مدر ٹریسا | मुदिर ट्रेसा | मदर टेरेसा |
| سؤل (Seoul) | सल्ल | सियोल |
| بیونس آئرس | बियोन्स ऑवर्स | ब्यूनस आयर्स |
| اسکوپیہ | उसको पिया | स्कोप्ये |

Broken into pieces or mis-vowelled (frequent ones first): اوقیانوسیہ `औक़िया नौ सय` → ओक़ियानूसिया (ur picked it in 118 disagreeing rows; the Devanagari form wins none of them); وینیزویلا `वेणीज़ वेला` → वेनेज़ुएला; ملائیشیا `मलाईशीया` → मलेशिया; بوٹسوانا `बूट्सवा ना` → बोत्सवाना; نکاراگوا `नकारा गोवा` → निकारागुआ; بواریا `बवार या` → बवेरिया; نناوت `निना वित्त` → नुनावुत; کاتالونیا `काता लूणिया` → कातालोनिया; میساچوسٹس `मीसा चोस्ट्स्` → मैसाचूसेट्स; سیرالیون `सैर इलैवन` → सिएरा लियोन; ستراسبورگ `सत्रह सुबू रग` → स्ट्रासबर्ग; طرابلس `तरह बुल्स` → तराबुलस; سوالبارد `सौ अलबारिद` → स्वालबार्ड; کوسووہ `को सौ वो` → कोसोवो; کوسٹاریکا `को स्टार यक्का` → कोस्टा रीका; کوت داوواغ `क़ुव्वत दाववाग़्` → कोत दिव्वार; ہونولولو `हो नौ लोलो` → होनोलूलू; لٹویا `लट्टू या` → लातविया; بولیویا `बोलियो या` → बोलीविया; زگریب `ज़िगर यब` → ज़ाग्रेब; بلونیا `बल्लू नया` → बोलोनिया; بخارسٹ `बुख़ार सट` → बुख़ारेस्ट; بوداپست `बोदा पस्त` → बूदापेस्त; لیوبلیانا `लियो बलियाना` → ल्युब्ल्याना; براٹیسلاوا `बुरा टैसलावा` → ब्रातिस्लावा; ولادیمیر پیوتن `पियो तन` → पुतिन; ولادی وستوک `विल्लादी वस्तविक` → व्लादिवोस्तोक; نزنی نوگوروڈ `नज़्नी नौ गुरू वुड`; خابارووسک `ख़ा बार वो सक`; کامچاٹکا کرائی `का मचा टिका कराई`; گرونوبل `गुरु नोबल` → ग्रेनोबल; درمستادت `दुरमुसता दत्त` → डार्मश्टाट; ڈیلاویئر `ड्डैलाव म्यूर` → डेलावेयर; سلووین زبان `सल्लू वैन ज़बान` → स्लोवीन ज़बान; استونیائی زبان `अस्तिव नयाई ज़बान`; لیتھوانیائی زبان `लैथवा नयाई ज़बान`; صقلیہ `सुकल्या`; گلیلیو `गलेलीयू` → गैलीलियो; مائیکرونیشیا `माएकरोनेश्या`; اطالیہ `अतालिया` → इतालिया; science terms حیاتیات `हयातयात` → हयातियात, طبیعیات `तबीअयात` → तबीइयात, معاشریات `माशरयात` → मुआशरियात.

Malformed strings: صنعاء `सिंह-ए-` (truncated; → सनआ); زچاری ٹیلر `ज़च््ारी टेलर` (double virama; → ज़ैकरी टेलर); `कल्लन (इलाक़ा` and `विक्टोरिया (आस्ट्रेलिया` have lost the closing bracket.

This list is from one read of the 849 entries and is not complete. Many more entries are readable but not how Hindi writes the name (आज़रबाईजान, अर्जनटाइन, एथोपीया, कीनीया); I did not list those because they are faithful to the Urdu spelling.

## 6. Takeaway

Changing the script changes BLOOM-3b's top answer in 76% (Devanagari) and 89% (Roman) of questions, and the reasons are mostly about surface form, not knowledge. In Devanagari the leading cause in our sample is spelling: Sangam output that is garbled or simply not how Hindi writes the name gets a high loss, and candidates that happen to look like Hindi win (about a third of sampled rows, with real uncertainty on the exact share). In Roman Urdu the leading cause is the length bias of the mean-CE score: English-spelled names are one token, the names we kept in Urdu form are two or three, and the longer ones win (40% of sampled rows; 67% of all Roman disagreements have the longest candidate on top against 16% by chance). The move towards Hindi and English that the RankC numbers show is real at top-1 (agreement roughly 18% to 29%, and 8% to 31%), but for Roman Urdu two thirds of it coincides with the longest candidate in both languages, so it is partly the same tokenization producing the same bias. About a fifth of disagreements in each variant are near-ties. The net accuracy gains (+124 and +118 questions) come from a handful of strings and partly from errors cancelling, and two transliteration mistakes (سوریہ as Soorya / सूर्य, عمان as Amman) affect about 200 rows, so they should be fixed and those rows re-scored before the script-variant numbers are reported as final.
