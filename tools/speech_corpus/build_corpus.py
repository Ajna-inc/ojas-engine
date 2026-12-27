"""Writes corpus.jsonl: the sentences the speech quality gate speaks. Edit the lists here and run it again.

Each line: id, lang (en, hi, hinglish, mr, bn, ta, te), cat, text, models (who speaks it), ref (False when the
text cannot be scored against a transcript, for example Hindi digits: those lines are only checked for
artefacts and length).
"""
import json, sys

EN = [
 ("short", "Yes."), ("short", "Hello there."), ("short", "Thank you very much."), ("short", "Good morning."),
 ("short", "Please wait."), ("short", "Okay, done."),
 ("plain", "The weather is lovely today, so we decided to walk to the market."),
 ("plain", "She opened the old wooden door and found a small garden behind the house."),
 ("plain", "Could you please send me the report before the meeting starts tomorrow morning?"),
 ("plain", "The train to the coast leaves at noon and arrives just before sunset."),
 ("plain", "He said that the new library would open next spring."),
 ("plain", "Every evening the children gather by the river to watch the boats go by."),
 ("numbers", "The meeting is on March 14th, 2026 at 3:45 PM."),
 ("numbers", "Your order total is $249.99, including tax."),
 ("numbers", "Call us on 555 0134 between 9 and 5, Monday to Friday."),
 ("numbers", "The temperature dropped to minus 12 degrees on the 3rd of January."),
 ("numbers", "In 1999 the company had 250 employees, and by 2024 it had grown to 12,500."),
 ("numbers", "The package weighs 2.5 kilograms and costs 40 rupees per kilogram."),
 ("names", "Priya Sharma and Rajesh Kumar travelled from Bengaluru to Lucknow with Dr. Anderson."),
 ("names", "Aarav asked Meera whether Siddharth had already met Professor Chatterjee."),
 ("punct", "Wait, what? You did that without telling anyone; really, truly?"),
 ("punct", "\"Come in,\" she said, \"the door is open, and the tea is hot.\""),
 ("punct", "It was cheap, it was fast, it was good - but was it right?"),
 ("repeat", "No, no, no, I said left, left, and then straight ahead."),
 ("long", "When the first light reached the valley, the farmers were already in their fields, moving slowly between the rows of wheat, talking quietly about the price of seed, the late rains, and the festival that would begin at the end of the month, while the children, still half asleep, carried water from the well to the small brick house at the edge of the village."),
 ("long", "The committee reviewed the proposal for three hours and finally agreed that the new bridge should be built north of the old one, because the soil there is firmer, the approach roads are shorter, and the cost, once the delays are counted, would be lower by almost a fifth, although several members asked that the decision be written down clearly before anyone signed."),
 ("long", "Learning a new language takes patience more than talent: you listen every day, you repeat what you hear, you make many small mistakes, and slowly the sounds begin to arrange themselves into words, the words into sentences, and the sentences into conversations that you did not believe you could ever have."),
 ("long", "In the evening the market fills with the smell of roasted corn and fresh bread, vendors call out their prices in a rhythm everyone knows, a musician plays a tune on a wooden flute near the fountain, and for a little while it seems that nobody in the whole city has anywhere else to be."),
 ("plain", "Please read the instructions carefully before you begin the test."),
 ("plain", "The doctor asked him to rest for two days and drink plenty of water."),
]
HI = [
 ("short", "नमस्ते।"), ("short", "धन्यवाद।"), ("short", "ठीक है।"), ("short", "रुकिए, एक मिनट।"),
 ("plain", "आज मौसम बहुत अच्छा है, इसलिए हम बाज़ार तक पैदल जाएँगे।"),
 ("plain", "मेरा नाम ओजस है और मैं आपकी सहायता के लिए यहाँ हूँ।"),
 ("plain", "कृपया बैठक शुरू होने से पहले रिपोर्ट मुझे भेज दीजिए।"),
 ("plain", "बच्चे हर शाम नदी के किनारे इकट्ठा होकर नावों को देखते हैं।"),
 ("plain", "उसने पुराना लकड़ी का दरवाज़ा खोला और घर के पीछे एक छोटा सा बगीचा देखा।"),
 ("numbers", "आज की बैठक दोपहर तीन बजकर पैंतालीस मिनट पर होगी।"),
 ("numbers", "आपका कुल बिल दो सौ उनचास रुपये है।"),
 ("numbers_digits", "आपकी बैठक 14 मार्च 2026 को दोपहर 3:45 बजे है।"),
 ("numbers_digits", "कुल राशि ₹249 है और डिलीवरी में 3 दिन लगेंगे।"),
 ("names", "प्रिया शर्मा और राजेश कुमार बेंगलुरु से लखनऊ गए।"),
 ("punct", "रुको! क्या तुमने सच में यह किया? मुझे यक़ीन नहीं होता।"),
 ("long", "सुबह की पहली किरण जब घाटी तक पहुँची, तब तक किसान अपने खेतों में पहुँच चुके थे, वे गेहूँ की क़तारों के बीच धीरे-धीरे चल रहे थे और बीज के दाम, देर से आई बारिश और महीने के अंत में शुरू होने वाले त्योहार के बारे में आपस में बातें कर रहे थे।"),
 ("long", "नई भाषा सीखने में प्रतिभा से ज़्यादा धैर्य चाहिए, आप हर दिन सुनते हैं, जो सुनते हैं उसे दोहराते हैं, कई छोटी ग़लतियाँ करते हैं, और धीरे-धीरे ध्वनियाँ शब्दों में, शब्द वाक्यों में और वाक्य ऐसी बातचीत में बदल जाते हैं जिसकी आपने कभी उम्मीद नहीं की थी।"),
 ("repeat", "नहीं, नहीं, मैंने कहा था बाएँ, बाएँ, फिर सीधे चलना।"),
 ("plain", "डॉक्टर ने उन्हें दो दिन आराम करने और खूब पानी पीने की सलाह दी।"),
 ("plain", "ट्रेन दोपहर को निकलती है और सूर्यास्त से ठीक पहले पहुँच जाती है।"),
 ("plain", "कल सुबह हम सब मिलकर स्कूल के बगीचे में पेड़ लगाएँगे।"),
]
HING = [
 ("plain", "Kal ki meeting ke liye please apna laptop zaroor le aana."),
 ("plain", "Mujhe lagta hai ki yeh plan bahut accha hai, bas budget thoda tight hai."),
 ("plain", "Aaj office mein bahut kaam tha, isliye main late ghar pahuncha."),
 ("mixed", "मैं कल morning की flight से Delhi जा रहा हूँ।"),
 ("mixed", "आपका order तीन दिन में deliver हो जाएगा, tracking link आपको SMS से मिलेगा।"),
 ("mixed", "इस project की deadline अगले हफ़्ते है, इसलिए सबको team meeting में आना होगा।"),
 ("mixed", "Please अपना mobile number और email address यहाँ लिखिए।"),
 ("numbers", "Aapka balance 2,500 rupaye hai aur next payment 15 tareekh ko hai."),
 ("long", "Main aaj subah jaldi uthkar park gaya, wahan kuch dost mile, hum sab ne milkar cricket khela, phir chai pi, aur uske baad office ke liye nikal gaya, lekin raste mein traffic itna tha ki meeting miss ho gayi."),
 ("short", "Haan ji, bilkul."),
]
OTHER = {
 "mr": [("plain", "आज हवामान खूप छान आहे, म्हणून आम्ही बाजारात चालत जाणार आहोत."), ("short", "नमस्कार."), ("plain", "कृपया बैठक सुरू होण्यापूर्वी अहवाल मला पाठवा.")],
 "bn": [("plain", "আজ আবহাওয়া খুব সুন্দর, তাই আমরা হেঁটে বাজারে যাব।"), ("short", "নমস্কার।"), ("plain", "অনুগ্রহ করে সভা শুরুর আগে প্রতিবেদনটি আমাকে পাঠান।")],
 "ta": [("plain", "இன்று வானிலை மிகவும் நன்றாக இருக்கிறது, அதனால் நாங்கள் சந்தைக்கு நடந்து செல்வோம்."), ("short", "வணக்கம்."), ("plain", "கூட்டம் தொடங்குவதற்கு முன் அறிக்கையை எனக்கு அனுப்புங்கள்.")],
 "te": [("plain", "ఈ రోజు వాతావరణం చాలా బాగుంది, కాబట్టి మేము మార్కెట్‌కు నడిచి వెళ్తాము."), ("short", "నమస్కారం."), ("plain", "సమావేశం ప్రారంభమయ్యే ముందు నివేదికను నాకు పంపండి.")],
}
rows = []
def add(lang, cat, text, models, ref=True):
    rows.append({"id": f"{lang}{len([r for r in rows if r['lang'] == lang]):02d}", "lang": lang, "cat": cat, "text": text, "models": models, "ref": ref})
# Rumik-OSS-1 speaks every other sentence of each of English, Hindi and Hinglish (its own speed makes the full set long)
for n, (c, t) in enumerate(EN): add("en", c, t, ["kokoro", "veena", "svara"] + ["rumik"] * (n % 2 == 0))
for n, (c, t) in enumerate(HI): add("hi", c, t, ["veena", "svara"] + ["rumik"] * (n % 2 == 0), ref=c != "numbers_digits")
for n, (c, t) in enumerate(HING): add("hinglish", c, t, ["veena", "svara"] + ["rumik"] * (n % 2 == 0))
for l, v in OTHER.items():
    for c, t in v: add(l, c, t, ["svara"])
with open("corpus.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), "sentences", {l: sum(r["lang"] == l for r in rows) for l in {r["lang"] for r in rows}})
