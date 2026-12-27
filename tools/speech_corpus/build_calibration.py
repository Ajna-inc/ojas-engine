"""Writes calibration.jsonl: sentences used only to calibrate the four-bit quantiser (never scored by the gate)."""
import json

EN = """My brother repairs old radios in a small shop near the railway station.
The museum opens at ten, and the guided tour of the east wing starts at eleven.
After the storm passed, the neighbours helped each other clear the fallen branches from the road.
Please remember to switch off the lights and lock the back door when you leave.
She practised the violin every morning before going to school.
We booked two tickets for the evening show, but the theatre changed the time without any notice.
The new software update fixes several problems with the login screen and speeds up the search.
He walked along the beach for an hour, collecting shells for his younger sister.
The recipe needs two cups of flour, a pinch of salt, and enough warm water to make a soft dough.
Our flight was delayed by three hours because of heavy fog over the city.
The teacher asked the class to write a short story about a journey they would like to take.
There is a pharmacy next to the bank, and it stays open until nine every night.
When the bell rang, hundreds of students poured out of the building and filled the courtyard.
I would like to change my appointment from Tuesday to Thursday afternoon, if that is possible.
The old bridge was repaired last summer, and now trucks can cross it safely.
Their grandmother told them stories about the mountains where she grew up.
Turn left at the second signal, go straight for about two hundred metres, and you will see the hospital.
The company announced that it will open five new offices across the country by the end of the year.
A gentle breeze moved the curtains while the kettle began to whistle in the kitchen.
You can pay by card, by bank transfer, or in cash at the counter.
The children laughed loudly as the puppy chased its own tail around the garden.
Thank you for calling. Your request has been recorded and someone will contact you shortly.
It rained all night, and in the morning the whole valley smelled of wet earth.
The engineer explained how the new pump moves water from the river to the farms on the hill.
Could you tell me where I can find a quiet place to study near here?""".split("\n")
HI = """मेरे भाई की रेलवे स्टेशन के पास एक छोटी सी दुकान है जहाँ वह पुराने रेडियो ठीक करता है।
संग्रहालय सुबह दस बजे खुलता है और पूर्वी हिस्से का दौरा ग्यारह बजे शुरू होता है।
तूफ़ान गुज़रने के बाद पड़ोसियों ने मिलकर सड़क से टूटी हुई टहनियाँ हटाईं।
कृपया जाते समय बत्तियाँ बंद कर दीजिए और पीछे का दरवाज़ा बंद कर दीजिए।
वह हर सुबह स्कूल जाने से पहले वायलिन का अभ्यास करती थी।
हमने शाम के शो के लिए दो टिकट लिए थे, लेकिन थिएटर ने बिना बताए समय बदल दिया।
नए सॉफ़्टवेयर अपडेट में लॉगिन की कई समस्याएँ ठीक की गई हैं और खोज तेज़ हो गई है।
वह एक घंटे तक समुद्र तट पर टहलता रहा और अपनी छोटी बहन के लिए सीपियाँ इकट्ठा करता रहा।
इस नुस्ख़े के लिए दो कप आटा, एक चुटकी नमक और नरम गूँधने लायक गुनगुना पानी चाहिए।
घने कोहरे की वजह से हमारी उड़ान तीन घंटे देर से चली।
शिक्षक ने कक्षा से कहा कि वे किसी ऐसी यात्रा के बारे में छोटी कहानी लिखें जो वे करना चाहते हैं।
बैंक के बगल में एक दवाखाना है जो हर रात नौ बजे तक खुला रहता है।
घंटी बजते ही सैकड़ों विद्यार्थी इमारत से निकलकर आँगन में भर गए।
मैं अपनी मुलाक़ात मंगलवार से बदलकर गुरुवार दोपहर करवाना चाहता हूँ, अगर हो सके तो।
पुराना पुल पिछली गर्मियों में ठीक किया गया था और अब ट्रक उस पर सुरक्षित चल सकते हैं।
उनकी दादी उन्हें उन पहाड़ों की कहानियाँ सुनाती थीं जहाँ वे पली-बढ़ी थीं।
दूसरे सिग्नल पर बाएँ मुड़िए, लगभग दो सौ मीटर सीधे जाइए, और आपको अस्पताल दिखाई देगा।
कंपनी ने घोषणा की है कि साल के अंत तक वह देश भर में पाँच नए दफ़्तर खोलेगी।
हल्की हवा परदों को हिला रही थी और रसोई में केतली सीटी बजाने लगी।
आप कार्ड से, बैंक ट्रांसफ़र से या काउंटर पर नक़द भुगतान कर सकते हैं।
बच्चे ज़ोर-ज़ोर से हँस रहे थे क्योंकि पिल्ला बगीचे में अपनी ही पूँछ के पीछे दौड़ रहा था।
फ़ोन करने के लिए धन्यवाद, आपका अनुरोध दर्ज कर लिया गया है और कोई जल्दी ही आपसे संपर्क करेगा।
रात भर बारिश होती रही और सुबह पूरी घाटी गीली मिट्टी की ख़ुशबू से भरी थी।
इंजीनियर ने समझाया कि नया पंप नदी से पहाड़ी पर बने खेतों तक पानी कैसे पहुँचाता है।
क्या आप बता सकते हैं कि यहाँ के आसपास पढ़ाई के लिए कोई शांत जगह कहाँ मिलेगी?
आज शाम हम सब मिलकर नानी के घर खाना खाने जाएँगे।
मुझे लगता है कि इस साल की फ़सल पिछले साल से बेहतर होगी।
रेल गाड़ी स्टेशन पर आधे घंटे रुकेगी, इसलिए आप चाहें तो चाय पी सकते हैं।
हमारे शहर में हर साल दिवाली पर बहुत बड़ा मेला लगता है।
उसने अपनी माँ को फ़ोन किया और बताया कि वह सुरक्षित पहुँच गया है।
कृपया अपना नाम, पता और फ़ोन नंबर इस फ़ॉर्म में साफ़ अक्षरों में लिखिए।
पुस्तकालय में बैठकर पढ़ना मुझे सबसे ज़्यादा पसंद है क्योंकि वहाँ बहुत शांति रहती है।
सरकार ने किसानों के लिए नई योजना शुरू की है जिसमें बीज सस्ते दामों पर मिलेंगे।
डॉक्टर साहब ने कहा कि घबराने की कोई बात नहीं है, बस समय पर दवा लेते रहिए।
बारिश रुकते ही आसमान में इंद्रधनुष निकल आया और सब बच्चे छत पर दौड़ पड़े।
उसकी आवाज़ में एक अजीब सी मिठास थी जो सुनने वालों को बाँध लेती थी।
आज की ख़बरों में सबसे बड़ी बात यह है कि शहर में नई मेट्रो लाइन का उद्घाटन हुआ।
अगर आपको कोई परेशानी हो तो बेझिझक हमारे ग्राहक सेवा केंद्र से बात कीजिए।
मैंने बचपन में जो गीत सुने थे वे आज भी मुझे अच्छी तरह याद हैं।""".split("\n")
HING = """Kal subah main jaldi uthkar gym jaunga, phir office jaane se pehle nashta karunga.
Yeh restaurant bahut famous hai, lekin yahan ka khana thoda mehenga hai.
Mujhe apna password reset karna hai, lekin OTP abhi tak nahi aaya.
Aapka parcel kal tak deliver ho jayega, please address confirm kar lijiye.
Hum sab weekend par lonavala ghumne ja rahe hain, aap bhi chaliye na.
Meeting ka time change ho gaya hai, ab woh teen baje ke bajaye chaar baje hogi.
मैंने आज morning में नई phone खरीदी, उसका camera बहुत अच्छा है।
आपकी payment सफलतापूर्वक हो गई है, receipt आपके email पर भेज दी गई है।
इस weekend हम सब मिलकर movie देखने जाएँगे, फिर dinner बाहर करेंगे।
कृपया अपना ID card दिखाइए और visitor register में entry कीजिए।
Internet bahut slow chal raha hai, shayad router restart karna padega.
Main kal ke presentation ke liye slides taiyaar kar raha hoon, tum feedback de dena.
उसने कहा कि next month से office में hybrid system शुरू होगा।
Boss ne bola ki project ka deadline ek hafta aur badha diya gaya hai.
इस app में login करने के लिए पहले अपना mobile number verify कीजिए।
Chai thandi ho gayi, ek aur garam cup bana do please.
Doctor ne bola hai ki roz subah walk karna bahut zaroori hai.
हमारी team ने इस quarter में सबसे अच्छा performance दिया है।
Cricket match ka score dekha kya, India ne last over mein jeet liya.
Please apna feedback form bharkar counter par jama kar dijiye.""".split("\n")
OTHER = {
 "mr": ["उद्या सकाळी आपण सगळे मिळून देवळात जाणार आहोत.", "कृपया रांगेत उभे राहा आणि आपला क्रमांक येईपर्यंत थांबा.", "पावसाळ्यात आमच्या गावातली नदी दुथडी भरून वाहते."],
 "bn": ["আগামীকাল সকালে আমরা সবাই মিলে বেড়াতে যাব।", "অনুগ্রহ করে লাইনে দাঁড়ান এবং আপনার পালা আসা পর্যন্ত অপেক্ষা করুন।", "বর্ষাকালে আমাদের গ্রামের নদী কূল ছাপিয়ে বয়ে যায়।"],
 "ta": ["நாளை காலை நாம் எல்லோரும் சேர்ந்து கோவிலுக்குப் போகிறோம்.", "தயவுசெய்து வரிசையில் நின்று உங்கள் முறை வரும் வரை காத்திருங்கள்.", "மழைக்காலத்தில் எங்கள் ஊர் ஆறு கரை புரண்டு ஓடும்."],
 "te": ["రేపు ఉదయం మనమందరం కలిసి గుడికి వెళ్తాం.", "దయచేసి వరుసలో నిలబడి మీ వంతు వచ్చే వరకు వేచి ఉండండి.", "వర్షాకాలంలో మా ఊరి నది ఒడ్డులు దాటి ప్రవహిస్తుంది."],
}
rows = []
for lang, items in (("en", EN), ("hi", HI), ("hinglish", HING)):
    for i, t in enumerate(items):
        rows.append({"id": f"c_{lang}{i:02d}", "lang": lang, "text": t})
for lang, items in OTHER.items():
    for i, t in enumerate(items):
        rows.append({"id": f"c_{lang}{i:02d}", "lang": lang, "text": t})
with open("calibration.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), {l: sum(r["lang"] == l for r in rows) for l in {r["lang"] for r in rows}})
