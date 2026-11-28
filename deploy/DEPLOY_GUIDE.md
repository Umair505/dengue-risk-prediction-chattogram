# ডিপ্লয় গাইড: সুরক্ষা অনলাইনে তোলা

## আগে একটা জরুরি কথা: অ্যাপ Vercel-এ নয়, Streamlit Community Cloud-এ

Streamlit অ্যাপ একটা সবসময়-চালু Python সার্ভার, যেটা browser-এর সাথে WebSocket দিয়ে কথা বলে।
Vercel মূলত serverless: প্রতিটা request-এ অল্প সময়ের জন্য function চালায়। Vercel-এর WebSocket সুবিধা
এখনো beta, আর সংযোগ নির্দিষ্ট সময় (ডিফল্ট প্রায় ৫ মিনিট) পরে কেটে যায়। তাই Streamlit অ্যাপ Vercel-এ ঠিকমতো চলে না।

তাই আমাদের পরিকল্পনা:

| কী | কোথায় | লিংক যেমন হবে |
|---|---|---|
| আসল অ্যাপ (Python, মডেল) | Streamlit Community Cloud (বিনামূল্যে) | `https://suraksha-dengue.streamlit.app` |
| (ঐচ্ছিক) সুন্দর ল্যান্ডিং পেজ | Vercel | `https://suraksha.vercel.app` |

ল্যান্ডিং পেজ শুধু Streamlit অ্যাপটাকে নিজের ভেতরে দেখায়, আর কিছু না।

---

## অংশ ১: Streamlit Community Cloud-এ অ্যাপ ডিপ্লয় (একবারই)

### ১. লোকাল প্রস্তুতি (তোমার PC-তে, `.venv` চালু রেখে)

```bash
python src/03_build_weekly_dataset.py
python src/05_train_models.py
python deploy/pin_requirements.py
streamlit run app/app.py
```

- 03 আর 05 আবার চালালে মডেল তোমার PC-র library version দিয়ে ট্রেন হয়।
- `pin_requirements.py` সেই একই version `requirements.txt`-এ লিখে দেয় (যেমন `scikit-learn==1.9.1`), যাতে সার্ভারেও ঠিক এগুলোই ইনস্টল হয়। নইলে সংরক্ষিত মডেল লোড হতে সমস্যা হতে পারে।
- অ্যাপ লোকালি ঠিক চললে তবেই পরের ধাপে যাও।

### ২. GitHub-এ push

```bash
git add .
git commit -m "Pin package versions for deployment"
git push
```

`data/processed/`, `models/`, `reports/` repo-তে থাকতেই হবে (এগুলো `.gitignore`-এ নেই, তাই থাকবে)। কাঁচা CSV লাগবে না।

### ৩. share.streamlit.io-তে অ্যাপ তৈরি

1. **share.streamlit.io**-তে গিয়ে **GitHub দিয়ে sign in** করো, Streamlit-কে repo দেখার অনুমতি দাও।
2. উপরে ডানে **Create app** → **"Yup, I have an app"**।
3. ঘরগুলো পূরণ করো:
   - **Repository:** `তোমার-username/dengue-risk-chattogram`
   - **Branch:** `main`
   - **Main file path:** `app/app.py`
   - **App URL (custom subdomain):** যেমন `suraksha-dengue` (খালি থাকলে লম্বা অটো নাম হবে)
4. **Advanced settings** → **Python version:** তোমার PC-র version-এর সবচেয়ে কাছেরটা (`python --version` দিয়ে দেখো)। Secrets লাগবে না।
5. **Deploy** চাপো। ডান পাশে log দেখাবে। প্রথমবার library ইনস্টল হতে কয়েক মিনিট লাগে।

শেষে লিংক পাবে, যেমন `https://suraksha-dengue.streamlit.app`। এটাই স্যার ও বন্ধুদের দেওয়া যায়।

> repo private হলে Streamlit বাড়তি GitHub অনুমতি চাইবে। Community Cloud-এ private repo থেকে অ্যাপ বানানো যায়, কিন্তু সংখ্যা সীমিত। সবচেয়ে সহজ: repo public রাখা (কাঁচা ডেটা তো `.gitignore`-এ, তাই GitHub-এ যায় না)।

---

## অংশ ২ (ঐচ্ছিক): Vercel-এ ল্যান্ডিং পেজ

### ১. লিংক বসাও

`deploy/landing/index.html` খোলো, নিচের দিকের এই লাইনে নিজের Streamlit লিংক দাও:

```js
const APP_URL = "https://suraksha-dengue.streamlit.app";
```

### ২. Vercel CLI দিয়ে ডিপ্লয়

Node.js লাগবে (nodejs.org থেকে LTS)। তারপর:

```bash
npm install -g vercel
vercel login
cd deploy/landing
vercel
```

প্রথমবার কয়েকটা প্রশ্ন করবে:
- *Set up and deploy?* → `Y`
- *Which scope?* → তোমার account
- *Link to existing project?* → `N`
- *Project name?* → `suraksha`
- *In which directory is your code located?* → `./`
- কোনো build setting বদলাতে চাইলে → `N`

এটা একটা **preview** লিংক দেয় (পরীক্ষার জন্য)। ঠিক থাকলে আসল লিংকে তোলো:

```bash
vercel --prod
```

এখন `https://suraksha.vercel.app` (নাম খালি থাকলে) বা Vercel যে নাম দেয়, সেখানে পেজ দেখা যাবে।

> `vercel` = preview (পরীক্ষার লিংক, প্রতিবার নতুন)। `vercel --prod` = production (আসল, স্থায়ী লিংক আপডেট হয়)।

**বিকল্প (CLI ছাড়া):** vercel.com → **Add New → Project** → GitHub repo import → **Root Directory**: `deploy/landing` → Framework: **Other** → **Deploy**। এভাবে করলে প্রতিবার GitHub-এ push করলেই Vercel নিজে আবার ডিপ্লয় করবে।

---

## অংশ ৩: পরে কিছু বদলালে আবার কীভাবে ডিপ্লয় করবে

### Streamlit অ্যাপ (Python কোড, ডেটা, মডেল)

**কোনো কমান্ড লাগে না। শুধু GitHub-এ push করো।** Community Cloud নিজে বদল ধরে অ্যাপ আপডেট করে নেয় (সাধারণত এক-দুই মিনিটে)।

```bash
streamlit run app/app.py        # আগে লোকালি পরীক্ষা
git add .
git commit -m "কী বদলালে, সংক্ষেপে"
git push                        # ব্যস, অনলাইন অ্যাপও আপডেট হবে
```

কোন বদলে কী করবে:

| কী বদলালে | করণীয় |
|---|---|
| শুধু `app/app.py` বা `app/ui.py` (লেখা, ডিজাইন) | পরীক্ষা → commit → push |
| মডেল (05 আবার চালালে) | `models/` ও `reports/`-এর নতুন ফাইলসহ commit → push |
| নতুন library ব্যবহার বা library আপগ্রেড | `pip install ...` → 05 আবার চালাও → `python deploy/pin_requirements.py` → commit → push |
| বন্ধুরা patch দিয়ে push করেছে | কিছু করতে হবে না, ওদের push-এই অ্যাপ আপডেট হবে |

অ্যাপ আপডেট না হলে বা আটকে গেলে: share.streamlit.io → অ্যাপের পাশে **⋮** → **Reboot app**।
log দেখতে: অ্যাপ খুলে নিচে ডানে **Manage app**।

### Vercel ল্যান্ডিং পেজ

Streamlit লিংক একই থাকলে **Vercel-এ কিছুই করতে হবে না**, কারণ পেজটা সবসময় সর্বশেষ অ্যাপ দেখায়।
শুধু `deploy/landing/index.html` বদলালে:

```bash
cd deploy/landing
vercel --prod
```

(GitHub import দিয়ে করলে শুধু push করলেই হবে।)

---

## সাধারণ সমস্যা

| সমস্যা | কারণ ও সমাধান |
|---|---|
| log-এ `ModuleNotFoundError` | library `requirements.txt`-এ নেই। যোগ করে push করো। |
| মডেল লোডে `InconsistentVersionWarning` বা error | মডেল এক version-এ ট্রেন, সার্ভারে আরেক। লোকালি 05 চালাও, `pin_requirements.py` চালাও, push করো। |
| অ্যাপে "প্রয়োজনীয় ফাইল পাওয়া যায়নি" | `data/processed/` বা `models/` push হয়নি। `git status` দেখে commit করো। |
| "This app has gone to sleep" | অনেকক্ষণ কেউ না খুললে বিনামূল্যের অ্যাপ ঘুমিয়ে যায়। বোতাম চাপলে এক-দুই মিনিটে জাগে। ভাইভার আগে একবার খুলে রাখো। |
| Vercel পেজে অ্যাপ দেখাচ্ছে না | `APP_URL` ঠিক আছে কিনা দেখো। অ্যাপ ঘুমিয়ে থাকলে "নতুন ট্যাবে খুলুন" চাপো, জাগার পর ফ্রেমেও দেখাবে। |
| `vercel` কমান্ড চেনে না | Node.js ইনস্টল করে terminal নতুন করে খোলো, আবার `npm install -g vercel`। |
