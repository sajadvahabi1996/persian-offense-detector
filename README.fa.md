# تشخیص کامنت‌های توهین‌آمیز فارسی

یک ابزار مبتنی بر scikit-learn برای دسته‌بندی دودویی متن‌های فارسی در دو
گروه **خنثی (Neutral)** و **توهین‌آمیز (Offensive)** با استفاده از TF-IDF
کاراکتری و ویژگی‌های متنی فارسی.

[English README](README.md)

## معرفی

این مخزن، نسخه بازآرایی‌شده یک نمونه اولیه طبقه‌بندی متن فارسی است. جهت‌گیری
اصلی نسخه اولیه حفظ شده است: نرمال‌سازی متن فارسی، TF-IDF کاراکتری، مدل‌های
Logistic Regression و Random Forest و چند ویژگی سبک مبتنی بر متن. کد به
بخش‌های مستقل بارگذاری داده، پردازش متن، آموزش، ارزیابی و پیش‌بینی تقسیم شده
است.

## قابلیت‌ها

- یکسان‌سازی شکل‌های رایج حروف عربی و فارسی و پاک‌سازی فاصله‌ها.
- استخراج n-gramهای کاراکتری با TF-IDF.
- استخراج ویژگی‌هایی مانند طول متن، علائم نگارشی، نسبت حروف فارسی، نسبت ارقام
  و تکرار نویسه‌ها.
- مقایسه سه گزینه: Logistic Regression متنی، Logistic Regression ترکیبی و
  Random Forest متنی.
- نگه‌داشتن متن‌های نرمال‌شده و تکراری در یک بخش واحد برای کاهش نشت داده.
- انتخاب مدل با پنج‌مرحله اعتبارسنجی متقاطع گروهی و طبقه‌بندی‌شده فقط روی بخش آموزش.
- ارزیابی مدل منتخب روی بخش آزمون گروهی و جداگانه که در انتخاب مدل استفاده نشده است.
- ذخیره یکپارچه مدل آموزش‌دیده و فراهم‌کردن ابزار خط فرمان برای پیش‌بینی.
- تولید اختیاری نمودار ماتریس درهم‌ریختگی، ROC، Precision-Recall و کالیبراسیون.

## دامنه و محدودیت‌ها

این پروژه یک نمونه پژوهشی و پورتفولیو است و به‌عنوان سامانه تعدیل محتوای
اعتبارسنجی‌شده برای محیط عملیاتی معرفی نمی‌شود. در یک ارزیابی گروهی روی نسخه
ارائه‌شده از دیتاست ParsOffensive، دقت 0.8504 و Macro-F1 برابر 0.8333 روی یک
مجموعه آزمون مستقل به‌دست آمد؛ Recall کلاس توهین‌آمیز در آستانه 0.5 برابر
0.6935 بود. این نتایج فقط به همان دیتاست و همان تقسیم‌بندی مربوط‌اند. گزارش
کامل در [مستند ارزیابی واقعی](docs/REAL_DATA_EVALUATION.md) آمده است.
پیش‌بینی مدل نباید به‌تنهایی مبنای مسدودسازی یا اعمال محدودیت بر کاربران قرار
گیرد؛ بازبینی انسانی ضروری است.

تمرکز این مخزن بر طبقه‌بندی متن، ارزیابی مدل و استنتاج است؛ تحلیل‌های
اقتصادی و کسب‌وکاری خارج از دامنه این پروژه هستند.

## ساختار پروژه

```text
.
├── .github/workflows/ci.yml
├── data/                         # محل قرارگیری محلی دیتاست
├── docs/
│   ├── DATA_SCHEMA.md
│   ├── MODEL_CARD.md
│   ├── REAL_DATA_EVALUATION.md
│   ├── real_data_cv_results.csv
│   └── real_data_holdout_metrics.json
├── scripts/
│   ├── predict.py
│   └── train.py
├── src/
│   ├── persian_offense_detector/
│   │   ├── data.py
│   │   ├── evaluation.py
│   │   ├── inference.py
│   │   ├── modeling.py
│   │   ├── text.py
│   │   └── training.py
│   └── train_offense_model.py
├── tests/
├── requirements.txt
├── requirements-dev.txt
└── requirements-viz.txt
```

## پیش‌نیازها

- Python نسخه 3.10 یا جدیدتر
- فایل Excel با پسوند `.xlsx` برای آموزش
- اتصال اینترنت برای نصب وابستگی‌ها
- `matplotlib` اختیاری است و فقط برای تولید نمودارها لازم است.

## قالب داده

فایل تأییدشده را با نام `ParsOffensive.xlsx` در پوشه `data/` قرار دهید. فایل باید
حداقل دو ستون زیر را داشته باشد:

| ستون | مقدار مورد انتظار |
|---|---|
| `comment` | متن دیدگاه فارسی |
| `label` | `Neutral` / `Offensive` یا `0` / `1` |

نگاشت برچسب‌ها: `Neutral = 0` و `Offensive = 1`. ردیف‌های فاقد متن یا برچسب
حذف می‌شوند؛ برچسب ناشناخته باعث خطای اعتبارسنجی می‌شود. برای تقسیم‌بندی و اعتبارسنجی،
حداقل سه نمونه از هر کلاس لازم است. جزئیات در
[مستند قالب داده](docs/DATA_SCHEMA.md) آمده است.

دیتاست در این مخزن قرار نگرفته است. پیش از انتشار عمومی هر فایل داده، منبع،
محدودیت‌های حریم خصوصی و مجوز بازنشر آن را بررسی کنید.

## نصب و اجرا در ویندوز

در PowerShell و در ریشه پروژه:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

آموزش و ارزیابی مدل:

```powershell
.\.venv\Scripts\python.exe -m persian_offense_detector.cli train --data data/ParsOffensive.xlsx --output-dir artifacts
```

برای تولید نمودارها:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-viz.txt
.\.venv\Scripts\python.exe -m persian_offense_detector.cli train --data data/ParsOffensive.xlsx --output-dir artifacts --plots
```

پیش‌بینی متن با مدل ذخیره‌شده:

```powershell
.\.venv\Scripts\python.exe -m persian_offense_detector.cli predict --model artifacts/persian_offense_detector.joblib "این یک متن نمونه است"
```

## لینوکس و macOS

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip install -e .
python -m persian_offense_detector.cli train --data data/ParsOffensive.xlsx
```

## اجرای تست‌ها

```bash
python -m pytest -v
ruff check src scripts tests
```

GitHub Actions تست‌ها و Ruff را روی Python نسخه‌های 3.10، 3.11 و 3.12 اجرا
می‌کند.

## خروجی آموزش

فایل‌های زیر در پوشه خروجی تولید می‌شوند:

- `persian_offense_detector.joblib`: مدل و فراداده‌های آن.
- `cross_validation_results.csv`: نتایج اعتبارسنجی متقاطع گزینه‌ها.
- `holdout_metrics.json`: سنجه‌های مدل منتخب روی داده آزمون.
- `training_summary.json`: خلاصه اجرای آموزش.
- `plots/`: نمودارهای اختیاری ارزیابی.

بخش آزمون برای انتخاب مدل استفاده نمی‌شود. متن‌های نرمال‌شده تکراری در
تقسیم آموزش/آزمون و در Foldهای اعتبارسنجی در یک گروه نگه داشته می‌شوند تا
نشت ناشی از تکرار دقیق متن کاهش یابد. جزئیات و محدودیت‌ها در گزارش ارزیابی
آمده است. تکرار آزمایش‌های متعدد روی یک مجموعه آزمون ثابت، آن را به یک آزمون
نهایی مستقل تبدیل نمی‌کند.

## مجوز

در حال حاضر مجوز متن‌باز به این مخزن اختصاص داده نشده است. حقوق مالکیت برای
صاحبان مربوطه محفوظ است، مگر آنکه نگه‌دارنده پروژه مجوز مشخصی اضافه کند.
