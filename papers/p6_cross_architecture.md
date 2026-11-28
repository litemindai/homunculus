# التجارب عبر المعماريات: weeble وopenpilot وFalcon-H1

**Cross-Architecture Experiments: MuJoCo Policies, a Driving Model, and a Hybrid LLM**

![عائلة هومونكلوس](cover.jpg)

*الذبابة الصغيرة الأصلية تعطي الذبابة العملاقة جوهرة المعرفة — الصغير علّم الكبير دون تدريب، والعكس يصح داخل العائلة.*


> الحالة: تقرير مختبري داخلي، 28 نوفمبر 2026. الأرقام من ملفات النتائج ومن تقارير القياس المرسلة اليوم. seed واحد، بلا تدريب.

## الملخص

طبّقنا التوسيع الدقيق بالتكرار (duplication-tiling) على ثلاث عائلات: (1) سياسات تحكم MLP (LunarLander، وكلب Go1 وإنسان G1 من weeble على MuJoCo)، (2) نموذج قيادة openpilot الصغير (34.3M)، (3) LLM هجين Falcon-H1-Tiny-90M (attention + Mamba2 + MLP، من 91.1M إلى 273M). كل التوسيعات حفظت الدالة ضمن ضوضاء الفاصلة العائمة. في Falcon أيضا قسنا ثلاثة مسارات تصغير بلا تدريب: القص بالأهمية، التجميع وSVD والاستيفاء، والتكميم Q4/Q8. الخلاصة: التوسيع دقيق على كل المعماريات المجرّبة، لكن التصغير الدقيق ممكن فقط للنماذج الموسّعة، ولا يوجد بنية تبليط في النموذج الطبيعي. أفضل تصغير بلا تدريب وجدناه هو القص بالأهمية (نشاط x معيار الوزن) أو التجميع بحسب النشاط (متقاربان).

## 1. المقدمة

سؤال المستخدم: هل تنطبق الطريقة على نماذج مختلفة، وعلى أي معماريات، وما حدودها؟ نعرض الجواب لكل عائلة بنتائج مقاسة، مع سلبياتها.

## 2. weeble: سياسات MuJoCo (Go1 وG1) وLunarLander

تفاصيل القياسات في الورقة 1. ملخص: LunarLander 4,996 -> 69,124 معامل، 0 من 1000 حلقة تختلف، نجاح 96.4% على 1000 seed. Go1 192,408 -> 2,735,640 وG1 224,954 -> 2,865,722، logit gap 6.7e-6 و1.8e-6 في float32، 0 سقوط في 40 حلقة (كلب) و12 حلقة (G1)، ونجاح اختبار تطابق WASM مع أخطاء فعل أقصاها 4.2e-7. السلبية: المسارات الطويلة لا تتطابق إطارا بإطار (فوضى ديناميكا التماس، حتى الأصل float32 مقابل float64).

## 3. openpilot: نموذج قيادة (دراسة جدوى ودقة)

- المصدر العامل: https://huggingface.co/commaai/openpilot_driving_models (ترخيص بطاقة النموذج MIT)، النموذج الصغير ذو الحالة `26ada517-d522-4c97-b358-c91c34bf40b1/16384/big_driving_supercombo.onnx`، 69.7 MB، sha256 `350a47ea36e554fb71634c7361b2c2a2a3da07ecb211a4c6cff3d2c3013d1d82`. ملف النموذج على master هو git-LFS pointer لا يمكن تنزيله (كائن LFS غير موجود).
- المواصفات: 34.3M معامل (fp16)، 441 عقدة (61 Conv، 42 Gemm، 42 MatMul، 37 Gelu، 33 LayerNorm، 5 Softmax)، مدخلان: إطاران من الكاميرا uint8 [2,6,128,256] وطوابير الحالة. الشرح: https://blog.comma.ai/0112release/ ، الكود: https://github.com/commaai/openpilot (MIT).
- المتصفح: يعمل في onnxruntime-web 1.31.1 (WASM بخيط واحد) داخل Chrome headless: تحميل 2.3 ثانية، و273 إلى 342 ms لكل إطار، وأول 8 مخرجات مطابقة بالبت لـ Python onnxruntime على نفس المدخل. (CPU بايثون 31 ms للإطار. WebGPU لم يُختبر.)
- التوسيع الدقيق على رسم ONNX: 30 من 37 كتلة GELU-MLP وُسّعت 4x (hidden فقط): 34.3M -> 108.2M معامل. فرق المخرجات عن الأصل على مدخلات عشوائية 0.031 على مخرجات بحجم نحو 69 و4.9e-4 على feature state. الضابط (الأصل نفسه مع تعطيل تحسينات ONNX مقابل تفعيلها) يعطي 0.0625 و1.9e-3، فالفرق دون ضوضاء fp16. زمن CPU الموسّع 90 ms مقابل 31 ms. الملف الموسّع 217 MB، ثقيل على الاستضافة المجانية.
- لم يُوسَّع: 6 أزواج depthwise conv وزوج Mul-conv واحد (تخطّاها النموذج الأولي، لا نقول إنها مستحيلة)، وكذلك residual وLayerNorm وattention في ذلك النموذج الأولي. عمل Falcon يشير إلى أن التكرار يمر عبر LayerNorm لأن متوسطه وتباينه لا يتغيران بتكرار كل إحداثي، لكنه غير مختبر على هذا النموذج.
- **لم يُبنَ عرض قيادة مرئي.** يتطلب فيديو comma2k19 (MIT، https://github.com/commaai/comma2k19) ومعالجة YUV وتحليل مخرجات المسار، وسيكون open-loop (رسم المسار المتوقع على الفيديو) وليس قيادة مغلقة الحلقة. الجهد التقديري 3 إلى 5 ساعات. هذه الأرقام من سجلات تشغيل سابق في بيئة أُعيد ضبطها لاحقا، والملفات قابلة لإعادة البناء، لكن الأرقام هنا من سجلاتي لا من إعادة تشغيل اليوم.

## 4. Falcon-H1-Tiny-90M

النموذج الرسمي https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct: 91,131,072 معامل، 24 طبقة، كل طبقة تجمع attention (8 رؤوس، 2 kv، head_dim 64، RoPE) وMamba2 (24 رأسا، d_state 64) وMLP مبوّب، hidden 512، vocab 32,768.

### 4.1 دقة التوسيع (خمسة محاور)

انظر الجدول التفصيلي في الورقة 5. الخلاصة: كل محور يعطي فرق logits حول 1.1e-4 إلى 2.8e-4 مقابل ضوضاء float32 مقابل float64 1.85e-4، وتوليد greedy 15/15 متطابق عند inner-all k=2 (165M) وresidual k=3 (273M) وMLP k=3 (148M).

### 4.2 ثلاثة أسئلة بثلاثة نماذج

نفس الإعداد (HF transformers float32، قالب chat، greedy، حتى 60 token) لثلاثة نماذج: الأصل 91,131,072، inner-all k=2 165,459,840، residual k=3 273,174,720. **6 من 6 أزواج (3 أسئلة x نموذجان موسّعان مقابل الأصل) متطابقة token بـ token** (الملف الخام results/qa_*.json؛ تصحيح بعد التدقيق: النسخة السابقة قالت 9 من 9 وهذا عدّ خاطئ). الإجابات (عن الأصل، والاثنان الآخران نفسها):

- "Why is the sky blue? Answer in two sentences." (55 token): "The sky appears blue because of the scattering of sunlight by the gases in the Earth's atmosphere, primarily nitrogen and oxygen. The scattering of sunlight by these gases causes the light to be dispersed into its constituent colors, resulting in a blue appearance." (كتب جملتين مفصولتين بسطر فارغ، والمحتوى متوسط لنموذج 90M.)
- سؤال القطار (60 ميلا في 1.5 ساعة): قُطعت الإجابة عند حد 60 token قبل ظهور الرقم، ولم نشغّل بحد أطول، فلا ندّعي أنه يصل إلى 40 mph.
- قصيدة الصقر: "In twilight's hush, where desert's glow, A falcon glides, stars in the air. Through winds unseen, it dances with grace, A desert dream, moonlit space."

### 4.3 صفحة العرض الحية

صفحة من 5 ملفات (428 KB) تحمّل الأوزان (182 MB) من Hugging Face عند النقر وتوسّع داخل المتصفح. اختُبرت محليا في Chrome headless بتحميل حقيقي: توليد 30 token للأصل والموسّع: 30/30 متطابقة، max logit diff 0.00e+00، 165.5M معامل، 125 ms/token للأصل و226 ms/token للموسّع. اختُبر المحور MLP فقط (119.4M) وinner-all k=2 في المتصفح، أما residual فاختُبر في node فقط. محاولة الاستضافة على demo-6776: الملفات الخمسة تعمل لكن تحميل الأوزان من Hugging Face فشل (`Failed to fetch`) في متصفح الفاحص، وأضفنا مسارا احتياطيا إلى مرآة hf-mirror.com (تحققنا من CORS والحجم). لم نؤكد نجاح الصفحة المستضافة بعد الإصلاح وقت كتابة هذا التقرير.

### 4.4 التصغير بلا تدريب (قياسات MLP hidden وبقية المحاور)

المقاييس: val CE وKL وtop-1 وانحراف التوليد. الأصل: CE 4.989 وKL 0 وtop-1 1.0.

#### أ) قص بالأهمية مقابل العشوائي على كل محور (الورقة 3)

| config (axis:method:cut) | params kept | val CE | KL(orig||pruned) | top-1 agree | gen identical (of 6) | gen prefix frac |
| --- | --- | --- | --- | --- | --- | --- |
| mlp:random:0.1 | 0.969 | 6.42 | 2.49 | 0.40 | 0 | 0.07 |
| mlp:importance:0.1 | 0.969 | 4.95 | 0.28 | 0.72 | 0 | 0.12 |
| mlp:merge:0.1 | 0.969 | 7.76 | 4.68 | 0.14 | 0 | 0.01 |
| mlp:random:0.25 | 0.922 | 6.24 | 2.31 | 0.42 | 0 | 0.08 |
| mlp:importance:0.25 | 0.922 | 5.12 | 0.77 | 0.57 | 0 | 0.07 |
| mlp:merge:0.25 | 0.922 | 10.25 | 7.26 | 0.06 | 0 | 0.00 |
| mlp:random:0.5 | 0.845 | 13.14 | 10.46 | 0.01 | 0 | 0.00 |
| mlp:importance:0.5 | 0.845 | 5.56 | 2.06 | 0.35 | 0 | 0.07 |
| mlp:merge:0.5 | 0.845 | 11.72 | 8.24 | 0.01 | 0 | 0.00 |
| mlp:random:0.75 | 0.767 | 15.80 | 12.92 | 0.00 | 0 | 0.00 |
| mlp:importance:0.75 | 0.767 | 6.24 | 3.31 | 0.22 | 0 | 0.02 |
| mlp:merge:0.75 | 0.767 | 17.60 | 13.48 | 0.00 | 0 | 0.00 |
| attn:random:0.1 | 1.000 | 4.99 | 0.00 | 1.00 | 6 | 1.00 |
| attn:importance:0.1 | 1.000 | 4.99 | 0.00 | 1.00 | 6 | 1.00 |
| attn:random:0.25 | 0.965 | 5.81 | 1.08 | 0.53 | 0 | 0.06 |
| attn:importance:0.25 | 0.965 | 5.06 | 0.53 | 0.65 | 0 | 0.05 |
| attn:random:0.5 | 0.931 | 7.28 | 2.98 | 0.28 | 0 | 0.01 |
| attn:importance:0.5 | 0.931 | 5.76 | 1.63 | 0.47 | 0 | 0.03 |
| attn:random:0.75 | 0.896 | 7.70 | 3.87 | 0.22 | 0 | 0.00 |
| attn:importance:0.75 | 0.896 | 7.48 | 3.55 | 0.20 | 0 | 0.00 |
| mamba:random:0.1 | 0.974 | 5.16 | 0.92 | 0.60 | 0 | 0.09 |
| mamba:importance:0.1 | 0.974 | 4.94 | 0.13 | 0.88 | 0 | 0.17 |
| mamba:random:0.25 | 0.921 | 5.60 | 1.90 | 0.45 | 0 | 0.07 |
| mamba:importance:0.25 | 0.921 | 4.98 | 0.71 | 0.59 | 0 | 0.10 |
| mamba:random:0.5 | 0.843 | 7.56 | 7.45 | 0.09 | 0 | 0.00 |
| mamba:importance:0.5 | 0.843 | 5.30 | 2.18 | 0.34 | 0 | 0.07 |
| mamba:random:0.75 | 0.764 | 8.56 | 9.62 | 0.04 | 0 | 0.00 |
| mamba:importance:0.75 | 0.764 | 5.90 | 4.07 | 0.22 | 0 | 0.05 |
| all:random:0.1 | 0.943 | 6.68 | 2.72 | 0.37 | 0 | 0.03 |
| all:importance:0.1 | 0.943 | 4.93 | 0.40 | 0.72 | 0 | 0.10 |
| all:random:0.25 | 0.809 | 7.67 | 4.00 | 0.17 | 0 | 0.01 |
| all:importance:0.25 | 0.809 | 5.40 | 2.12 | 0.34 | 0 | 0.01 |
| all:random:0.5 | 0.618 | 18.50 | 14.43 | 0.00 | 0 | 0.00 |
| all:importance:0.5 | 0.618 | 7.38 | 5.05 | 0.15 | 0 | 0.00 |
| all:random:0.75 | 0.427 | 21.65 | 17.90 | 0.00 | 0 | 0.00 |
| all:importance:0.75 | 0.427 | 11.20 | 9.24 | 0.00 | 0 | 0.00 |

#### ب) مقارنة الطرق على MLP hidden: أهمية، عشوائي، تجميع، تعويض، استيفاء، SVD (الورقة 2)

| method:cut | params kept | val CE | KL | top-1 | gen identical | round-trip rel. error gate/up (mean of 24 layers) | round-trip rel. error down (mean) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| act+rf:0.25 | 0.922 | 5.13 | 1.16 | 0.49 | 0 | 0.515 | 0.773 |
| act:0.25 | 0.922 | 5.18 | 0.87 | 0.61 | 0 | 0.515 | 0.548 |
| gu+rf:0.25 | 0.922 | 6.73 | 4.47 | 0.16 | 0 | 0.454 | 1.279 |
| gu:0.25 | 0.922 | 9.45 | 5.48 | 0.32 | 0 | 0.454 | 0.479 |
| gud:0.25 | 0.922 | 7.24 | 3.93 | 0.28 | 0 | 0.457 | 0.461 |
| imp+rf:0.25 | 0.922 | 5.07 | 1.13 | 0.50 | 0 | 0.511 | 0.689 |
| imp:0.25 | 0.922 | 5.12 | 0.77 | 0.57 | 0 | 0.511 | 0.486 |
| interp:0.25 | 0.922 | 8.20 | 5.56 | 0.19 | 0 | 0.499 | 0.502 |
| interps:0.25 | 0.922 | 8.38 | 4.28 | 0.24 | 0 | 0.498 | 0.499 |
| rand:0.25 | 0.922 | 6.24 | 2.31 | 0.42 | 0 | 0.500 | 0.499 |
| svd:0.25 | 0.922 | 8.86 | 6.01 | 0.10 | 0 | 0.354 | 0.339 |
| act+rf:0.5 | 0.845 | 5.42 | 2.26 | 0.35 | 0 | 0.716 | 0.989 |
| act:0.5 | 0.845 | 5.74 | 2.23 | 0.35 | 0 | 0.716 | 0.750 |
| gu+rf:0.5 | 0.845 | 7.32 | 5.31 | 0.13 | 0 | 0.666 | 1.698 |
| gu:0.5 | 0.845 | 11.34 | 8.98 | 0.06 | 0 | 0.666 | 0.691 |
| gud:0.5 | 0.845 | 9.51 | 6.89 | 0.10 | 0 | 0.672 | 0.675 |
| imp+rf:0.5 | 0.845 | 5.48 | 2.11 | 0.39 | 0 | 0.719 | 0.942 |
| imp:0.5 | 0.845 | 5.56 | 2.06 | 0.35 | 0 | 0.719 | 0.705 |
| interp:0.5 | 0.845 | 12.39 | 10.64 | 0.03 | 0 | 0.706 | 0.707 |
| interps:0.5 | 0.845 | 11.42 | 7.28 | 0.06 | 0 | 0.706 | 0.706 |
| rand:0.5 | 0.845 | 13.14 | 10.46 | 0.01 | 0 | 0.709 | 0.709 |
| svd:0.5 | 0.844 | 10.14 | 7.22 | 0.08 | 0 | 0.497 | 0.489 |
| act:0.75 | 0.767 | 6.77 | 3.66 | 0.21 | 0 | 0.868 | 0.894 |
| gu+rf:0.75 | 0.767 | 8.47 | 6.76 | 0.04 | 0 | 0.837 | 3.011 |
| gu:0.75 | 0.767 | 12.92 | 9.76 | 0.07 | 0 | 0.837 | 0.857 |
| gud:0.75 | 0.767 | 10.52 | 8.29 | 0.05 | 0 | 0.844 | 0.843 |
| imp+rf:0.75 | 0.767 | 6.02 | 3.25 | 0.24 | 0 | 0.875 | 1.099 |
| imp:0.75 | 0.767 | 6.24 | 3.31 | 0.22 | 0 | 0.875 | 0.871 |
| interp:0.75 | 0.767 | 15.31 | 11.41 | 0.04 | 0 | 0.865 | 0.866 |
| interps:0.75 | 0.767 | 11.57 | 6.74 | 0.08 | 0 | 0.865 | 0.865 |
| rand:0.75 | 0.767 | 15.80 | 12.92 | 0.00 | 0 | 0.868 | 0.867 |
| svd:0.75 | 0.766 | 11.25 | 7.43 | 0.05 | 0 | 0.680 | 0.686 |

#### ج) التكميم والتراكب (الورقة 4)

| config | params kept | val CE | KL | top-1 | gen identical | gen prefix frac |
| --- | --- | --- | --- | --- | --- | --- |
| Q4 alone (per-row symmetric int4, all layer weights) | 1.000 | 6.94 | 3.62 | 0.35 | 0 | 0.02 |
| q8 | 1.000 | 5.00 | 0.032 | 0.90 | 0 | 0.49 |
| q8>imp:0.25 | 0.922 | 5.14 | 0.844 | 0.55 | 0 | 0.08 |
| q8>imp:0.5 | 0.845 | 5.58 | 2.116 | 0.35 | 0 | 0.06 |
| imp>q8:0.25 | 0.922 | 5.14 | 0.844 | 0.55 | 0 | 0.08 |
| imp>q8:0.5 | 0.845 | 5.58 | 2.132 | 0.34 | 0 | 0.06 |
| imp>q4:0.25 | 0.922 | 6.95 | 4.385 | 0.22 | 0 | 0.03 |
| q4>imp:0.25 | 0.922 | 7.05 | 4.359 | 0.25 | 0 | 0.05 |

#### د) استيفاء مرتّب (الورقة 2)

| ordering:binning:cut | val CE | KL | top-1 |
| --- | --- | --- | --- |
| nn:hard:0.25 | 7.26 | 4.60 | 0.26 |
| nn:soft:0.25 | 7.02 | 4.73 | 0.18 |
| pca:hard:0.25 | 8.07 | 3.74 | 0.24 |
| pca:soft:0.25 | 8.99 | 7.19 | 0.09 |
| nn:hard:0.5 | 9.51 | 7.22 | 0.08 |
| nn:soft:0.5 | 9.51 | 7.22 | 0.08 |
| pca:hard:0.5 | 11.15 | 7.61 | 0.06 |
| pca:soft:0.5 | 11.67 | 8.15 | 0.05 |

### 4.5 عينات التوليد: الأصل مقابل قص 25% + Q8

**1. Prompt:** `Why is the sky blue? Answer in two sentences.`

- Original: "The sky appears blue because of the scattering of sunlight by the gases in the Earth's atmosphere, primarily nitrogen and oxygen.\n\nThe scattering of sunlight by these gases causes the light to be dispersed into its constituent colors,"
- Pruned 25% + Q8: "The blue color of the sky is a result of sunlight reflecting off the dark sky. This light reflects off the dark clouds, scattering blue light, which is colorless and dark.\n\nThe blue light, or blue color, is a"

**2. Prompt:** `Write a short poem (4 lines) about a falcon flying over the desert.`

- Original: "In twilight's hush, where desert's glow,  \nA falcon glides, stars in the air.  \nThrough winds unseen, it dances with grace,  \nA desert dream, moonlit space"
- Pruned 25% + Q8: "Falco's wings glide,  \nThrough desert's canvas,  \nThrough azulos and sandy waves,  \nThrough winds that whisper low.\n\nWith wings unyielding, they sail,  \nThrough stormy"

**3. Prompt:** `What is the capital of Libya?`

- Original: "The capital of Libya is Tripoli. It is the largest city in Libya and serves as the administrative center of the country."
- Pruned 25% + Q8: "The capital of Libya is located in the country's capital city, which is known as Libias. Libias is the capital city of Libya, situated on the coastline of the Gulf of Liberia. Its capital is a"

**4. Prompt:** `The capital of France is`

- Original: " $1.5 billion.\n\n**Q2: What is the significance of the 1999 Paris Agreement on climate change?**  \n**A2:** The 1999 Paris Agreement aims to limit global warming to"
- Pruned 25% + Q8: " a significant asset, accounting for over 50% of its GDP.\n\n**Q3:** What is the primary purpose of the French government?  \nA capital  \nA capital  \n\n**Q4:** Which of the following is a capital"

**5. Prompt:** `Once upon a time, a small robot`

- Original: "ic arm was used to perform tasks that required precise control.\n\n**Q2: What was the primary challenge in using a robotic arm for tasks like cutting?**  \n**A2:** The primary challenge was achieving precise control over the arm"
- Pruned 25% + Q8: "ic arm can be designed to perform tasks that are not easily accessible.\n\n### Problem Statement\nA robotic arm is designed to perform tasks that require precise movements in a complex environment. The arm has a unique feature of its motion, which"

**6. Prompt:** `def fibonacci(n):\n    `

- Original: "\"\"\"\n    Generate a list of Fibonacci numbers up to the nth number.\n    \n    Args:\n    n (int): The number of Fibonacci numbers to generate.\n    \n    Returns:\n    list: A list containing the"
- Pruned 25% + Q8: "\"\"\"\n    Returns the nth Fibonacci number.\n    For n where 2 ≤ n ≤ + + + + + + .\n    If n that is not a Fibonacci number it returns "


## 5. الحدود (Limitations)

- seed واحد في كل التجارب. لا تدريب في أي مسار (قيد صارم)، فكل المنحنيات post-training.
- LLM واحد بحجم 90M. لا نعرف إن كانت النتائج تتعمم على نماذج أكبر.
- CE على نص Shakespeare الضيق يخفف الضرر الحقيقي: عينات التوليد تظهر فقدان الحقائق (طرابلس إلى "Libias") رغم CE 5.14 مقابل 4.99. KL على 11 prompt متنوعا هو الفحص الأصدق لدينا، وهو صغير العدد.
- مسارات التصغير الجديدة (التجميع، SVD، الاستيفاء، التعويض، التكميم) على MLP hidden فقط. القص بالأهمية غُطّي على MLP وMamba وattention.
- التوليفة act+refit عند 75% لم تكتمل (قُتلت بخطأ ذاكرة نتيجة تشغيل متزامن) والـ 32 إعدادا الأخرى كاملة وصالحة.
- لا تعويض كامل (OBS/GPTQ) بل خطوة least-squares واحدة لإعادة ضبط down_proj، وهي حل مغلق وليست تدريبا، وهي تفرط في الملاءمة لبيانات المعايرة (KL 1.13 مقابل 0.77 عند 25%).
- لم نقس سرعة تشغيل حقيقية للتكميم. openpilot: لا عرض مرئي، والأرقام من سجلات قبل إعادة ضبط البيئة.
- صفحة Falcon المستضافة لم يُؤكد عملها كاملا بعد.

## 6. الأعمال المرتبطة وموقعنا

- Net2Net: https://arxiv.org/abs/1511.05641. هو الأصل الرياضي لتبليط الخلايا وقسمة الأوزان. **موقعنا: التجديد ليس في القاعدة** بل في (1) تطبيقها على سياسات embodied/RL قابلة للمشاهدة، (2) صياغتها كتحويل نشر بصفر تدريب، (3) التحقق bit-exact مغلق الحلقة (أصل مقابل موسّع في المحاكي والمتصفح، والذهاب والعودة 0 على 91,131,072 وزن)، (4) مد القاعدة إلى بنية هجينة (Mamba2 وGQA وresidual stream) وقياس حدّها على النموذج الطبيعي.
- GPTQ: https://arxiv.org/abs/2210.17323 وAdaRound: https://arxiv.org/abs/2004.10568 (قرارات تقريب موجهة بالخطأ).
- Deep Compression: https://arxiv.org/abs/1510.00149 (قص وتجميع وتكميم).
- Git Re-Basin: https://arxiv.org/abs/2209.04836 (تناظر التبديل بين العصبونات).
- SVD (Eckart-Young) كأمثل تقريب منخفض الرتبة بمعيار الطاقة.

## 7. عمل مستقبلي (خارج النطاق الحالي، محظور بقيد المستخدم "لا تدريب")

قد تُعاد هذه الأفكار لاحقا فقط إذا رُفع القيد: تدريب مع مشاركة أوزان بنية العناقيد، التعويض الكامل بأسلوب GPTQ، والتقطير. لا نوصي بها الآن.
