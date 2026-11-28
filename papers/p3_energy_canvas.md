# نظرية لوحة الطاقة: الأهمية = mean|act| x ||W_out||

**The Energy Canvas: Importance as Mean Activation Times Output-Weight Norm**

![عائلة هومونكلوس](cover.jpg)

*الذبابة الصغيرة الأصلية تعطي الذبابة العملاقة جوهرة المعرفة — الصغير علّم الكبير دون تدريب، والعكس يصح داخل العائلة.*


> الحالة: تقرير مختبري داخلي، 28 نوفمبر 2026. Falcon-H1-Tiny-90M-Instruct (91,131,072 معامل). seed واحد، بلا تدريب.

## الملخص

نعرّف طاقة كل قناة داخلية بأنها `mean|activation| x ||عمود W_out||` محسوبة على بيانات معايرة، ونرسمها كلوحة ملوّنة من الأحمر (أعلى طاقة) إلى البنفسجي (أدنى). على Falcon-H1-Tiny-90M تظهر اللوحة تدرجا ناعما في عصبونات MLP، مع عدد قليل من العصبونات الحارة جدا في القمة ولا توجد حافة حادة، أما رؤوس Mamba وattention فمرقّطة على مستوى القناة. القص بهذه الطاقة يتفوق على القص العشوائي في كل المحاور تقريبا: عند 25% من MLP تكلفة CE من 4.989 إلى 5.12 فقط (KL 0.77) مقابل 6.24 (KL 2.31) للعشوائي. غياب الحافة الحادة يفسّر لماذا كل قص بعد نحو 10% يكلف شيئا. عينات التوليد تظهر أن CE يخفف الضرر الحقيقي: الطلاقة تبقى والحقائق تضيع.

## 1. المقدمة

وصف المستخدم للطبقات: لوحة توزّع الطاقة بين أحمر وبنفسجي. ونقطة دقيقة نبّهنا عليها في المختبر: الوزن الكبير وحده ليس طاقة، فقناة بوزن كبير قد لا تنشط أبدا. الخريطة الصادقة هي الوزن مضروبا في النشاط الفعلي.

## 2. الطريقة

- المعايرة: 24 تسلسلا x 64 token من Tiny Shakespeare (public domain، https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)، 90% للتدريب/المعايرة و10% محجوز للتقييم.
- الأهمية لقناة داخلية c في طبقة L: `S = mean over tokens |a_c| x ||W_out[:, c]||_2`، حيث `a` هو المدخل إلى `down_proj` (MLP) أو `out_proj` (Mamba) أو `o_proj` (attention). التجميع عبر `forward_pre_hook`.
- المحاور: MLP hidden (768 قناة)، رؤوس Mamba (24 رأسا x 32)، رؤوس query في attention (8 رؤوس، تُقص بالتساوي لكل kv group بحيث تبقى kv heads كما هي).
- القص: نبقي أعلى K قناة (أو أعلى رؤوس بمجموع الطاقة)، ونحذف الباقي. المقارنة مع `random` بنفس النسبة. للـ MLP أضفنا `merge` (دمج العصبونات الأشبه بـ cosine على [gate|up] مع جمع أعمدة down).
- المقاييس: val CE على Shakespeare محجوز (الأصل 4.989)، KL(orig||pruned) المتوسط على 11 prompt متنوعا (فحص التعميم خارج نص المعايرة)، top-1 agreement، وانحراف توليد greedy على 6 مدخلات x 24 token.

## 3. خريطة الطاقة (الشكل)

الملف المرفق: `falcon_energy_map.png`. شبكة 3x3: الطبقات 1 و12 و22 x (MLP، Mamba، attention). اللون = log للأهمية، مقيّسا لكل panel. MLP مرتّب تنازليا (القمة = الأسخن). خط أبيض متقطع: كل ما تحته يُحذف عند قص 25%. خط أسود متقطع: كل ما تحته يُحذف عند 50%.

ما تُظهره الخريطة:

1. MLP: تدرّج ناعم، قليل من العصبونات الحارة جدا في القمة، **لا حافة حادة**. أي قص يقطع جزءا من التدرج.
2. Mamba وattention: مرقّطة على مستوى القناة، فالقص بالرأس الكامل يأخذ معه قنوات حارة.
3. هذا وصف بصري لمقياس الأهمية، وليس دليلا سببيا منفصلا. الدليل هو أرقام القص.

## 4. النتائج

الجدول الكامل لتجارب القص بالأهمية مقابل العشوائي (نسبة القص = r، "params kept" هي جزء المعاملات الكلية المتبقي):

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

قراءة الجدول:

1. **الأهمية تهزم العشوائي** في MLP وMamba عند كل نسبة. مثلا MLP عند 50%: CE 5.56 وKL 2.06 وtop-1 0.35 مقابل 13.14 وKL 10.46 وtop-1 0.01 للعشوائي. Mamba عند 50%: 5.30/2.18/0.34 مقابل 7.56/7.45/0.09.
2. **attention عند 75%** لا فرق عمليا بين الأهمية والعشوائي (KL 3.55 مقابل 3.87، top-1 0.20 مقابل 0.22).
3. **10% لكل محور رخيص بمقياس KL لكنه ليس مجانيا**: Mamba 10% يعطي KL 0.13 وtop-1 0.88، MLP 10% يعطي KL 0.28 وtop-1 0.72. تصحيح بعد التدقيق: عينات التوليد الخام لقص MLP 10% وقص all 10% تجيب عن عاصمة ليبيا بخطأ ("The capital of Libya is Libya")، أما Mamba 10% فتجيب "Tripoli". فالحقائق تبدأ بالضياع عند 10% في MLP.
4. **تصحيح مهم:** صف attention عند 10% (frac = 1.000، KL 0.0، 6/6 متطابق) **لم يحذف أي رأس**. مع 4 رؤوس query لكل kv group، round(4 x 0.9) = 4. كنا ذكرنا سابقا أن ذلك "رأس ميت"، وهذا غير صحيح، ويجب تجاهل تلك العبارة. أول قص فعلي لـ attention هو عند 25%.
5. **نقطة الانهيار** بدون تدريب: نحو 10% لكل محور أقل ضررا بمقياس KL (مع بدء ضياع الحقائق في MLP)، 25% تدهور واضح، 50% مكسور، 75% هذيان. التوليد نادرا ما يبقى متطابقا حرفا بحرف بعد 10%.
6. حتى عند "قص 75% من محور" المعاملات الكلية المتبقية أكبر من 0.76 لأن بقية النموذج (embeddings والمحاور الأخرى) لم تُقص.

### 4.1 الجدول المجمّع: الأهمية مقابل الطرق الأخرى عند قص 25% و50% من MLP

(من الورقة 2) قص بالأهمية: 25% -> CE 5.12، KL 0.77، top-1 0.57. دمج العناقيد بالسلوك: 5.18/0.87/0.61. هذا يعني أن "ما يفعله العصبون" (النشاط) هو المهم، لا شكل الأوزان.

### 4.2 عينات توليد: الأصل مقابل قص 25% + Q8

greedy، 48 token، أول ثلاثة prompts بقالب chat وآخر ثلاثة نص خام. (نموذج المصغر: قص 25% بالأهمية على MLP ثم int8 لكل صف.)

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


القراءة الصادقة: النموذج المصغر يحفظ القواعد والموضوع والشكل (docstring، تنسيق Q&A، شكل القصيدة) ويخسر الحقائق والترابط. الأصل يجيب "Tripoli"، والمصغر لا يذكرها ويخترع "Libias" و"Gulf of Liberia". الفيزياء في السؤال الأول تصبح خاطئة ("reflecting off the dark sky"). الكود ينهار إلى "+ + + +". برومبت "The capital of France is" نص خام لنموذج دردشة، فمخرج الاثنين هذيان. **CE 5.14 مقابل 4.99 يقلل من حجم الضرر الحقيقي.**

## 5. الحدود

- المعايرة على نص Shakespeare الضيق. التعميم فُحص بـ11 prompt متنوعا لكنه عدد صغير.
- seed واحد. لا تدريب بعد القص (قيد صارم)، فكل المنحنيات هي post-training pruning صرفا.
- الأهمية المعرّفة هنا ليست المقياس الأمثل نظريا. لم نختبر Hessian (OBS/OBD) أو GPTQ.
- لم نقص d_state ولا d_model ولا head_dim ولا الطبقات ولا vocab لأن لا يوجد مقياس أهمية نظيف لها هنا.
- التقييم على 90M فقط.

## 6. الأعمال المرتبطة

- Deep Compression (Han et al. 2015): https://arxiv.org/abs/1510.00149، القص بالحجم ثم التجميع والتكميم.
- GPTQ: https://arxiv.org/abs/2210.17323 وAdaRound: https://arxiv.org/abs/2004.10568، قرارات تقريب موجهة بالخطأ، خارج نطاقنا الحالي لأنها تستخدم تعويضا أو تدريبا خفيفا.
- موقعنا: مقياس بسيط جدا (نشاط x معيار وزن) ومقارنته المباشرة بالعشوائي وبالتجميع والـ SVD على نفس المقاييس، مع إظهار فجوة CE مقابل الحقائق في عينات التوليد.
