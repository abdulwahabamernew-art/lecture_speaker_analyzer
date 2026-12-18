# محلل المتحدثين في المحاضرات

<p align="center">
  <img src="docs/images/project-cover.jpg" alt="موجات صوتية ترمز إلى تحليل المحاضرات العربية" width="100%">
</p>

<div dir="rtl" align="center">
<p><strong>مسار بحثي مفتوح لتحويل المحاضرة العربية من صوت خام إلى حوار مفرّغ ومنسوب للمتحدثين وقابل للتحليل.</strong></p>
<p>
  <a href="docs/presentation/arabic_lecture_speaker_analyzer.pptx">العرض التقديمي</a> ·
  <a href="docs/architecture.mmd">مخطط المعمارية</a> ·
  <a href="docs/results_summary.md">ملخص النتائج والتحفظات</a> ·
  <a href="docs/educational_guide.md">الدليل التعليمي</a>
</p>
</div>

<table>
  <tr>
    <td align="center" width="33%"><img src="docs/images/speaker-diarization.jpg" alt="تصوير توضيحي لتحليل الطيف الصوتي وتجزئة المتحدثين" width="190"><br><strong>تجزئة المتحدثين</strong></td>
    <td align="center" width="33%"><img src="docs/images/arabic-transcription.jpg" alt="تصوير توضيحي للتفريغ العربي وربط الكلمات" width="190"><br><strong>التفريغ والربط الزمني</strong></td>
    <td align="center" width="33%"><img src="docs/images/dialogue-analysis.jpg" alt="تصوير توضيحي لتقرير تحليل الحوار" width="190"><br><strong>تحليل الحوار والتقرير</strong></td>
  </tr>
</table>

<p align="center"><sub>الصور أعلاه توضيحية للمراحل، وليست لقطات شاشة من تشغيل البرنامج أو من نتائج القياس.</sub></p>

---

> **ملخص سريع:** يدعم النطاق الحالي تسجيلًا عربيًا مختلطًا بمتحدثين اثنين، ويجمع بين تجزئة المتحدثين، والتفريغ العربي، وربط الكلمات، وتصنيف أولي للأدوار. [ابدأ بالتثبيت والتشغيل](#التثبيت) · [راجع القيود والمنهجية](docs/results_summary.md).

## مسار المعالجة

```mermaid
flowchart LR
    A["صوت عربي مختلط"] --> B["VAD + نوافذ صوتية"]
    B --> C["ECAPA-TDNN + تجميع"]
    A --> D["Faster-Whisper"]
    C --> E["ربط الكلمات بالمتحدث"]
    D --> E
    E --> F["تحليل الحوار والأدوار"]
    F --> G["RTTM · JSON · Markdown"]
```

## نطاق النسخة الأولى

- مسار صوتي مختلط.
- متحدثان فقط.
- بيانات عربية عامة صغيرة، مع إنشاء خلطات اصطناعية ذات توقيتات مرجعية معروفة.
- اختبار تحديد المتحدثين قبل الانتقال إلى تصنيف الدور الحواري.
- عدم تدريب نماذج كبيرة قبل بناء خط أساس قابل للقياس.

## سياسة البيانات

لا تُرفع التسجيلات أو البيانات الخام إلى GitHub. تحفظ البيانات الكبيرة أو الخاصة في تخزين محلي أو في Google Drive، ويُحفظ في المستودع الكود والتوثيق وملفات الفهرسة غير الحساسة فقط. تُستثنى أيضًا ملفات عمل الأدوات المؤقتة (`.manus/`) من الإصدارات.

## المجلدات

- `data/`: البيانات الخام، والبيانات المعالجة، والفهارس، والتعليقات المرجعية.
- `notebooks/`: دفاتر التجارب التعليمية.
- `src/`: الوحدات البرمجية القابلة لإعادة الاستخدام.
- `tests/`: الاختبارات الوحدوية للمراحل الأربع.
- `experiments/`: إعدادات وتجارب المقارنة.
- `results/`: النتائج والتقارير الصغيرة.
- `docs/`: التوثيق البحثي ([مخطط المعمارية](docs/architecture.mmd)، [خطط المراحل](docs/phase1_diarization_plan.md)، [الدليل التعليمي](docs/educational_guide.md)، [ملخص النتائج](docs/results_summary.md)).
- `docs/images/`: صور واجهة المستودع والرسومات التوضيحية لمراحل النظام.
- `docs/presentation/`: نسخة العرض التقديمي الجاهزة للتحرير.
- `manus-slides/`: المصدر القابل للتعديل للعرض (ملفات `XML` لكل شريحة).
- `models/`: النماذج أو ملفاتها المرجعية عند الحاجة.

## العرض التقديمي

عرض عربي باتجاه `RTL` من إحدى عشرة شريحة، يغطي المشكلة والمعمارية والمراحل الأربع والنتائج والآفاق:

- [النسخة الجاهزة (PPTX)](docs/presentation/arabic_lecture_speaker_analyzer.pptx)
- [وصف العرض وبنيته ونظام تصميمه](docs/presentation.md)

## ما تم إنجازه حتى الآن

### المرحلة ١: تجزئة المتحدثين (`Speaker Diarization`) — مكتملة ومختبرة على Colab

- **الوحدات:** `src/rttm_utils.py` (قراءة/كتابة `RTTM` وحساب `DER` و`JER`)، `src/synthetic_mixer.py` (توليد 4 سيناريوهات مضبوطة مع توحيد الغرفة والضوضاء)، `src/edu_diarizer.py` (`Silero VAD` $\rightarrow$ نوافذ `1.5s` $\rightarrow$ `ECAPA-TDNN` $\rightarrow$ `AHC` / `Spectral Clustering`).
- **دفتر Colab:** [`notebooks/phase1_diarization_colab.ipynb`](notebooks/phase1_diarization_colab.ipynb)
- **أبرز نتيجة أولية:** حقق `edu_spectral` نسبة خلط متحدثين `0.00%–2.02%` في `S1` و`S2` و`S4` مع تقدير صحيح `K=2`، بينما كشف `S3_imbalanced` و`AHC` أثر اختلال الزمن وضبط عتبة التجميع.

### المرحلة ٢: التفريغ العربي وربط الكلمات بالمتحدث (`ASR + Alignment`) — مكتملة ومختبرة على Colab

- **الوحدات:** `src/arabic_norm.py` (تطبيع النص العربي وحساب `WER` و`CER` و`cpWER`)، `src/asr_align.py` (`Faster-Whisper` بتوقيت الكلمات + الربط الزمني + تصدير `JSON` و`Markdown`).
- **دفتر Colab:** [`notebooks/phase2_asr_colab.ipynb`](notebooks/phase2_asr_colab.ipynb) (يستخدم بيانات عربية مفتوحة عبر البث المباشر من Hugging Face).
- **أبرز نتيجة أولية:** حقق كل من `pyannote_excl` و`edu_spectral` تقديراً صحيحاً `k_pred = 2` (`DER ≈ 16.3%–16.8%`)، وانخفض `WER` بالتطبيع العربي من `74.7%` إلى `65.6%`، مع `cpWER = 64.4%` قريبًا من `WER`، وهو مؤشر على أن الإسناد لم يضف خطأً كبيرًا.

### المرحلة ٣: تصنيف الدور الحواري وتحليل الحوار (`Role Classification & Analysis`) — مكتملة ومختبرة

- **الوحدات:** `src/role_classifier.py` (تصنيف على مستوى المتحدث الكامل بأوضاع `temporal_only` و`text_only` و`multimodal_fused` مع `Accuracy` و`Macro-F1`)، `src/dialogue_analyzer.py` (استخراج نسب المشاركة، الأسئلة، وفقرات الشرح).
- **دفتر Colab:** [`notebooks/phase3_roles_colab.ipynb`](notebooks/phase3_roles_colab.ipynb).
- **ملاحظة:** المصنّف قواعد معجمية وزمنية بأوزان يدوية، وليس نموذجًا مدرَّبًا، ولم تُنشر بعد درجات تقييمه.

### المرحلة ٤: الأداة الموحدة للتشغيل من الطرف إلى الطرف (`src/pipeline.py`)

لتشغيل النظام كاملاً على أي ملف صوتي عربي (`16 kHz Mono WAV`):

```bash
python -m src.pipeline --audio path/to/audio.wav --output-dir results/run_01
```

يُنتج تلقائياً: `*.rttm`، `dialogue.json`، `dialogue.md`، `analysis_report.json`، و`analysis_report.md`.

خيارات إضافية: `--diarizer {edu_spectral,pyannote_excl}`، `--asr-model`، `--language`، `--role-mode`، و`--hf-token` (أو متغير البيئة `HF_TOKEN` عند استخدام `pyannote`).

## التثبيت

```bash
# اعتماديات خفيفة تكفي للاختبارات
pip install -r requirements.txt

# اعتماديات النماذج الثقيلة لتشغيل خط الأنابيب الكامل (PyTorch وVAD وASR)
pip install -r requirements-models.txt
```

يُنصح بـ Python 3.10–3.12 لتوافق مكتبات النماذج. عند تشغيل `--diarizer pyannote_excl` يجب توفير `HF_TOKEN` وقبول شروط نموذج `pyannote/speaker-diarization-community-1`.

## حالة النتائج وحدود الدليل

الأرقام المذكورة أعلاه هي **نتائج أولية معلنة في هذا الملف**، ولا تتوفر داخل المستودع ملفات نتائج خام أو وصفات خلط محفوظة تسندها. الأرقام الخاصة بمعايير الانتقال في خطط المراحل هي **أهداف** لا نتائج. التفاصيل الكاملة، وما هو مفقود، والتحفظات المنهجية في [docs/results_summary.md](docs/results_summary.md).

## التحقق المحلي

لتشغيل الاختبارات الوحدوية محلياً دون الحاجة إلى GPU أو إنترنت:

```powershell
python -m unittest discover -s tests -v
```

الاختبارات الحالية: `13` اختباراً، تمر جميعها، وتستبدل مسارات النماذج بدوال وهمية (`mocked`) لقياس منطق المعالجة لا دقة النماذج.

## القيود الحالية

- التصويت الزمني في `windows_to_segments` يختار متحدثاً واحداً لكل خلية `50 ms`، فلا يمثل التداخل الكلامي في مخرج `RTTM`.
- نسبة التداخل في الخلطات الاصطناعية تُحسب بالاحتمال ولا تُفرض بالقيمة المستهدفة، لذا يلزم حفظ الوصفة مع الإحصاءات الفعلية.
- تطبيع النص العربي يخفض `WER` جزئياً لأسباب اصطلاحية، فيجب إعلان سياسة التطبيع مع كل رقم.
- `cpWER` يسمح بأفضل تبديل لهويات المتحدثين، فقربه من `WER` لا يثبت صحة الإسناد منفرداً.
- خط الأنابيب يتوقع `WAV` أحادي القناة بتردد `16 kHz`، ولا يعمم على تنسيقات أو ترميزات أخرى دون تحقق.

## الخطوات التالية

1. حفظ وصفات الخلط وملخصات `CSV` وتقارير `DER`/`WER` داخل `experiments/` لإعادة إنتاج الأرقام.
2. التوسع إلى أكثر من متحدثين (`K > 2`) مع تقدير تلقائي لعددهم.
3. معالجة التداخل الكثيف بدل اختيار متحدث واحد لكل خلية زمنية.
4. تقييم على حوارات واقعية مستقلة، مع تقييم بشري لعينات من الأدوار، وضبط للهجات.
