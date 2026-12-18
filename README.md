# محلل المتحدثين في المحاضرات

مشروع بحثي تدريجي لتحليل تسجيل صوتي عربي مختلط يحتوي على متحدثين، وتحديد فترات كلام كل متحدث، ثم تصنيف الدور الحواري إلى أستاذ أو طالب.

## نطاق النسخة الأولى

- مسار صوتي مختلط.
- متحدثان فقط.
- بيانات عربية عامة صغيرة، مع إنشاء خلطات اصطناعية ذات توقيتات مرجعية معروفة.
- اختبار تحديد المتحدثين قبل الانتقال إلى تصنيف الدور الحواري.
- عدم تدريب نماذج كبيرة قبل بناء خط أساس قابل للقياس.

## سياسة البيانات

لا تُرفع التسجيلات أو البيانات الخام إلى GitHub. تحفظ البيانات الكبيرة أو الخاصة في تخزين محلي أو في Google Drive، ويُحفظ في المستودع الكود والتوثيق وملفات الفهرسة غير الحساسة فقط.

## المجلدات

- `data/`: البيانات الخام، والبيانات المعالجة، والفهارس، والتعليقات المرجعية.
- `notebooks/`: دفاتر التجارب التعليمية.
- `src/`: الوحدات البرمجية القابلة لإعادة الاستخدام.
- `experiments/`: إعدادات وتجارب المقارنة.
- `results/`: النتائج والتقارير الصغيرة.
- `docs/`: التوثيق والقرارات البحثية ([خطة المرحلة 1](docs/phase1_diarization_plan.md)، [خطة المرحلة 2](docs/phase2_asr_plan.md)).
- `models/`: النماذج أو ملفاتها المرجعية عند الحاجة.

## ما تم إنجازه حتى الآن

### المرحلة ١: تجزئة المتحدثين (`Speaker Diarization`) — مكتملة ومختبرة على Colab
- **الوحدات:** `src/rttm_utils.py` (قراءة/كتابة `RTTM` وحساب `DER` و`JER`)، `src/synthetic_mixer.py` (توليد 4 سيناريوهات مضبوطة مع توحيد الغرفة والضوضاء)، `src/edu_diarizer.py` (`Silero VAD` $\rightarrow$ نوافذ `1.5s` $\rightarrow$ `ECAPA-TDNN` $\rightarrow$ `AHC` / `Spectral Clustering`).
- **دفتر Colab:** [`notebooks/phase1_diarization_colab.ipynb`](notebooks/phase1_diarization_colab.ipynb)
- **أبرز نتيجة أولية:** حقق `edu_spectral` نسبة خلط متحدثين `0.00%–2.02%` في `S1` و`S2` و`S4` مع تقدير صحيح `K=2`، بينما كشف `S3_imbalanced` و`AHC` أثر اختلال الزمن وضبط عتبة التجميع.

### المرحلة ٢: التفريغ العربي وربط الكلمات بالمتحدث (`ASR + Alignment`) — مكتملة ومختبرة على Colab
- **الوحدات:** `src/arabic_norm.py` (تطبيع النص العربي وحساب `WER` و`CER` و`cpWER`)، `src/asr_align.py` (`Faster-Whisper` بتوقيت الكلمات + الربط الزمني + تصدير `JSON` و`Markdown`).
- **دفتر Colab:** [`notebooks/phase2_asr_colab.ipynb`](notebooks/phase2_asr_colab.ipynb) (يستخدم بيانات عربية مفتوحة عبر البث المباشر من Hugging Face).
- **أبرز نتيجة أولية:** حقق كل من `pyannote_excl` و`edu_spectral` تقديراً صحيحاً `k_pred = 2` (`DER ≈ 16.3%–16.8%`)، وانخفض `WER` بالتطبيع العربي من `74.7%` إلى `65.6%`، مع تطابق `cpWER` (`64.4%`) مع `WER` مما يؤكد دقة ربط الكلمات بالمتحدث الصحيح.

### المرحلة ٣: تصنيف الدور الحواري وتحليل الحوار (`Role Classification & Analysis`) — مكتملة ومختبرة
- **الوحدات:** `src/role_classifier.py` (تصنيف على مستوى المتحدث الكامل بأوضاع `temporal_only` و`text_only` و`multimodal_fused` مع `Accuracy` و`Macro-F1`)، `src/dialogue_analyzer.py` (استخراج نسب المشاركة، الأسئلة، وفقرات الشرح).
- **دفتر Colab:** [`notebooks/phase3_roles_colab.ipynb`](notebooks/phase3_roles_colab.ipynb).

### المرحلة ٤: الأداة الموحدة للتشغيل من الطرف إلى الطرف (`src/pipeline.py`)
لتشغيل النظام كاملاً على أي ملف صوتي عربي (`16 kHz Mono WAV`):
```bash
python -m src.pipeline --audio path/to/audio.wav --output-dir results/run_01
```
يُنتج تلقائياً: `*.rttm`، `dialogue.json`، `dialogue.md`، `analysis_report.json`، و`analysis_report.md`.

## التحقق المحلي
لتشغيل الاختبارات الوحدوية محلياً دون الحاجة إلى GPU أو إنترنت:
```powershell
python -m unittest discover -s tests -v
```
