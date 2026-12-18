# المرحلة الأولى: تجزئة المتحدثين (Speaker Diarization)

## الهدف
اختبار قدرة نظام حديث (`pyannote/speaker-diarization-community-1`) ونظام تعليمي مبني يدوياً (`Silero VAD + Sliding Windows + ECAPA-TDNN + Cosine Similarity + AHC/Spectral Clustering`) على تحديد متحدثين عربيين زمنياً من مسار صوتي واحد مختلط.

## السيناريوهات الأربعة (120 ثانية لكل تسجيل × زوجين = 8 تسجيلات)
يُنفذ كل سيناريو على زوجين من `MohamedRashad/common-voice-18-arabic` (عبر البث `streaming=True` في Google Colab):
- **زوج مختلف الجنس (`cross`)**: ذكر + أنثى.
- **زوج متطابق الجنس (`same`)**: ذكر + ذكر.

1. **`S1_clean` (نظيف ومتوازن):** 50% / 50%، تداخل `0%`، مداخلات `3–8s`، ضوضاء مستمرة `SNR = 20 dB`.
2. **`S2_overlap` (متداخل كلامياً):** 50% / 50%، تداخل مستهدف `~15%` (`0.8–2.5s`)، ضوضاء مستمرة `SNR = 20 dB`.
3. **`S3_imbalanced` (غير متوازن بمداخلات قصيرة):** 85% / 15%، مداخلات الأقلية `1.0–3.0s`، تداخل `~5%`، ضوضاء مستمرة `SNR = 20 dB`.
4. **`S4_asymmetric` (عدم تكافؤ صوتي وصدى):** 75% / 25%، متحدث قريب وآخر بعيد بصدى أعلى وضوضاء `SNR = 12 dB`.

## المقاييس ومعايير الانتقال (`Go / No-Go`)
- **التحقق الصفري (`Sanity Check`):** `DER(ref, ref) == 0.00%`، وانهيار المتحدث الواحد على `S3` يكشفه `JER`.
- **`DER_strict` (`collar=0.0s, skip_overlap=False`)** و**`DER_collar` (`collar=0.25s, skip_overlap=False`)** مفككة إلى: `Missed`, `False Alarm`, `Confusion`.
- **`DER_no_overlap` (`collar=0.25s, skip_overlap=True`)**: لعزل الخلط الصوتي عن أثر التداخل.
- **`JER` (`collar=0.25s`)** وعدد المتحدثين المتوقع $\hat{K}$ مقابل $K=2$.
- **شرط الانتقال للمرحلة الثانية:**
  - `pyannote community-1` على `S1`: `DER_collar <= 8%` و`JER <= 12%` و$\hat{K} = 2$.
  - النسخة التعليمية على `S1` (`skip_overlap=True`): `Confusion <= 10%` مع تفسير كمي مكتوب لأسباب الخطأ في `S2` و`S3` و`S4`.
